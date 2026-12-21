use core::{cmp::Ordering, marker::PhantomData, ops::Deref};
use std::vec::Vec;

use cheap_clone::CheapClone;
#[cfg(feature = "watch")]
use iradix::sync::Watch;
use iradix::{
  RadixKey,
  sync::{Radix, Txn as RadixTxn},
};

#[cfg(feature = "watch")]
use crate::Watched;
use crate::{
  Bucket, BucketedIter, Error, ExactBucketIter, QueryKey, RowIter, bucket::BucketScratch,
  key::cmp_owned_to_key,
};

/// Displaced secondary-index rows kept alive until transaction teardown after writer unlock.
pub(crate) struct DeferredRows<Row> {
  _rows: Vec<Row>,
}

impl<Row> Default for DeferredRows<Row> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<Row> DeferredRows<Row> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self { _rows: Vec::new() }
  }

  #[inline]
  pub(crate) fn push(&mut self, row: Row) {
    if core::mem::needs_drop::<Row>() {
      self._rows.push(row);
    }
  }

  #[cfg(feature = "std")]
  #[inline]
  pub(crate) const fn is_empty(&self) -> bool {
    self._rows.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_non_empty(&mut self) {
    let mut first_panic = None;
    while let Some(row) = self._rows.pop() {
      crate::catch_first_panic(&mut first_panic, || drop(row));
    }
    if let Some(payload) = first_panic {
      if std::thread::panicking() {
        crate::drop_panic_payload(payload);
      } else {
        std::panic::resume_unwind(payload);
      }
    }
  }
}

#[cfg(feature = "std")]
impl<Row> Drop for DeferredRows<Row> {
  #[inline]
  fn drop(&mut self) {
    if !self._rows.is_empty() {
      self.drop_non_empty();
    }
  }
}

pub(crate) enum IndexTxnState<T, S> {
  Active(T),
  Committed { _snapshot: S },
}

pub(crate) type ActiveIndexParts<'a, T, Row> = (&'a mut T, &'a mut DeferredRows<Row>);

type SyncIndexState<C, V> = Option<IndexTxnState<RadixTxn<C, V>, Radix<C, V>>>;

type SyncBucketIndexParts<'a, C, Row> = (
  &'a mut RadixTxn<C, Bucket<Row>>,
  &'a mut DeferredRows<Row>,
  &'a mut BucketScratch<Row>,
);

#[cold]
#[inline(never)]
pub(crate) const fn index_txn_committed() -> ! {
  panic!("index transaction has already been committed")
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn drop_index_txn_parts<T, S, Row>(
  state: Option<IndexTxnState<T, S>>,
  deferred_rows: DeferredRows<Row>,
) {
  let mut first_panic = None;
  crate::catch_first_panic(&mut first_panic, || drop(state));
  crate::catch_first_panic(&mut first_panic, || drop(deferred_rows));
  if let Some(payload) = first_panic {
    if std::thread::panicking() {
      crate::drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_bucket_index_txn_parts<T, S, Row>(
  state: Option<IndexTxnState<T, S>>,
  mut scratch: BucketScratch<Row>,
  deferred_rows: DeferredRows<Row>,
) {
  let mut first_panic = None;
  crate::catch_first_panic(&mut first_panic, || drop(state));
  scratch.drop_isolated(&mut first_panic);
  crate::catch_first_panic(&mut first_panic, || drop(deferred_rows));
  if let Some(payload) = first_panic {
    if std::thread::panicking() {
      crate::drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

/// Key-count threshold below which [`MultiIndex`] update diffing uses a linear scan over the
/// collected key buffer; above this threshold, keys are sorted and deduplicated for
/// `O((M + N) log N)` diffing.
pub(crate) const MULTI_DIFF_LINEAR_THRESHOLD: usize = 16;

pub(crate) enum MultiKeyOp<'a, C> {
  Remove(&'a [C]),
  Insert(&'a [C]),
}

/// Flat owned key buffer used during [`MultiIndex`] mutations so no two extractor iterators or
/// `Ref<'_>` handles are ever alive simultaneously, and no extractor borrow overlaps bucket
/// primary-key comparisons.
pub(crate) struct OwnedKeySet<C> {
  data: Vec<C>,
  ranges: Vec<(usize, usize)>,
}

impl<C> OwnedKeySet<C> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      data: Vec::new(),
      ranges: Vec::new(),
    }
  }

  #[inline]
  pub(crate) fn push<K: RadixKey<Owned = C> + ?Sized>(&mut self, key: &K) {
    let start = self.data.len();
    self.data.extend(key.components().map(K::to_owned));
    let end = self.data.len();
    self.ranges.push((start, end));
  }

  #[inline]
  pub(crate) fn iter(&self) -> impl Iterator<Item = &[C]> {
    self.ranges.iter().map(|&(s, e)| &self.data[s..e])
  }

  fn sort_and_dedup(&mut self)
  where
    C: Ord,
  {
    let data = &self.data;
    self
      .ranges
      .sort_unstable_by(|&(a0, a1), &(b0, b1)| data[a0..a1].cmp(&data[b0..b1]));
    self
      .ranges
      .dedup_by(|&mut (a0, a1), &mut (b0, b1)| data[a0..a1] == data[b0..b1]);
  }
}

/// Materializes an optional single extracted key into its owned radix component path and drops the
/// extractor guard immediately.
#[inline]
pub(crate) fn extract_owned_key<Row, E: KeyExtractor<Row>>(
  row: &Row,
) -> Option<Vec<<E::Key as RadixKey>::Owned>> {
  E::extract(row).map(|k| k.components().map(E::Key::to_owned).collect())
}

/// Collects all extracted multi-index keys into a flat owned component buffer, dropping each
/// `E::Ref<'_>` before advancing and dropping the extractor iterator before returning.
pub(crate) fn collect_multi_keys<Row, E: MultiKeyExtractor<Row>>(
  row: &Row,
) -> OwnedKeySet<<E::Key as RadixKey>::Owned> {
  let mut set = OwnedKeySet::new();
  for k in E::extract(row) {
    set.push(&*k);
  }
  set
}

/// Diffs old vs. new multi-key sets, invoking `on_op` with [`MultiKeyOp::Remove`] for keys
/// removed from `old` and [`MultiKeyOp::Insert`] for every key in `new` (updating retained rows
/// without unlinking them first).
///
/// Materializes keys into compact owned component buffers one iterator at a time, dropping each
/// yielded `E::Ref<'_>` before advancing and dropping each extractor iterator before calling the
/// next extractor or `on_op`. Uses a linear scan for `<= 16` new keys and sort+dedup+binary-search
/// (`O((M + N) log N)`) above the threshold.
pub(crate) fn diff_multi_keys<Row, E>(
  old: &Row,
  new: &Row,
  mut on_op: impl FnMut(MultiKeyOp<'_, <E::Key as RadixKey>::Owned>),
) where
  E: MultiKeyExtractor<Row>,
{
  let mut new_set = collect_multi_keys::<Row, E>(new);

  let use_binary_search = new_set.ranges.len() > MULTI_DIFF_LINEAR_THRESHOLD;
  if use_binary_search {
    new_set.sort_and_dedup();
  }

  let mut removed_set = OwnedKeySet::new();
  for ok in E::extract(old) {
    let retained = if use_binary_search {
      new_set
        .ranges
        .binary_search_by(|&(s, e)| cmp_owned_to_key(&new_set.data[s..e], &*ok))
        .is_ok()
    } else {
      new_set
        .ranges
        .iter()
        .any(|&(s, e)| cmp_owned_to_key(&new_set.data[s..e], &*ok) == Ordering::Equal)
    };
    if !retained {
      removed_set.push(&*ok);
    }
  }

  if removed_set.ranges.len() > MULTI_DIFF_LINEAR_THRESHOLD {
    removed_set.sort_and_dedup();
  }

  for ok in removed_set.iter() {
    on_op(MultiKeyOp::Remove(ok));
  }
  for nk in new_set.iter() {
    on_op(MultiKeyOp::Insert(nk));
  }
}

/// Extracts the unique primary key from a row.
///
/// Every [`Table`](crate::Table) requires a `PrimaryKey` extractor whose extracted key is
/// guaranteed unique within the table.
pub trait PrimaryKey<Row> {
  /// The radix-key type (may be `?Sized`, e.g. `str`, `[u8]`, or `u64`).
  type Key: RadixKey + ?Sized;

  /// Borrowed or computed handle dereferencing to [`Self::Key`].
  type Ref<'a>: Deref<Target = Self::Key>
  where
    Row: 'a;

  /// Extracts the primary key from `row`.
  fn extract(row: &Row) -> Self::Ref<'_>;
}

/// Extracts an optional single secondary key from a row.
///
/// Used by [`UniqueIndex`] and [`SecondaryIndex`].
pub trait KeyExtractor<Row> {
  /// Stable human-readable index name used in [`Error`] diagnostics.
  const NAME: &'static str;

  /// Whether a row returning `None` is allowed (`true`) or rejected with [`Error::MissingKey`].
  const ALLOW_MISSING: bool = false;

  /// The radix-key type (may be `?Sized`).
  type Key: RadixKey + ?Sized;

  /// Borrowed or computed handle dereferencing to [`Self::Key`].
  type Ref<'a>: Deref<Target = Self::Key>
  where
    Row: 'a;

  /// Extracts zero or one index key from `row`.
  fn extract(row: &Row) -> Option<Self::Ref<'_>>;
}

/// Extracts zero or more secondary keys from a row (one-to-many indexing, e.g. tags or maps).
///
/// Used by [`MultiIndex`].
pub trait MultiKeyExtractor<Row> {
  /// Stable human-readable index name used in [`Error`] diagnostics.
  const NAME: &'static str;

  /// Whether a row yielding zero keys is allowed (`true`) or rejected with [`Error::MissingKey`].
  const ALLOW_MISSING: bool = true;

  /// The radix-key type (may be `?Sized`).
  type Key: RadixKey + ?Sized;

  /// Borrowed or computed handle dereferencing to [`Self::Key`].
  type Ref<'a>: Deref<Target = Self::Key>
  where
    Row: 'a;

  /// Iterator yielding all index keys for `row`.
  type Iter<'a>: Iterator<Item = Self::Ref<'a>>
  where
    Row: 'a;

  /// Extracts all index keys for `row`.
  fn extract(row: &Row) -> Self::Iter<'_>;
}

/// Two-phase write-path maintenance contract implemented by every index and tuple/struct of
/// indexes on a [`Table`](crate::Table).
///
/// - **Phase 1 (`validate_insert` / `validate_update`):** purely read-only checks for
///   [`Error::MissingKey`] and [`Error::UniqueViolation`] across every index before any trie is
///   mutated, guaranteeing statement-level atomicity.
/// - **Phase 2 (`apply_insert` / `apply_update` / `remove`):** infallible mutation executed only
///   after every index passes Phase 1.
///
/// Read queries bypass this trait and call strongly typed methods directly on [`UniqueIndex`],
/// [`SecondaryIndex`], or [`MultiIndex`].
pub trait TableIndex<Row, Pk: PrimaryKey<Row>> {
  /// Per-transaction staged mutation state for this index or set of indexes.
  type Txn;

  /// Whether [`validate_insert_clean`](Self::validate_insert_clean) and
  /// [`validate_update_clean`](Self::validate_update_clean) validate directly against `&self`
  /// without opening a write transaction.
  ///
  /// Defaults to `false` so custom implementations that capture per-transaction state inside
  /// [`begin`](Self::begin) validate and apply against the exact same `Txn` instance. Built-in
  /// indexes, tuples, and `#[derive(TableIndex)]` set this to `true` whenever every constituent
  /// index supports direct snapshot validation.
  const SUPPORTS_CLEAN_VALIDATION: bool = false;

  /// Whether row removal requires per-row primary-key extraction and
  /// [`remove`](Self::remove) maintenance on this index set.
  ///
  /// Defaults to `true` so custom implementations always observe every removed row. Built-in `()`
  /// sets this to `false`, and tuples and `#[derive(TableIndex)]` propagate `false` when no
  /// constituent index requires per-row removal, allowing
  /// [`TableTxn::clear`](crate::TableTxn::clear) and
  /// [`TableTxn::remove_prefix`](crate::TableTxn::remove_prefix) to release primary subtrees
  /// without cloning removed rows.
  const NEEDS_PER_ROW_REMOVE: bool = true;

  /// Opens a write transaction against this index set.
  fn begin(&self) -> Self::Txn;

  /// Phase 1 (read-only) on an immutable index snapshot: validates inserting a brand-new row
  /// without opening a write transaction.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before secondary key extractors run.
  ///
  /// Called by [`TableTxn::insert`](crate::TableTxn::insert) only when
  /// [`SUPPORTS_CLEAN_VALIDATION`](Self::SUPPORTS_CLEAN_VALIDATION) is `true`.
  #[inline]
  fn validate_insert_clean(
    &self,
    pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let txn = self.begin();
    Self::validate_insert(&txn, pk, row)
  }

  /// Phase 1 (read-only) on an immutable index snapshot: validates updating `old` to `new`
  /// without opening a write transaction.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before secondary key extractors run.
  ///
  /// Called by [`TableTxn::insert`](crate::TableTxn::insert) only when
  /// [`SUPPORTS_CLEAN_VALIDATION`](Self::SUPPORTS_CLEAN_VALIDATION) is `true`.
  #[inline]
  fn validate_update_clean(
    &self,
    pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let txn = self.begin();
    Self::validate_update(&txn, pk, old, new)
  }

  /// Phase 1 (read-only): validates inserting a brand-new row without mutating any index.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before secondary key extractors run.
  fn validate_insert(
    txn: &Self::Txn,
    pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error>;

  /// Phase 1 (read-only): validates updating `old` to `new` without mutating any index.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before secondary key extractors run.
  fn validate_update(
    txn: &Self::Txn,
    pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error>;

  /// Phase 2 (infallible): applies an already-validated insert across every index in this set.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before bucket comparisons run.
  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone;

  /// Phase 2 (infallible): applies an already-validated update across every index (diffing old
  /// vs. new keys to avoid unnecessary deletions and spurious watch notifications).
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before bucket comparisons run.
  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone;

  /// Removes an existing row from every index in this set.
  ///
  /// Receives the materialized owned primary-key component slice so any `PrimaryKey::extract`
  /// guard has already been released before bucket comparisons run.
  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone;

  /// Finalizes staged mutations into the next immutable index set without firing watches.
  ///
  /// Takes `txn` by mutable reference so displaced rows and an `O(1)` clone of the committed
  /// index remain owned by `txn` until the outer database wrapper drops `txn` after unlock.
  fn commit(txn: &mut Self::Txn) -> Self;

  /// Fires watch notifications for every index that changed between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}

impl<Row, Pk: PrimaryKey<Row>> TableIndex<Row, Pk> for () {
  type Txn = ();
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const NEEDS_PER_ROW_REMOVE: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {}

  #[inline]
  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _row: &Row,
  ) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    _new: &Row,
  ) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn validate_insert(
    _txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _row: &Row,
  ) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn validate_update(
    _txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    _new: &Row,
  ) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn apply_insert(_txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], _row: &Row)
  where
    Row: CheapClone,
  {
  }

  #[inline]
  fn apply_update(
    _txn: &mut Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    _new: &Row,
  ) where
    Row: CheapClone,
  {
  }

  #[inline]
  fn remove(_txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], _old: &Row)
  where
    Row: CheapClone,
  {
  }

  #[inline]
  fn commit(_txn: &mut Self::Txn) -> Self {}

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

macro_rules! impl_table_index_tuple {
  ($(($idx:tt, $T:ident)),+ $(,)?) => {
    impl<Row, Pk: PrimaryKey<Row>, $($T: TableIndex<Row, Pk>),+> TableIndex<Row, Pk> for ($($T,)+) {
      type Txn = ($($T::Txn,)+);
      const SUPPORTS_CLEAN_VALIDATION: bool = true $(&& $T::SUPPORTS_CLEAN_VALIDATION)+;
      const NEEDS_PER_ROW_REMOVE: bool = false $(|| $T::NEEDS_PER_ROW_REMOVE)+;

      #[inline]
      fn begin(&self) -> Self::Txn {
        ($(self.$idx.begin(),)+)
      }

      #[inline]
      fn validate_insert_clean(
        &self,
        pk: &[<Pk::Key as RadixKey>::Owned],
        row: &Row,
      ) -> Result<(), Error> {
        $(self.$idx.validate_insert_clean(pk, row)?;)+
        Ok(())
      }

      #[inline]
      fn validate_update_clean(
        &self,
        pk: &[<Pk::Key as RadixKey>::Owned],
        old: &Row,
        new: &Row,
      ) -> Result<(), Error> {
        $(self.$idx.validate_update_clean(pk, old, new)?;)+
        Ok(())
      }

      #[inline]
      fn validate_insert(
        txn: &Self::Txn,
        pk: &[<Pk::Key as RadixKey>::Owned],
        row: &Row,
      ) -> Result<(), Error> {
        $($T::validate_insert(&txn.$idx, pk, row)?;)+
        Ok(())
      }

      #[inline]
      fn validate_update(
        txn: &Self::Txn,
        pk: &[<Pk::Key as RadixKey>::Owned],
        old: &Row,
        new: &Row,
      ) -> Result<(), Error> {
        $($T::validate_update(&txn.$idx, pk, old, new)?;)+
        Ok(())
      }

      #[inline]
      fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
      where
        Row: CheapClone,
      {
        $($T::apply_insert(&mut txn.$idx, pk, row);)+
      }

      #[inline]
      fn apply_update(
        txn: &mut Self::Txn,
        pk: &[<Pk::Key as RadixKey>::Owned],
        old: &Row,
        new: &Row,
      ) where
        Row: CheapClone,
      {
        $($T::apply_update(&mut txn.$idx, pk, old, new);)+
      }

      #[inline]
      fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
      where
        Row: CheapClone,
      {
        $($T::remove(&mut txn.$idx, pk, old);)+
      }

      #[inline]
      fn commit(txn: &mut Self::Txn) -> Self {
        ($($T::commit(&mut txn.$idx),)+)
      }

      #[cfg(feature = "watch")]
      #[inline]
      fn notify_changes_since(&self, old: &Self) {
        $(self.$idx.notify_changes_since(&old.$idx);)+
      }
    }
  };
}

impl_table_index_tuple!((0, I0));
impl_table_index_tuple!((0, I0), (1, I1));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4), (5, I5));
impl_table_index_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6)
);
impl_table_index_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6),
  (7, I7)
);

/// A unique secondary index mapping `E::Key -> Row` directly over `iradix::sync::Radix`
/// with zero key encoding.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E> {
  /// Creates an empty unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns the number of indexed rows.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no rows are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    &self.trie
  }

  /// Looks up a row by exact unique key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key())
  }

  /// Returns the row with the smallest indexed key, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest indexed key, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().map(|(_, row)| row)
  }

  /// Iterates over every indexed row in ascending key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    RowIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending key order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Returns the row whose indexed key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get_ancestor(key.as_query_key())
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch(key.as_query_key())
  }

  /// Looks up `key` and arms a [`Watch`] against the same immutable snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_watch<Q>(&self, key: &Q) -> Watched<Option<&Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (value, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(value, watch)
  }

  /// Arms a [`Watch`] on every key starting with `prefix` (inclusive of exact matches).
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_prefix<Q>(&self, prefix: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch_prefix(prefix.as_query_key())
  }

  /// Iterates over rows whose key starts with `prefix` and arms a prefix [`Watch`] against the
  /// same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<RowIter<'_, <E::Key as RadixKey>::Owned, Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let watch = self.trie.watch_prefix(q);
    Watched::new(
      RowIter::descendants(self.trie.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for UniqueIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>> CheapClone for UniqueIndex<Row, E> {}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`UniqueIndex`].
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>> {
  state: SyncIndexState<<E::Key as RadixKey>::Owned, Row>,
  deferred_rows: DeferredRows<Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for UniqueIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some() || !self.deferred_rows.is_empty() {
      drop_index_txn_parts(self.state.take(), core::mem::take(&mut self.deferred_rows));
    }
  }
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Row> {
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn active_parts_mut(
    &mut self,
  ) -> ActiveIndexParts<'_, RadixTxn<<E::Key as RadixKey>::Owned, Row>, Row> {
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (trie, &mut self.deferred_rows),
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    UniqueIndexTxn {
      state: Some(IndexTxnState::Active(self.trie.txn())),
      deferred_rows: DeferredRows::new(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if self.trie.get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let old_key = extract_owned_key::<Row, E>(old);
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || self.trie.get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let trie = txn.trie();
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if trie.get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let trie = txn.trie();
    let old_key = extract_owned_key::<Row, E>(old);
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || trie.get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    }
  }

  #[inline]
  fn apply_insert(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows) = txn.active_parts_mut();
    if let Some(key) = extract_owned_key::<Row, E>(row)
      && let Some(replaced) = trie.insert(key.as_slice(), row.cheap_clone())
    {
      deferred_rows.push(replaced);
    }
  }

  #[inline]
  fn apply_update(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows) = txn.active_parts_mut();
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if !unchanged && let Some(removed) = trie.remove(ok) {
        deferred_rows.push(removed);
      }
    }
    if let Some(nk) = new_key.as_deref()
      && let Some(replaced) = trie.insert(nk, new.cheap_clone())
    {
      deferred_rows.push(replaced);
    }
  }

  #[inline]
  fn remove(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows) = txn.active_parts_mut();
    if let Some(ok) = extract_owned_key::<Row, E>(old)
      && let Some(removed) = trie.remove(ok.as_slice())
    {
      deferred_rows.push(removed);
    }
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    let trie = trie.commit();
    txn.state = Some(IndexTxnState::Committed {
      _snapshot: trie.clone(),
    });
    Self {
      trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}

/// Inserts or replaces `row` inside the bucket at `key` in a staged bucket radix transaction,
/// keeping detached buckets and partial COW clones in `scratch` and deferring any displaced row
/// clone into `deferred_rows`.
#[inline]
fn bucket_txn_insert<Row, Pk, K>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row>>,
  deferred_rows: &mut DeferredRows<Row>,
  scratch: &mut BucketScratch<Row>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
  row: &Row,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let next = match trie.remove(key) {
    Some(bucket) => {
      scratch.set_bucket(bucket);
      if let Some(old) = scratch.insert_in_place::<Pk, _>(pk, row) {
        deferred_rows.push(old);
      }
      scratch
        .take_bucket()
        .expect("insert_in_place leaves bucket staged")
    }
    None => Bucket::single(row.cheap_clone()),
  };
  let _ = trie.insert(key, next);
}

/// Removes `pk` from the bucket at `key` in a staged bucket radix transaction, keeping detached
/// buckets and partial COW clones in `scratch`, pruning empty buckets, and deferring any removed
/// row clone into `deferred_rows`.
#[inline]
fn bucket_txn_remove<Row, Pk, K>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row>>,
  deferred_rows: &mut DeferredRows<Row>,
  scratch: &mut BucketScratch<Row>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  if let Some(bucket) = trie.remove(key) {
    scratch.set_bucket(bucket);
    if let Some(old) = scratch.remove_in_place::<Pk, _>(pk) {
      deferred_rows.push(old);
    }
    if let Some(remaining) = scratch.take_bucket() {
      let _ = trie.insert(key, remaining);
    }
  }
}

/// A non-unique secondary index mapping `E::Key -> Bucket<Row>` with zero key encoding.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E> {
  /// Creates an empty non-unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key())
  }

  /// Returns the number of rows matching `key` exactly in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) matching exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) matching exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::last)
  }

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch(key.as_query_key())
  }

  /// Returns the [`Bucket`] at exact `key` and arms a [`Watch`] against the same immutable
  /// snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_bucket_watch<Q>(&self, key: &Q) -> Watched<Option<&Bucket<Row>>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(bucket, watch)
  }

  /// Iterates over all rows matching exact `key` and arms a [`Watch`] against the same immutable
  /// snapshot in a single trie walk.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_exact_watch<Q>(&self, key: &Q) -> Watched<ExactBucketIter<'_, Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(ExactBucketIter::new(bucket, false), watch)
  }

  /// Arms a [`Watch`] on every key starting with `prefix` (inclusive of exact matches).
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_prefix<Q>(&self, prefix: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch_prefix(prefix.as_query_key())
  }

  /// Iterates over all rows whose key starts with `prefix` and arms a prefix [`Watch`] against
  /// the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let watch = self.trie.watch_prefix(q);
    Watched::new(
      BucketedIter::descendants(self.trie.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for SecondaryIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>> CheapClone for SecondaryIndex<Row, E> {}

impl<Row, E: KeyExtractor<Row>> Default for SecondaryIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`SecondaryIndex`].
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>> {
  state: SyncIndexState<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  scratch: BucketScratch<Row>,
  deferred_rows: DeferredRows<Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for SecondaryIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some() || !self.scratch.is_empty() || !self.deferred_rows.is_empty() {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn active_parts_mut(&mut self) -> SyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (trie, &mut self.deferred_rows, &mut self.scratch),
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E>
{
  type Txn = SecondaryIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    SecondaryIndexTxn {
      state: Some(IndexTxnState::Active(self.trie.txn())),
      scratch: BucketScratch::new(),
      deferred_rows: DeferredRows::new(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    if let Some(key) = extract_owned_key::<Row, E>(row) {
      bucket_txn_insert::<Row, Pk, _>(trie, deferred_rows, scratch, key.as_slice(), pk, row);
    }
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if unchanged {
        bucket_txn_insert::<Row, Pk, _>(trie, deferred_rows, scratch, ok, pk, new);
        return;
      }
      bucket_txn_remove::<Row, Pk, _>(trie, deferred_rows, scratch, ok, pk);
    }
    if let Some(nk) = new_key.as_deref() {
      bucket_txn_insert::<Row, Pk, _>(trie, deferred_rows, scratch, nk, pk, new);
    }
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    if let Some(ok) = extract_owned_key::<Row, E>(old) {
      bucket_txn_remove::<Row, Pk, _>(trie, deferred_rows, scratch, ok.as_slice(), pk);
    }
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    let trie = trie.commit();
    txn.state = Some(IndexTxnState::Committed {
      _snapshot: trie.clone(),
    });
    Self {
      trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}

/// A one-to-many secondary index mapping each extracted `E::Key -> Bucket<Row>` with zero key
/// encoding.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E> {
  /// Creates an empty multi-value secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key())
  }

  /// Returns the number of rows indexed under exact `key` in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) indexed under exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) indexed under exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::last)
  }

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows having a key `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch(key.as_query_key())
  }

  /// Returns the [`Bucket`] at exact `key` and arms a [`Watch`] against the same immutable
  /// snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_bucket_watch<Q>(&self, key: &Q) -> Watched<Option<&Bucket<Row>>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(bucket, watch)
  }

  /// Iterates over all rows indexed under exact `key` and arms a [`Watch`] against the same
  /// immutable snapshot in a single trie walk.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_exact_watch<Q>(&self, key: &Q) -> Watched<ExactBucketIter<'_, Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(ExactBucketIter::new(bucket, false), watch)
  }

  /// Arms a [`Watch`] on every key starting with `prefix` (inclusive of exact matches).
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_prefix<Q>(&self, prefix: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.watch_prefix(prefix.as_query_key())
  }

  /// Iterates over all rows having a key starting with `prefix` and arms a prefix [`Watch`]
  /// against the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let watch = self.trie.watch_prefix(q);
    Watched::new(
      BucketedIter::descendants(self.trie.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: MultiKeyExtractor<Row>> Clone for MultiIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>> CheapClone for MultiIndex<Row, E> {}

impl<Row, E: MultiKeyExtractor<Row>> Default for MultiIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`MultiIndex`].
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>> {
  state: SyncIndexState<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  scratch: BucketScratch<Row>,
  deferred_rows: DeferredRows<Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: MultiKeyExtractor<Row>> Drop for MultiIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some() || !self.scratch.is_empty() || !self.deferred_rows.is_empty() {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn active_parts_mut(&mut self) -> SyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (trie, &mut self.deferred_rows, &mut self.scratch),
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>> TableIndex<Row, Pk>
  for MultiIndex<Row, E>
{
  type Txn = MultiIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    MultiIndexTxn {
      state: Some(IndexTxnState::Active(self.trie.txn())),
      scratch: BucketScratch::new(),
      deferred_rows: DeferredRows::new(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    let keys = collect_multi_keys::<Row, E>(row);
    for key in keys.iter() {
      bucket_txn_insert::<Row, Pk, _>(trie, deferred_rows, scratch, key, pk, row);
    }
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    diff_multi_keys::<Row, E>(old, new, |op| match op {
      MultiKeyOp::Remove(ok) => {
        bucket_txn_remove::<Row, Pk, _>(trie, deferred_rows, scratch, ok, pk)
      }
      MultiKeyOp::Insert(nk) => {
        bucket_txn_insert::<Row, Pk, _>(trie, deferred_rows, scratch, nk, pk, new)
      }
    });
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    let (trie, deferred_rows, scratch) = txn.active_parts_mut();
    let keys = collect_multi_keys::<Row, E>(old);
    for ok in keys.iter() {
      bucket_txn_remove::<Row, Pk, _>(trie, deferred_rows, scratch, ok, pk);
    }
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    let trie = trie.commit();
    txn.state = Some(IndexTxnState::Committed {
      _snapshot: trie.clone(),
    });
    Self {
      trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}

#[cfg(test)]
mod deferred_rows_tests {
  use std::string::String;

  use super::DeferredRows;

  #[test]
  fn deferred_rows_skips_drop_free_types_and_retains_drop_types() {
    let mut copy_rows = DeferredRows::<u64>::new();
    for i in 0..128 {
      copy_rows.push(i);
    }
    assert!(copy_rows._rows.is_empty());
    assert_eq!(copy_rows._rows.capacity(), 0);

    let mut drop_rows = DeferredRows::<String>::new();
    drop_rows.push(String::from("kept"));
    assert_eq!(drop_rows._rows.len(), 1);
  }
}
