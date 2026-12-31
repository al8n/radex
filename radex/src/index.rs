use core::{alloc::Allocator, cmp::Ordering, marker::PhantomData, ops::Deref};
use std::{alloc::Global, vec::Vec};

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
  Bucket, BucketedIter, Error, ExactBucketIter, QueryKey, RowIter,
  key::{append_owned_key, cmp_owned_to_key, fill_owned_key, trim_scratch},
};

/// Key-count threshold below which [`MultiIndex`] update diffing uses a linear scan over the
/// collected key buffer; above this threshold, keys are sorted and deduplicated for
/// `O((M + N) log N)` diffing.
pub(crate) const MULTI_DIFF_LINEAR_THRESHOLD: usize = 16;

#[cold]
#[inline(never)]
pub(crate) const fn index_txn_invalidated() -> ! {
  panic!("index transaction was invalidated by an earlier panic during mutation")
}

pub(crate) enum MultiKeyOp<'a, C> {
  Remove(&'a [C]),
  Insert(&'a [C]),
}

/// Flat owned key buffer used during [`MultiIndex`] mutations so no two extractor iterators or
/// `Ref<'_>` handles are ever alive simultaneously, and no extractor borrow overlaps bucket
/// primary-key comparisons.
///
/// Deduplicates keys incrementally before copying into `data` so duplicate-heavy extractors do
/// not allocate memory proportional to duplicate count.
pub(crate) struct OwnedKeySet<C, A: Allocator> {
  data: Vec<C, A>,
  ranges: Vec<(usize, usize), A>,
}

impl<C, A: Allocator> OwnedKeySet<C, A> {
  #[inline]
  pub(crate) fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      data: Vec::new_in(alloc.clone()),
      ranges: Vec::new_in(alloc),
    }
  }

  #[inline]
  pub(crate) fn clear(&mut self) {
    self.data.clear();
    self.ranges.clear();
  }

  #[inline]
  pub(crate) fn trim_scratch(&mut self) {
    trim_scratch(&mut self.data);
    trim_scratch(&mut self.ranges);
  }

  #[inline]
  pub(crate) fn iter(&self) -> impl Iterator<Item = &[C]> {
    self.ranges.iter().map(|&(s, e)| &self.data[s..e])
  }

  fn insert_unique<K>(&mut self, key: &K, seen: &mut Option<iradix::unsync::Radix<C, (), A>>)
  where
    C: Ord + Clone,
    K: RadixKey<Owned = C> + ?Sized,
    A: Clone,
  {
    if let Some(trie) = seen.as_mut() {
      if trie.get(key).is_some() {
        return;
      }
      let start = self.data.len();
      append_owned_key(&mut self.data, key);
      let end = self.data.len();
      self.ranges.push((start, end));
      trie.insert(&self.data[start..end], ());
      return;
    }

    if self
      .ranges
      .iter()
      .any(|&(s, e)| cmp_owned_to_key(&self.data[s..e], key) == Ordering::Equal)
    {
      return;
    }

    let start = self.data.len();
    append_owned_key(&mut self.data, key);
    let end = self.data.len();
    self.ranges.push((start, end));

    if self.ranges.len() > MULTI_DIFF_LINEAR_THRESHOLD {
      let mut trie = iradix::unsync::Radix::new_in(self.data.allocator().clone());
      for &(s, e) in &self.ranges {
        trie.insert(&self.data[s..e], ());
      }
      *seen = Some(trie);
    }
  }
}

const INLINE_KEY_CAP: usize = 32;

/// Materialized single extracted key kept on the stack for keys up to `INLINE_KEY_CAP` components
/// and spilling to a heap `Vec` only for longer keys, so `UniqueIndex` update validation avoids
/// per-update heap allocation while still releasing `E::extract(old)` before `E::extract(new)`.
pub(crate) struct SmallOwnedKey<C, A: Allocator> {
  buf: [Option<C>; INLINE_KEY_CAP],
  len: usize,
  overflow: Option<Vec<C, A>>,
}

impl<C, A: Allocator> SmallOwnedKey<C, A> {
  #[inline]
  pub(crate) fn extract<Row, E: KeyExtractor<Row>>(row: &Row, alloc: A) -> Option<Self>
  where
    E::Key: RadixKey<Owned = C>,
  {
    let key = E::extract(row)?;
    let mut iter = E::Key::components(&*key);
    let (lo, hi) = iter.size_hint();
    if lo > INLINE_KEY_CAP {
      let cap = hi.map_or(lo, |upper| upper.min(lo.saturating_mul(4).max(64)));
      let mut vec = Vec::with_capacity_in(cap, alloc);
      vec.extend(iter.map(E::Key::to_owned));
      return Some(Self {
        buf: [const { None }; INLINE_KEY_CAP],
        len: 0,
        overflow: Some(vec),
      });
    }
    let mut buf = [const { None }; INLINE_KEY_CAP];
    let mut len = 0;
    for comp in &mut iter {
      if len == INLINE_KEY_CAP {
        let extra = hi.unwrap_or(INLINE_KEY_CAP * 2).max(INLINE_KEY_CAP + 1);
        let cap = extra.min(INLINE_KEY_CAP * 4);
        let mut vec = Vec::with_capacity_in(cap, alloc);
        for slot in &mut buf {
          if let Some(c) = slot.take() {
            vec.push(c);
          }
        }
        vec.push(E::Key::to_owned(comp));
        vec.extend(iter.map(E::Key::to_owned));
        return Some(Self {
          buf,
          len: 0,
          overflow: Some(vec),
        });
      }
      buf[len] = Some(E::Key::to_owned(comp));
      len += 1;
    }
    Some(Self {
      buf,
      len,
      overflow: None,
    })
  }

  #[inline]
  pub(crate) fn eq_key<K: RadixKey<Owned = C> + ?Sized>(&self, walked: &K) -> bool {
    if let Some(vec) = &self.overflow {
      return cmp_owned_to_key(vec, walked) == Ordering::Equal;
    }
    let mut si = self.buf[..self.len].iter();
    let mut wi = K::components(walked);
    loop {
      match (si.next(), wi.next()) {
        (Some(Some(s)), Some(w)) => {
          if K::compare(s, w) != Ordering::Equal {
            return false;
          }
        }
        (None, None) => return true,
        _ => return false,
      }
    }
  }
}

/// Collects all extracted multi-index keys into a reusable deduplicated flat owned component
/// buffer, dropping each `E::Ref<'_>` before advancing and dropping the extractor iterator before
/// returning.
pub(crate) fn collect_multi_keys_into<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone>(
  row: &Row,
  set: &mut OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
) {
  set.clear();
  let mut seen = None;
  for k in E::extract(row) {
    set.insert_unique(&*k, &mut seen);
  }
}

/// Diffs old vs. new multi-key sets into reusable buffers, invoking `on_op` with
/// [`MultiKeyOp::Remove`] for keys removed from `old` and [`MultiKeyOp::Insert`] for every unique
/// key in `new` (updating retained rows without unlinking them first).
///
/// Materializes keys incrementally into compact owned component buffers one iterator at a time,
/// dropping each yielded `E::Ref<'_>` before advancing and dropping each extractor iterator before
/// calling the next extractor or `on_op`. Uses a linear scan for `<= 16` unique keys and a local
/// radix trie above the threshold so duplicates are rejected before copying.
pub(crate) fn diff_multi_keys_into<Row, E, A>(
  old: &Row,
  new: &Row,
  new_set: &mut OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  removed_set: &mut OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  mut on_op: impl FnMut(MultiKeyOp<'_, <E::Key as RadixKey>::Owned>),
) where
  E: MultiKeyExtractor<Row>,
  A: Allocator + Clone,
{
  new_set.clear();
  let mut new_seen = None;
  for nk in E::extract(new) {
    new_set.insert_unique(&*nk, &mut new_seen);
  }

  removed_set.clear();
  let mut removed_seen = None;
  for ok in E::extract(old) {
    let retained = match &new_seen {
      Some(trie) => trie.get(&*ok).is_some(),
      None => new_set
        .ranges
        .iter()
        .any(|&(s, e)| cmp_owned_to_key(&new_set.data[s..e], &*ok) == Ordering::Equal),
    };
    if !retained {
      removed_set.insert_unique(&*ok, &mut removed_seen);
    }
  }
  drop(new_seen);
  drop(removed_seen);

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

  /// Internal capability flag for built-in index sets that can clear their staged tries in `O(1)`
  /// without visiting individual rows.
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = false;

  /// Internal capability flag indicating whether [`validate_insert_clean`](Self::validate_insert_clean)
  /// or [`validate_update_clean`](Self::validate_update_clean) reads the `pk` argument.
  ///
  /// Defaults to `true` so custom implementations always receive the materialized primary key.
  /// Built-in indexes set this to `false` so clean-table pre-validation skips allocating `pk`.
  #[doc(hidden)]
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = true;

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

  /// Internal `O(1)` bulk clear invoked when [`__SUPPORTS_BULK_CLEAR`](Self::__SUPPORTS_BULK_CLEAR)
  /// is `true`.
  #[doc(hidden)]
  #[inline]
  fn __clear(_txn: &mut Self::Txn) {}

  /// Finalizes staged mutations into the next immutable index set without firing watches.
  fn commit(txn: Self::Txn) -> Self;

  /// Fires watch notifications for every index that changed between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}

impl<Row, Pk: PrimaryKey<Row>> TableIndex<Row, Pk> for () {
  type Txn = ();
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const NEEDS_PER_ROW_REMOVE: bool = false;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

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
  fn commit(_txn: Self::Txn) -> Self {}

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
      const __SUPPORTS_BULK_CLEAR: bool = true $(&& $T::__SUPPORTS_BULK_CLEAR)+;
      const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false $(|| $T::__NEEDS_PK_FOR_CLEAN_VALIDATION)+;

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
      fn __clear(txn: &mut Self::Txn) {
        $($T::__clear(&mut txn.$idx);)+
      }

      #[inline]
      fn commit(txn: Self::Txn) -> Self {
        ($($T::commit(txn.$idx),)+)
      }

      #[cfg(feature = "watch")]
      #[inline]
      fn notify_changes_since(&self, old: &Self) {
        let hooks: &[fn(&Self, &Self)] = &[
          $(|cur, prev| cur.$idx.notify_changes_since(&prev.$idx),)+
        ];
        crate::__private::notify_fanout(self, old, hooks);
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
pub struct UniqueIndex<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E, Global> {
  /// Creates an empty unique secondary index using the global allocator.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }

  /// Creates an empty unique secondary index using the global allocator.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> UniqueIndex<Row, E, A> {
  /// Creates an empty unique secondary index backed by `alloc`.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Creates an empty unique secondary index backed by `alloc`.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row, A> {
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

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> UniqueIndex<Row, E, A> {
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
  pub fn iter(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    RowIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    RowIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    RowIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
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
  ) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Iterates over rows whose key starts with `prefix` and arms a prefix [`Watch`] against the
  /// same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>>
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
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> Clone for UniqueIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> CheapClone for UniqueIndex<Row, E, A> {}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: KeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a UniqueIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = RowIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for a [`UniqueIndex`].
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Row, A>,
  #[cfg(feature = "watch")]
  base: Radix<<E::Key as RadixKey>::Owned, Row, A>,
  key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  alt_key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> UniqueIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Row, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for UniqueIndex<Row, E, A>
{
  type Txn = UniqueIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    UniqueIndexTxn {
      trie: self.trie.txn(),
      #[cfg(feature = "watch")]
      base: self.trie.clone(),
      key_buf: Vec::new_in(alloc.clone()),
      alt_key_buf: Vec::new_in(alloc),
      invalidated: false,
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
    let old_key = SmallOwnedKey::extract::<Row, E>(old, self.trie.allocator());
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key.as_ref().is_some_and(|ok| ok.eq_key(&*new_key));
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
    if txn.invalidated {
      index_txn_invalidated();
    }
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if txn.trie.get(&*key).is_some() {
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
    if txn.invalidated {
      index_txn_invalidated();
    }
    let old_key = SmallOwnedKey::extract::<Row, E>(old, txn.trie.allocator());
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key.as_ref().is_some_and(|ok| ok.eq_key(&*new_key));
        if unchanged || txn.trie.get(&*new_key).is_none() {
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
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let UniqueIndexTxn { trie, key_buf, .. } = txn;
      let has_key = if let Some(key) = E::extract(row) {
        fill_owned_key(key_buf, &*key);
        true
      } else {
        false
      };
      if has_key {
        trie.insert(key_buf.as_slice(), row.cheap_clone());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn apply_update(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      enum UniqueUpdateAction {
        None,
        RemoveOld,
        ReplaceInKeyBuf,
        RemoveOldAndInsertAlt,
      }

      let UniqueIndexTxn {
        trie,
        key_buf,
        alt_key_buf,
        ..
      } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      let action = if let Some(nk) = E::extract(new) {
        if !has_old {
          fill_owned_key(key_buf, &*nk);
          UniqueUpdateAction::ReplaceInKeyBuf
        } else if cmp_owned_to_key(key_buf, &*nk) == Ordering::Equal {
          UniqueUpdateAction::ReplaceInKeyBuf
        } else {
          fill_owned_key(alt_key_buf, &*nk);
          UniqueUpdateAction::RemoveOldAndInsertAlt
        }
      } else if has_old {
        UniqueUpdateAction::RemoveOld
      } else {
        UniqueUpdateAction::None
      };
      match action {
        UniqueUpdateAction::None => {}
        UniqueUpdateAction::RemoveOld => {
          trie.remove(key_buf.as_slice());
        }
        UniqueUpdateAction::ReplaceInKeyBuf => {
          trie.insert(key_buf.as_slice(), new.cheap_clone());
        }
        UniqueUpdateAction::RemoveOldAndInsertAlt => {
          trie.remove(key_buf.as_slice());
          trie.insert(alt_key_buf.as_slice(), new.cheap_clone());
        }
      }
      trim_scratch(key_buf);
      trim_scratch(alt_key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn remove(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let UniqueIndexTxn { trie, key_buf, .. } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      if has_old {
        trie.remove(key_buf.as_slice());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    #[cfg(feature = "watch")]
    let trie = if txn.trie.is_empty() && txn.base.is_empty() {
      txn.base
    } else {
      txn.trie.commit()
    };
    #[cfg(not(feature = "watch"))]
    let trie = txn.trie.commit();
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

/// Inserts or replaces `row` inside the bucket at `key` in a staged bucket radix transaction.
#[inline]
fn bucket_txn_insert<Row, Pk, K, A>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row, A>, A>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
  row: Row,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
  A: Allocator + Clone,
{
  let next = match trie.remove(key) {
    Some(bucket) => bucket.insert_key::<Pk, _>(pk, row),
    None => Bucket::single_in(row, trie.allocator().clone()),
  };
  trie.insert(key, next);
}

/// Removes `pk` from the bucket at `key` in a staged bucket radix transaction, pruning empty
/// buckets.
#[inline]
fn bucket_txn_remove<Row, Pk, K, A>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row, A>, A>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
  A: Allocator + Clone,
{
  if let Some(bucket) = trie.remove(key)
    && let Some(remaining) = bucket.remove_key::<Pk, _>(pk)
  {
    trie.insert(key, remaining);
  }
}

/// A non-unique secondary index mapping `E::Key -> Bucket<Row, A>` with zero key encoding.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E, Global> {
  /// Creates an empty non-unique secondary index using the global allocator.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }

  /// Creates an empty non-unique secondary index using the global allocator.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> SecondaryIndex<Row, E, A> {
  /// Creates an empty non-unique secondary index backed by `alloc`.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Creates an empty non-unique secondary index backed by `alloc`.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row, A>>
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
  pub fn get_bucket_watch<Q>(&self, key: &Q) -> Watched<Option<&Bucket<Row, A>>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(bucket, watch)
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

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> SecondaryIndex<Row, E, A> {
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

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows matching exact `key` and arms a [`Watch`] against the same immutable
  /// snapshot in a single trie walk.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_exact_watch<Q>(&self, key: &Q) -> Watched<ExactBucketIter<'_, Row, A>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(ExactBucketIter::new(bucket, false), watch)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(
    &self,
    prefix: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(
    &self,
    lower: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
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
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` and arms a prefix [`Watch`] against
  /// the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>>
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
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> Clone for SecondaryIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> CheapClone for SecondaryIndex<Row, E, A> {}

impl<Row, E: KeyExtractor<Row>> Default for SecondaryIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: KeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a SecondaryIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = BucketedIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for a [`SecondaryIndex`].
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  #[cfg(feature = "watch")]
  base: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  alt_key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> SecondaryIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E, A>
{
  type Txn = SecondaryIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    SecondaryIndexTxn {
      trie: self.trie.txn(),
      #[cfg(feature = "watch")]
      base: self.trie.clone(),
      key_buf: Vec::new_in(alloc.clone()),
      alt_key_buf: Vec::new_in(alloc),
      invalidated: false,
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
    if txn.invalidated {
      index_txn_invalidated();
    }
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
    if txn.invalidated {
      index_txn_invalidated();
    }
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
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn { trie, key_buf, .. } = txn;
      let has_key = if let Some(key) = E::extract(row) {
        fill_owned_key(key_buf, &*key);
        true
      } else {
        false
      };
      if has_key {
        bucket_txn_insert::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk, row.cheap_clone());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn {
        trie,
        key_buf,
        alt_key_buf,
        ..
      } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      let has_new = if let Some(nk) = E::extract(new) {
        fill_owned_key(alt_key_buf, &*nk);
        true
      } else {
        false
      };
      if has_old {
        if has_new && key_buf.as_slice() == alt_key_buf.as_slice() {
          bucket_txn_insert::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk, new.cheap_clone());
        } else {
          bucket_txn_remove::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk);
          if has_new {
            bucket_txn_insert::<Row, Pk, _, A>(trie, alt_key_buf.as_slice(), pk, new.cheap_clone());
          }
        }
      } else if has_new {
        bucket_txn_insert::<Row, Pk, _, A>(trie, alt_key_buf.as_slice(), pk, new.cheap_clone());
      }
      trim_scratch(key_buf);
      trim_scratch(alt_key_buf);
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn { trie, key_buf, .. } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      if has_old {
        bucket_txn_remove::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk);
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    #[cfg(feature = "watch")]
    let trie = if txn.trie.is_empty() && txn.base.is_empty() {
      txn.base
    } else {
      txn.trie.commit()
    };
    #[cfg(not(feature = "watch"))]
    let trie = txn.trie.commit();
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

/// A one-to-many secondary index mapping each extracted `E::Key -> Bucket<Row, A>` with zero key
/// encoding.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E, Global> {
  /// Creates an empty multi-value secondary index using the global allocator.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }

  /// Creates an empty multi-value secondary index using the global allocator.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator> MultiIndex<Row, E, A> {
  /// Creates an empty multi-value secondary index backed by `alloc`.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Creates an empty multi-value secondary index backed by `alloc`.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row, A>>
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
  pub fn get_bucket_watch<Q>(&self, key: &Q) -> Watched<Option<&Bucket<Row, A>>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(bucket, watch)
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

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie.watch_prefix(empty)
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> MultiIndex<Row, E, A> {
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

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows indexed under exact `key` and arms a [`Watch`] against the same
  /// immutable snapshot in a single trie walk.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_exact_watch<Q>(&self, key: &Q) -> Watched<ExactBucketIter<'_, Row, A>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (bucket, watch) = self.trie.get_watch(key.as_query_key());
    Watched::new(ExactBucketIter::new(bucket, false), watch)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(
    &self,
    prefix: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(
    &self,
    lower: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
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
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` and arms a prefix [`Watch`]
  /// against the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>>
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
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> Clone for MultiIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> CheapClone for MultiIndex<Row, E, A> {}

impl<Row, E: MultiKeyExtractor<Row>> Default for MultiIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a MultiIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = BucketedIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for a [`MultiIndex`].
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>, A: Allocator = Global> {
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  #[cfg(feature = "watch")]
  base: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  new_set: OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  removed_set: OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator> MultiIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for MultiIndex<Row, E, A>
{
  type Txn = MultiIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    MultiIndexTxn {
      trie: self.trie.txn(),
      #[cfg(feature = "watch")]
      base: self.trie.clone(),
      new_set: OwnedKeySet::new_in(alloc.clone()),
      removed_set: OwnedKeySet::new_in(alloc),
      invalidated: false,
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
    if txn.invalidated {
      index_txn_invalidated();
    }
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
    if txn.invalidated {
      index_txn_invalidated();
    }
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
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn { trie, new_set, .. } = txn;
      collect_multi_keys_into::<Row, E, A>(row, new_set);
      for key in new_set.iter() {
        bucket_txn_insert::<Row, Pk, _, A>(trie, key, pk, row.cheap_clone());
      }
      new_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn {
        trie,
        new_set,
        removed_set,
        ..
      } = txn;
      diff_multi_keys_into::<Row, E, A>(old, new, new_set, removed_set, |op| match op {
        MultiKeyOp::Remove(ok) => bucket_txn_remove::<Row, Pk, _, A>(trie, ok, pk),
        MultiKeyOp::Insert(nk) => {
          bucket_txn_insert::<Row, Pk, _, A>(trie, nk, pk, new.cheap_clone())
        }
      });
      new_set.trim_scratch();
      removed_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn { trie, new_set, .. } = txn;
      collect_multi_keys_into::<Row, E, A>(old, new_set);
      for ok in new_set.iter() {
        bucket_txn_remove::<Row, Pk, _, A>(trie, ok, pk);
      }
      new_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    #[cfg(feature = "watch")]
    let trie = if txn.trie.is_empty() && txn.base.is_empty() {
      txn.base
    } else {
      txn.trie.commit()
    };
    #[cfg(not(feature = "watch"))]
    let trie = txn.trie.commit();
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
