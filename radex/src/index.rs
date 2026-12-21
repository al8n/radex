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
  pub(crate) fn drop_isolated(&mut self, first_panic: &mut Option<crate::PanicPayload>) {
    while let Some(row) = self._rows.pop() {
      crate::catch_first_panic_leaf(first_panic, || drop(row));
    }
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_non_empty(&mut self) {
    let mut first_panic = None;
    self.drop_isolated(&mut first_panic);
    if let Some(payload) = first_panic {
      crate::finish_drop_panic(payload);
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

/// Retained pre-mutation index snapshot and any intra-transaction snapshots kept alive until
/// transaction teardown after writer unlock.
pub(crate) struct RetainedIndexRoots<R> {
  base: Option<R>,
  deferred_roots: Vec<R>,
}

impl<R> Default for RetainedIndexRoots<R> {
  #[inline]
  fn default() -> Self {
    Self::empty()
  }
}

impl<R> RetainedIndexRoots<R> {
  #[inline]
  pub(crate) const fn empty() -> Self {
    Self {
      base: None,
      deferred_roots: Vec::new(),
    }
  }

  #[inline]
  pub(crate) const fn with_base(base: R) -> Self {
    Self {
      base: Some(base),
      deferred_roots: Vec::new(),
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  pub(crate) fn base(&self) -> Option<&R> {
    self.base.as_ref()
  }

  #[inline]
  pub(crate) fn latest_snapshot(&self) -> Option<&R> {
    self.deferred_roots.last().or(self.base.as_ref())
  }

  #[inline]
  pub(crate) fn push_deferred(&mut self, root: R) {
    self.deferred_roots.push(root);
  }

  #[cfg(test)]
  #[inline]
  pub(crate) fn deferred_len(&self) -> usize {
    self.deferred_roots.len()
  }

  #[cfg(feature = "std")]
  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.base.is_none() && self.deferred_roots.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  pub(crate) fn drop_isolated(&mut self, first_panic: &mut Option<crate::PanicPayload>) {
    while let Some(root) = self.deferred_roots.pop() {
      crate::catch_first_panic_leaf(first_panic, || drop(root));
    }
    if let Some(base) = self.base.take() {
      crate::catch_first_panic_leaf(first_panic, || drop(base));
    }
  }
}

pub(crate) enum IndexTxnState<T, S> {
  Active(T),
  Committed {
    #[cfg(feature = "watch")]
    _dropped_txn: Option<T>,
    _snapshot: S,
  },
}

type SyncIndexState<C, V> = Option<IndexTxnState<RadixTxn<C, V>, Radix<C, V>>>;

#[inline]
fn commit_sync_index_trie<C, V>(
  state: &mut SyncIndexState<C, V>,
  roots: &RetainedIndexRoots<Radix<C, V>>,
) -> Radix<C, V> {
  if !matches!(state, Some(IndexTxnState::Active(_))) {
    index_txn_committed();
  }
  let Some(IndexTxnState::Active(trie)) = state.take() else {
    unreachable!()
  };
  #[cfg(feature = "watch")]
  let (committed, dropped_txn) = if trie.is_empty()
    && let Some(base) = roots.base()
    && base.is_empty()
  {
    (base.clone(), Some(trie))
  } else {
    (trie.commit(), None)
  };
  #[cfg(not(feature = "watch"))]
  let committed = {
    let _ = roots;
    trie.commit()
  };
  *state = Some(IndexTxnState::Committed {
    #[cfg(feature = "watch")]
    _dropped_txn: dropped_txn,
    _snapshot: committed.clone(),
  });
  committed
}

type SyncUniqueIndexParts<'a, C, Row> = (
  &'a mut RadixTxn<C, Row>,
  &'a mut RetainedIndexRoots<Radix<C, Row>>,
  &'a mut DeferredRows<Row>,
);

type SyncBucketIndexParts<'a, C, Row> = (
  &'a mut RadixTxn<C, Bucket<Row>>,
  &'a mut RetainedIndexRoots<Radix<C, Bucket<Row>>>,
  &'a mut DeferredRows<Row>,
  &'a mut BucketScratch<Row>,
);

#[cold]
#[inline(never)]
pub(crate) const fn index_txn_committed() -> ! {
  panic!("index transaction has already been committed")
}

#[cold]
#[inline(never)]
pub(crate) const fn index_txn_invalidated() -> ! {
  panic!("index transaction was invalidated by a panic during a previous mutation")
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn drop_index_txn_parts<T, S, Row>(
  state: Option<IndexTxnState<T, S>>,
  mut roots: RetainedIndexRoots<S>,
  mut deferred_rows: DeferredRows<Row>,
) {
  let mut first_panic = None;
  crate::catch_first_panic_leaf(&mut first_panic, || drop(state));
  roots.drop_isolated(&mut first_panic);
  deferred_rows.drop_isolated(&mut first_panic);
  if let Some(payload) = first_panic {
    crate::finish_drop_panic(payload);
  }
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_bucket_index_txn_parts<T, S, Row>(
  state: Option<IndexTxnState<T, S>>,
  mut scratch: BucketScratch<Row>,
  mut roots: RetainedIndexRoots<S>,
  mut deferred_rows: DeferredRows<Row>,
) {
  let mut first_panic = None;
  crate::catch_first_panic_leaf(&mut first_panic, || drop(state));
  scratch.drop_isolated(&mut first_panic);
  roots.drop_isolated(&mut first_panic);
  deferred_rows.drop_isolated(&mut first_panic);
  if let Some(payload) = first_panic {
    crate::finish_drop_panic(payload);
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
  data: crate::KeyBufGuard<C>,
  ranges: Vec<(usize, usize)>,
}

impl<C> OwnedKeySet<C> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      data: crate::KeyBufGuard::new(),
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
    let data = self.data.as_slice();
    self.ranges.iter().map(move |&(s, e)| &data[s..e])
  }

  fn sort_and_dedup(&mut self)
  where
    C: Ord,
  {
    let data = self.data.as_slice();
    self
      .ranges
      .sort_unstable_by(|&(a0, a1), &(b0, b1)| data[a0..a1].cmp(&data[b0..b1]));
    self
      .ranges
      .dedup_by(|&mut (a0, a1), &mut (b0, b1)| data[a0..a1] == data[b0..b1]);
  }

  /// Deduplicates extracted keys, using a bounded linear scan up to
  /// [`MULTI_DIFF_LINEAR_THRESHOLD`] and sort-and-deduplicate above it.
  pub(crate) fn dedup(&mut self)
  where
    C: Ord,
  {
    let len = self.ranges.len();
    if len <= 1 {
      return;
    }
    if len > MULTI_DIFF_LINEAR_THRESHOLD {
      self.sort_and_dedup();
      return;
    }
    let data = self.data.as_slice();
    let mut write = 1;
    for read in 1..len {
      let range = self.ranges[read];
      let slice = &data[range.0..range.1];
      let duplicate = self.ranges[..write]
        .iter()
        .any(|&(s, e)| &data[s..e] == slice);
      if !duplicate {
        self.ranges[write] = range;
        write += 1;
      }
    }
    self.ranges.truncate(write);
  }

  #[inline]
  pub(crate) fn drop_now(self) {
    self.data.drop_now();
  }
}

/// Flat owned key batch used by [`SecondaryIndex`] and [`MultiIndex`] during bulk removal so
/// wholly-selected buckets are unlinked without intermediate singleton demotion.
pub(crate) struct OwnedKeyBatch<C> {
  data: crate::KeyBufGuard<C>,
  entries: Vec<(usize, usize, usize)>,
}

impl<C> OwnedKeyBatch<C> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      data: crate::KeyBufGuard::new(),
      entries: Vec::new(),
    }
  }

  #[inline]
  pub(crate) fn push<K: RadixKey<Owned = C> + ?Sized>(&mut self, key: &K, row_idx: usize) {
    let start = self.data.len();
    self.data.extend(key.components().map(K::to_owned));
    let end = self.data.len();
    self.entries.push((start, end, row_idx));
  }

  pub(crate) fn sort_and_dedup(&mut self)
  where
    C: Ord,
  {
    let data = self.data.as_slice();
    self
      .entries
      .sort_unstable_by(|&(a0, a1, ai), &(b0, b1, bi)| {
        data[a0..a1].cmp(&data[b0..b1]).then_with(|| ai.cmp(&bi))
      });
    self
      .entries
      .dedup_by(|&mut (a0, a1, ai), &mut (b0, b1, bi)| ai == bi && data[a0..a1] == data[b0..b1]);
  }

  pub(crate) fn for_each_key_group(&self, mut on_group: impl FnMut(&[C], &[usize]))
  where
    C: Eq,
  {
    let data = self.data.as_slice();
    let mut row_indices = Vec::new();
    let mut i = 0;
    while i < self.entries.len() {
      let (s0, e0, r0) = self.entries[i];
      let key = &data[s0..e0];
      row_indices.clear();
      row_indices.push(r0);
      i += 1;
      while i < self.entries.len() {
        let (s, e, r) = self.entries[i];
        if &data[s..e] == key {
          row_indices.push(r);
          i += 1;
        } else {
          break;
        }
      }
      on_group(key, &row_indices);
    }
  }

  #[inline]
  pub(crate) fn drop_now(self) {
    self.data.drop_now();
  }
}

/// Materializes an optional single extracted key into its owned radix component path and drops the
/// extractor guard immediately.
#[inline]
pub(crate) fn extract_owned_key<Row, E: KeyExtractor<Row>>(
  row: &Row,
) -> Option<crate::KeyBufGuard<<E::Key as RadixKey>::Owned>> {
  E::extract(row).map(|k| {
    let mut buf = crate::KeyBufGuard::new();
    buf.extend(k.components().map(E::Key::to_owned));
    buf
  })
}

/// Collects and deduplicates all extracted multi-index keys into a flat owned component buffer,
/// dropping each `E::Ref<'_>` before advancing and dropping the extractor iterator before
/// returning.
pub(crate) fn collect_multi_keys<Row, E: MultiKeyExtractor<Row>>(
  row: &Row,
) -> OwnedKeySet<<E::Key as RadixKey>::Owned> {
  let mut set = OwnedKeySet::new();
  for k in E::extract(row) {
    set.push(&*k);
  }
  set.dedup();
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
  // `collect_multi_keys` already deduplicates `new_set` and sorts it whenever its unique count
  // exceeds `MULTI_DIFF_LINEAR_THRESHOLD`.
  let new_set = collect_multi_keys::<Row, E>(new);
  let use_binary_search = new_set.ranges.len() > MULTI_DIFF_LINEAR_THRESHOLD;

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

  removed_set.dedup();

  for ok in removed_set.iter() {
    on_op(MultiKeyOp::Remove(ok));
  }
  for nk in new_set.iter() {
    on_op(MultiKeyOp::Insert(nk));
  }
  removed_set.drop_now();
  new_set.drop_now();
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

  /// Hidden bulk-clear capability flag for built-in index implementations.
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = false;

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

  #[doc(hidden)]
  #[inline]
  fn __clear(_txn: &mut Self::Txn) {}

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    let mut pk_buf = crate::KeyBufGuard::new();
    for old in rows {
      pk_buf.clear();
      {
        let extracted = Pk::extract(old);
        pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      Self::remove(txn, &pk_buf, old);
    }
    pk_buf.drop_now();
  }

  #[doc(hidden)]
  #[inline]
  fn __drop_txn_isolated(txn: Self::Txn) {
    drop(txn);
  }
}

impl<Row, Pk: PrimaryKey<Row>> TableIndex<Row, Pk> for () {
  type Txn = ();
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const NEEDS_PER_ROW_REMOVE: bool = false;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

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

  #[doc(hidden)]
  #[inline]
  fn __clear(_txn: &mut Self::Txn) {}

  #[doc(hidden)]
  #[inline]
  fn __remove_batch(_txn: &mut Self::Txn, _rows: &[&Row])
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
  ($(($idx:tt, $v:ident, $T:ident)),+ $(,)?) => {
    impl<Row, Pk: PrimaryKey<Row>, $($T: TableIndex<Row, Pk>),+> TableIndex<Row, Pk> for ($($T,)+) {
      type Txn = ($($T::Txn,)+);
      const SUPPORTS_CLEAN_VALIDATION: bool = true $(&& $T::SUPPORTS_CLEAN_VALIDATION)+;
      const NEEDS_PER_ROW_REMOVE: bool = false $(|| $T::NEEDS_PER_ROW_REMOVE)+;
      #[doc(hidden)]
      const __SUPPORTS_BULK_CLEAR: bool = true $(&& $T::__SUPPORTS_BULK_CLEAR)+;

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

      #[doc(hidden)]
      #[inline]
      fn __clear(txn: &mut Self::Txn) {
        $($T::__clear(&mut txn.$idx);)+
      }

      #[doc(hidden)]
      #[inline]
      fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
      where
        Row: CheapClone,
      {
        $($T::__remove_batch(&mut txn.$idx, rows);)+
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

      #[doc(hidden)]
      #[inline]
      fn __drop_txn_isolated(txn: Self::Txn) {
        let ($($v,)+) = txn;
        let mut isolator = crate::__private::DropIsolator::new();
        $(isolator.drop_val_with($v, $T::__drop_txn_isolated);)+
        isolator.finish();
      }
    }
  };
}

impl_table_index_tuple!((0, i0, I0));
impl_table_index_tuple!((0, i0, I0), (1, i1, I1));
impl_table_index_tuple!((0, i0, I0), (1, i1, I1), (2, i2, I2));
impl_table_index_tuple!((0, i0, I0), (1, i1, I1), (2, i2, I2), (3, i3, I3));
impl_table_index_tuple!(
  (0, i0, I0),
  (1, i1, I1),
  (2, i2, I2),
  (3, i3, I3),
  (4, i4, I4)
);
impl_table_index_tuple!(
  (0, i0, I0),
  (1, i1, I1),
  (2, i2, I2),
  (3, i3, I3),
  (4, i4, I4),
  (5, i5, I5)
);
impl_table_index_tuple!(
  (0, i0, I0),
  (1, i1, I1),
  (2, i2, I2),
  (3, i3, I3),
  (4, i4, I4),
  (5, i5, I5),
  (6, i6, I6)
);
impl_table_index_tuple!(
  (0, i0, I0),
  (1, i1, I1),
  (2, i2, I2),
  (3, i3, I3),
  (4, i4, I4),
  (5, i5, I5),
  (6, i6, I6),
  (7, i7, I7)
);

/// A unique secondary index mapping `E::Key -> Row` directly over `iradix::sync::Radix`
/// with zero key encoding.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for UniqueIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E> {
  /// Creates an empty unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    self.trie.as_ref().expect("active unique index trie")
  }

  /// Returns the number of indexed rows.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no rows are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    self.trie_ref()
  }

  /// Looks up a row by exact unique key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the row with the smallest indexed key, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest indexed key, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().map(|(_, row)| row)
  }

  /// Iterates over every indexed row in ascending key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    RowIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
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
    RowIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Returns the row whose indexed key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get_ancestor(key.as_query_key())
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().watch(key.as_query_key())
  }

  /// Looks up `key` and arms a [`Watch`] against the same immutable snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_watch<Q>(&self, key: &Q) -> Watched<Option<&Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let (value, watch) = self.trie_ref().get_watch(key.as_query_key());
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
    self.trie_ref().watch_prefix(prefix.as_query_key())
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
    let trie = self.trie_ref();
    let watch = trie.watch_prefix(q);
    Watched::new(RowIter::descendants(trie.descendants_inclusive(q)), watch)
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie_ref().watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for UniqueIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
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
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Row>>,
  deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for UniqueIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some() || !self.roots.is_empty() || !self.deferred_rows.is_empty() {
      drop_index_txn_parts(
        self.state.take(),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> SyncUniqueIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (trie, &mut self.roots, &mut self.deferred_rows),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots = if cfg!(feature = "watch")
      || core::mem::needs_drop::<Row>()
      || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>()
    {
      RetainedIndexRoots::with_base(self.trie_ref().clone())
    } else {
      RetainedIndexRoots::empty()
    };
    UniqueIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().txn())),
      roots,
      deferred_rows: DeferredRows::new(),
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
        if self.trie_ref().get(&*key).is_some() {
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
    let res = match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || self.trie_ref().get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    };
    if let Some(old_key) = old_key {
      old_key.drop_now();
    }
    res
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
    let res = match E::extract(new) {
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
    };
    if let Some(old_key) = old_key {
      old_key.drop_now();
    }
    res
  }

  #[inline]
  fn apply_insert(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, _roots, deferred_rows) = txn.begin_mutation_mut();
      if let Some(key) = extract_owned_key::<Row, E>(row) {
        if let Some(replaced) = trie.insert(key.as_slice(), row.cheap_clone()) {
          deferred_rows.push(replaced);
        }
        key.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn apply_update(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      let old_key = extract_owned_key::<Row, E>(old);
      let new_key = extract_owned_key::<Row, E>(new);
      if let Some(ok) = old_key.as_deref() {
        let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
        if !unchanged {
          unique_txn_remove(trie, roots, deferred_rows, ok);
        }
      }
      if let Some(nk) = new_key.as_deref()
        && let Some(replaced) = trie.insert(nk, new.cheap_clone())
      {
        deferred_rows.push(replaced);
      }
      if let Some(nk) = new_key {
        nk.drop_now();
      }
      if let Some(ok) = old_key {
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn remove(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      if let Some(ok) = extract_owned_key::<Row, E>(old) {
        unique_txn_remove(trie, roots, deferred_rows, ok.as_slice());
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows) = txn.begin_mutation_mut();
      clear_sync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      for old in rows {
        if let Some(ok) = extract_owned_key::<Row, E>(old) {
          unique_txn_remove(trie, roots, deferred_rows, ok.as_slice());
          ok.drop_now();
        }
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    let trie = commit_sync_index_trie(&mut txn.state, &txn.roots);
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie_ref().notify_changes_since(old.trie_ref());
  }
}

#[inline]
fn clear_sync_index_trie<C, V>(
  trie: &mut RadixTxn<C, V>,
  roots: &mut RetainedIndexRoots<Radix<C, V>>,
) {
  if trie.is_empty() {
    return;
  }
  #[cfg(feature = "watch")]
  let fresh = roots.base().expect("base index snapshot present").txn();
  #[cfg(not(feature = "watch"))]
  let fresh = Radix::new().txn();
  let old_snap = core::mem::replace(trie, fresh).commit();
  trie.clear();
  roots.push_deferred(old_snap);
}

/// Removes `key` from a staged unique radix transaction, using `delete_prefix` backed by retained
/// pre-delete snapshots for shared terminal entries (and private terminal entries whose key
/// components require destruction) so pinned `iradix 0.3` cannot drop a cloned leaf on unwind,
/// while moving private terminal entries with drop-free keys directly into `deferred_rows`.
#[inline]
fn unique_txn_remove<K, Row>(
  trie: &mut RadixTxn<K::Owned, Row>,
  roots: &mut RetainedIndexRoots<Radix<K::Owned, Row>>,
  deferred_rows: &mut DeferredRows<Row>,
  key: &K,
) where
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  if core::mem::needs_drop::<Row>() || core::mem::needs_drop::<K::Owned>() {
    let Some(cur) = trie.get(key) else {
      return;
    };
    if trie.descendants_inclusive(key).nth(1).is_none() {
      let retained = roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        #[cfg(feature = "watch")]
        let placeholder = roots.base().expect("base index snapshot present").txn();
        #[cfg(not(feature = "watch"))]
        let placeholder = Radix::new().txn();
        let snap = core::mem::replace(trie, placeholder).commit();
        *trie = snap.txn();
        roots.push_deferred(snap);
        let _ = trie.delete_prefix(key);
        return;
      }
    }
  }
  if let Some(removed) = trie.remove(key) {
    deferred_rows.push(removed);
  }
}

/// Inserts or replaces `row` inside the bucket at `key` in a staged bucket radix transaction,
/// keeping detached buckets and partial COW clones in `scratch` and deferring any displaced row
/// clone into `deferred_rows`.
#[inline]
fn bucket_txn_insert<Row, Pk, K>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row>>,
  roots: &RetainedIndexRoots<Radix<K::Owned, Bucket<Row>>>,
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
  let next = if let Some(cur) = trie.get(key) {
    let clone_without_remove = cur.len() == 1
      || core::mem::needs_drop::<K::Owned>()
      || roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
    if clone_without_remove {
      let cloned = cur.clone();
      scratch.set_bucket(cloned);
      if let Some(old) = scratch.insert_in_place::<Pk>(pk, row) {
        deferred_rows.push(old);
      }
      scratch
        .take_bucket()
        .expect("insert_in_place leaves bucket staged")
    } else {
      let bucket = trie.remove(key).expect("existing bucket present");
      scratch.set_bucket(bucket);
      if let Some(old) = scratch.insert_in_place::<Pk>(pk, row) {
        deferred_rows.push(old);
      }
      scratch
        .take_bucket()
        .expect("insert_in_place leaves bucket staged")
    }
  } else {
    Bucket::single(row.cheap_clone())
  };
  if let Some(replaced) = trie.insert(key, next) {
    scratch.push_deferred_bucket(replaced);
  }
}

/// Removes `pk` from the bucket at `key` in a staged bucket radix transaction, keeping detached
/// buckets and partial COW clones in `scratch`, pruning empty buckets, and deferring any removed
/// row clone into `deferred_rows`.
#[inline]
fn bucket_txn_remove<Row, Pk, K>(
  trie: &mut RadixTxn<K::Owned, Bucket<Row>>,
  roots: &mut RetainedIndexRoots<Radix<K::Owned, Bucket<Row>>>,
  deferred_rows: &mut DeferredRows<Row>,
  scratch: &mut BucketScratch<Row>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let Some(cur) = trie.get(key) else {
    return;
  };
  let is_singleton = cur.len() == 1;
  if is_singleton && !cur.contains_pk::<Pk>(pk) {
    return;
  }
  let retained = roots
    .latest_snapshot()
    .and_then(|snap| snap.get(key))
    .is_some_and(|orig| core::ptr::eq(orig, cur));
  if is_singleton {
    if trie.descendants_inclusive(key).nth(1).is_none() {
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        #[cfg(feature = "watch")]
        let placeholder = roots.base().expect("base index snapshot present").txn();
        #[cfg(not(feature = "watch"))]
        let placeholder = Radix::new().txn();
        let snap = core::mem::replace(trie, placeholder).commit();
        *trie = snap.txn();
        roots.push_deferred(snap);
        let _ = trie.delete_prefix(key);
        return;
      }
    }
    if let Some(bucket) = trie.remove(key) {
      scratch.push_deferred_bucket(bucket);
    }
    return;
  } else if retained || core::mem::needs_drop::<K::Owned>() {
    let cloned = cur.clone();
    scratch.set_bucket(cloned);
    if let Some(old) = scratch.remove_in_place::<Pk>(pk) {
      deferred_rows.push(old);
    }
    if let Some(remaining) = scratch.take_bucket()
      && let Some(replaced) = trie.insert(key, remaining)
    {
      scratch.push_deferred_bucket(replaced);
    }
    return;
  }
  if let Some(bucket) = trie.remove(key) {
    scratch.set_bucket(bucket);
    if let Some(old) = scratch.remove_in_place::<Pk>(pk) {
      deferred_rows.push(old);
    }
    if let Some(remaining) = scratch.take_bucket()
      && let Some(replaced) = trie.insert(key, remaining)
    {
      scratch.push_deferred_bucket(replaced);
    }
  }
}

/// Removes all rows in `row_indices` sharing `key`, unlinking wholly-selected buckets directly
/// without intermediate singleton demotion.
///
/// Precondition: `rows` carry distinct primary keys from a single primary snapshot.
fn bucket_txn_remove_group<Row, Pk, K>(
  parts: &mut SyncBucketIndexParts<'_, K::Owned, Row>,
  key: &K,
  rows: &[&Row],
  row_indices: &[usize],
  pk_buf: &mut crate::KeyBufGuard<<Pk::Key as RadixKey>::Owned>,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let (trie, roots, deferred_rows, scratch) =
    (&mut *parts.0, &mut *parts.1, &mut *parts.2, &mut *parts.3);
  let Some(cur) = trie.get(key) else {
    return;
  };
  let whole_bucket = cur.len() == row_indices.len() && {
    let mut all_present = true;
    for &idx in row_indices {
      pk_buf.clear();
      {
        let extracted = Pk::extract(rows[idx]);
        pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      if !cur.contains_pk::<Pk>(pk_buf.as_slice()) {
        all_present = false;
        break;
      }
    }
    all_present
  };
  if whole_bucket {
    if trie.descendants_inclusive(key).nth(1).is_none() {
      let retained = roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        #[cfg(feature = "watch")]
        let placeholder = roots.base().expect("base index snapshot present").txn();
        #[cfg(not(feature = "watch"))]
        let placeholder = Radix::new().txn();
        let snap = core::mem::replace(trie, placeholder).commit();
        *trie = snap.txn();
        roots.push_deferred(snap);
        let _ = trie.delete_prefix(key);
        return;
      }
    }
    if let Some(bucket) = trie.remove(key) {
      scratch.push_deferred_bucket(bucket);
    }
    return;
  }
  for &idx in row_indices {
    pk_buf.clear();
    {
      let extracted = Pk::extract(rows[idx]);
      pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
    }
    bucket_txn_remove::<Row, Pk, K>(trie, roots, deferred_rows, scratch, key, pk_buf.as_slice());
  }
}

/// A non-unique secondary index mapping `E::Key -> Bucket<Row>` with zero key encoding.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for SecondaryIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E> {
  /// Creates an empty non-unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie.as_ref().expect("active secondary index trie")
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie_ref()
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the number of rows matching `key` exactly in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) matching exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) matching exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::last)
  }

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), false)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), true)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    BucketedIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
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
    BucketedIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().watch(key.as_query_key())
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
    let (bucket, watch) = self.trie_ref().get_watch(key.as_query_key());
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
    let (bucket, watch) = self.trie_ref().get_watch(key.as_query_key());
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
    self.trie_ref().watch_prefix(prefix.as_query_key())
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
    let trie = self.trie_ref();
    let watch = trie.watch_prefix(q);
    Watched::new(
      BucketedIter::descendants(trie.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie_ref().watch_prefix(empty)
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for SecondaryIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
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
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for SecondaryIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some()
      || !self.scratch.is_empty()
      || !self.roots.is_empty()
      || !self.deferred_rows.is_empty()
    {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> SyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (
        trie,
        &mut self.roots,
        &mut self.deferred_rows,
        &mut self.scratch,
      ),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E>
{
  type Txn = SecondaryIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots = if cfg!(feature = "watch")
      || core::mem::needs_drop::<Row>()
      || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>()
    {
      RetainedIndexRoots::with_base(self.trie_ref().clone())
    } else {
      RetainedIndexRoots::empty()
    };
    SecondaryIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().txn())),
      scratch: BucketScratch::new(),
      roots,
      deferred_rows: DeferredRows::new(),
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
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      if let Some(key) = extract_owned_key::<Row, E>(row) {
        bucket_txn_insert::<Row, Pk, _>(
          trie,
          roots,
          deferred_rows,
          scratch,
          key.as_slice(),
          pk,
          row,
        );
        key.drop_now();
      }
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let old_key = extract_owned_key::<Row, E>(old);
      let new_key = extract_owned_key::<Row, E>(new);
      if let Some(ok) = old_key.as_deref() {
        let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
        if unchanged {
          bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk, new);
        } else {
          bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk);
          if let Some(nk) = new_key.as_deref() {
            bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new);
          }
        }
      } else if let Some(nk) = new_key.as_deref() {
        bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new);
      }
      if let Some(nk) = new_key {
        nk.drop_now();
      }
      if let Some(ok) = old_key {
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      if let Some(ok) = extract_owned_key::<Row, E>(old) {
        bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok.as_slice(), pk);
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows, _scratch) = txn.begin_mutation_mut();
      clear_sync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let mut parts = txn.begin_mutation_mut();
      if rows.len() <= 1 {
        let mut pk_buf = crate::KeyBufGuard::new();
        for old in rows {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          if let Some(ok) = extract_owned_key::<Row, E>(old) {
            bucket_txn_remove::<Row, Pk, _>(
              parts.0,
              parts.1,
              parts.2,
              parts.3,
              ok.as_slice(),
              &pk_buf,
            );
            ok.drop_now();
          }
        }
        pk_buf.drop_now();
      } else {
        let mut batch = OwnedKeyBatch::new();
        for (row_idx, old) in rows.iter().enumerate() {
          if let Some(k) = E::extract(old) {
            batch.push(&*k, row_idx);
          }
        }
        batch.sort_and_dedup();
        let mut pk_buf = crate::KeyBufGuard::new();
        batch.for_each_key_group(|key, row_indices| {
          bucket_txn_remove_group::<Row, Pk, _>(&mut parts, key, rows, row_indices, &mut pk_buf);
        });
        pk_buf.drop_now();
        batch.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    let trie = commit_sync_index_trie(&mut txn.state, &txn.roots);
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie_ref().notify_changes_since(old.trie_ref());
  }
}

/// A one-to-many secondary index mapping each extracted `E::Key -> Bucket<Row>` with zero key
/// encoding.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: MultiKeyExtractor<Row>> Drop for MultiIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E> {
  /// Creates an empty multi-value secondary index.
  pub fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie.as_ref().expect("active multi index trie")
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie_ref()
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the number of rows indexed under exact `key` in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) indexed under exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) indexed under exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::last)
  }

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), false)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), true)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    BucketedIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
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
    BucketedIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Arms a [`Watch`] on exact `key` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, key: &Q) -> Watch
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().watch(key.as_query_key())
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
    let (bucket, watch) = self.trie_ref().get_watch(key.as_query_key());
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
    let (bucket, watch) = self.trie_ref().get_watch(key.as_query_key());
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
    self.trie_ref().watch_prefix(prefix.as_query_key())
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
    let trie = self.trie_ref();
    let watch = trie.watch_prefix(q);
    Watched::new(
      BucketedIter::descendants(trie.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any entry in this index changes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<E::Key as RadixKey>::Owned] = &[];
    self.trie_ref().watch_prefix(empty)
  }
}

impl<Row, E: MultiKeyExtractor<Row>> Clone for MultiIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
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
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: MultiKeyExtractor<Row>> Drop for MultiIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some()
      || !self.scratch.is_empty()
      || !self.roots.is_empty()
      || !self.deferred_rows.is_empty()
    {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> SyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (
        trie,
        &mut self.roots,
        &mut self.deferred_rows,
        &mut self.scratch,
      ),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>> TableIndex<Row, Pk>
  for MultiIndex<Row, E>
{
  type Txn = MultiIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots = if cfg!(feature = "watch")
      || core::mem::needs_drop::<Row>()
      || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>()
    {
      RetainedIndexRoots::with_base(self.trie_ref().clone())
    } else {
      RetainedIndexRoots::empty()
    };
    MultiIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().txn())),
      scratch: BucketScratch::new(),
      roots,
      deferred_rows: DeferredRows::new(),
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
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let keys = collect_multi_keys::<Row, E>(row);
      for key in keys.iter() {
        bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, key, pk, row);
      }
      keys.drop_now();
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      diff_multi_keys::<Row, E>(old, new, |op| match op {
        MultiKeyOp::Remove(ok) => {
          bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk)
        }
        MultiKeyOp::Insert(nk) => {
          bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new)
        }
      });
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let keys = collect_multi_keys::<Row, E>(old);
      for ok in keys.iter() {
        bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk);
      }
      keys.drop_now();
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows, _scratch) = txn.begin_mutation_mut();
      clear_sync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let mut parts = txn.begin_mutation_mut();
      if rows.len() <= 1 {
        let mut pk_buf = crate::KeyBufGuard::new();
        for old in rows {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          let keys = collect_multi_keys::<Row, E>(old);
          for ok in keys.iter() {
            bucket_txn_remove::<Row, Pk, _>(parts.0, parts.1, parts.2, parts.3, ok, &pk_buf);
          }
          keys.drop_now();
        }
        pk_buf.drop_now();
      } else {
        let mut batch = OwnedKeyBatch::new();
        for (row_idx, old) in rows.iter().enumerate() {
          for k in E::extract(old) {
            batch.push(&*k, row_idx);
          }
        }
        batch.sort_and_dedup();
        let mut pk_buf = crate::KeyBufGuard::new();
        batch.for_each_key_group(|key, row_indices| {
          bucket_txn_remove_group::<Row, Pk, _>(&mut parts, key, rows, row_indices, &mut pk_buf);
        });
        pk_buf.drop_now();
        batch.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    let trie = commit_sync_index_trie(&mut txn.state, &txn.roots);
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie_ref().notify_changes_since(old.trie_ref());
  }
}

#[cfg(test)]
mod deferred_rows_tests {
  use std::{format, string::String, sync::Arc, vec, vec::Vec};

  use cheap_clone::CheapClone;

  use super::{
    DeferredRows, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, SecondaryIndex,
    TableIndex, UniqueIndex,
  };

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

  #[test]
  fn multi_index_deduplicates_duplicate_keys_without_retaining_copies() {
    #[derive(Clone)]
    struct DupRow {
      id: u64,
      tags: Vec<String>,
    }
    impl CheapClone for DupRow {}

    struct DupPk;
    impl PrimaryKey<DupRow> for DupPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &DupRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct DupTags;
    impl MultiKeyExtractor<DupRow> for DupTags {
      const NAME: &'static str = "dup.tags";
      type Key = str;
      type Ref<'a> = &'a str;
      type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&String) -> &str>;
      fn extract(row: &DupRow) -> Self::Iter<'_> {
        row.tags.iter().map(String::as_str)
      }
    }

    // Both small (<= 16) and large (> 16) duplicate key lists must insert once and retain zero
    // displaced copies in `deferred_rows`.
    for dup_count in [5usize, 32usize] {
      let idx = MultiIndex::<DupRow, DupTags>::new();
      let mut txn = <MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::begin(&idx);
      let row = DupRow {
        id: 1,
        tags: vec![String::from("same"); dup_count],
      };
      let pk = 1u64.to_be_bytes();
      <MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::apply_insert(&mut txn, &pk, &row);
      assert_eq!(txn.deferred_rows._rows.len(), 0);
      let committed = <MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::commit(&mut txn);
      assert_eq!(committed.len(), 1);
      assert_eq!(committed.count_exact("same"), 1);

      // Same invariant for unsync::MultiIndex.
      let uidx = crate::unsync::MultiIndex::<DupRow, DupTags>::new();
      let mut utxn =
        <crate::unsync::MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::begin(&uidx);
      <crate::unsync::MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::apply_insert(
        &mut utxn, &pk, &row,
      );
      assert_eq!(utxn.deferred_rows._rows.len(), 0);
      let ucommitted =
        <crate::unsync::MultiIndex<DupRow, DupTags> as TableIndex<DupRow, DupPk>>::commit(
          &mut utxn,
        );
      assert_eq!(ucommitted.len(), 1);
      assert_eq!(ucommitted.count_exact("same"), 1);
    }
  }

  #[test]
  fn repeated_intra_txn_terminal_removals_reuse_latest_deferred_snapshot() {
    #[cfg(miri)]
    const COUNT: u32 = 32;
    #[cfg(not(miri))]
    const COUNT: u32 = 256;

    struct MultiU32Row {
      id: u64,
      keys: Vec<[u32; 1]>,
      prefixed: Vec<String>,
    }

    struct MultiU32Pk;
    impl PrimaryKey<Arc<MultiU32Row>> for MultiU32Pk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &Arc<MultiU32Row>) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct U32Keys;
    impl MultiKeyExtractor<Arc<MultiU32Row>> for U32Keys {
      const NAME: &'static str = "multi.u32";
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      type Iter<'a> =
        core::iter::Map<core::slice::Iter<'a, [u32; 1]>, fn(&'a [u32; 1]) -> &'a [u32]>;
      fn extract(row: &Arc<MultiU32Row>) -> Self::Iter<'_> {
        row
          .keys
          .iter()
          .map((|k: &[u32; 1]| k.as_slice()) as fn(&[u32; 1]) -> &[u32])
      }
    }

    struct PrefixedKeys;
    impl MultiKeyExtractor<Arc<MultiU32Row>> for PrefixedKeys {
      const NAME: &'static str = "multi.prefixed";
      type Key = str;
      type Ref<'a> = &'a str;
      type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
      fn extract(row: &Arc<MultiU32Row>) -> Self::Iter<'_> {
        row
          .prefixed
          .iter()
          .map(String::as_str as fn(&String) -> &str)
      }
    }

    let row = Arc::new(MultiU32Row {
      id: 1,
      keys: (0..COUNT).map(|k| [k]).collect(),
      prefixed: (0..COUNT).map(|k| format!("p/{k:04}")).collect(),
    });
    let pk = 1u64.to_be_bytes();

    // Sync & unsync MultiIndex with single-component `[u32]` keys.
    {
      let idx = MultiIndex::<Arc<MultiU32Row>, U32Keys>::new();
      let mut txn = <MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<Arc<MultiU32Row>, MultiU32Pk>>::apply_insert(
        &mut txn, &pk, &row,
      );
      <MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<Arc<MultiU32Row>, MultiU32Pk>>::remove(
        &mut txn, &pk, &row,
      );
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }
    {
      let idx = crate::unsync::MultiIndex::<Arc<MultiU32Row>, U32Keys>::new();
      let mut txn = <crate::unsync::MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::apply_insert(&mut txn, &pk, &row);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, U32Keys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::remove(&mut txn, &pk, &row);
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }

    // Sync & unsync MultiIndex with prefix-sharing `str` keys exercising path compression.
    {
      let idx = MultiIndex::<Arc<MultiU32Row>, PrefixedKeys>::new();
      let mut txn = <MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::apply_insert(&mut txn, &pk, &row);
      <MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::remove(&mut txn, &pk, &row);
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }
    {
      let idx = crate::unsync::MultiIndex::<Arc<MultiU32Row>, PrefixedKeys>::new();
      let mut txn = <crate::unsync::MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::apply_insert(&mut txn, &pk, &row);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, PrefixedKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::remove(&mut txn, &pk, &row);
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }

    // Destructible key components (`[String]`) preserve protected `delete_prefix` while still
    // reusing a single pre-delete snapshot across all consecutive terminal removals.
    struct StringSliceKeys;
    impl MultiKeyExtractor<Arc<MultiU32Row>> for StringSliceKeys {
      const NAME: &'static str = "multi.str_slice";
      type Key = [String];
      type Ref<'a> = &'a [String];
      type Iter<'a> =
        core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a [String]>;
      fn extract(row: &Arc<MultiU32Row>) -> Self::Iter<'_> {
        row
          .prefixed
          .iter()
          .map(core::slice::from_ref as fn(&String) -> &[String])
      }
    }
    {
      let idx = MultiIndex::<Arc<MultiU32Row>, StringSliceKeys>::new();
      let mut txn = <MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::apply_insert(&mut txn, &pk, &row);
      <MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::remove(&mut txn, &pk, &row);
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 1);
    }
    {
      let idx = crate::unsync::MultiIndex::<Arc<MultiU32Row>, StringSliceKeys>::new();
      let mut txn = <crate::unsync::MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::begin(&idx);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::apply_insert(&mut txn, &pk, &row);
      <crate::unsync::MultiIndex<Arc<MultiU32Row>, StringSliceKeys> as TableIndex<
        Arc<MultiU32Row>,
        MultiU32Pk,
      >>::remove(&mut txn, &pk, &row);
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 1);
    }

    // Sync & unsync UniqueIndex with repeated intra-txn terminal removals.
    struct UniqueRowPk;
    impl PrimaryKey<Arc<u32>> for UniqueRowPk {
      type Key = u32;
      type Ref<'a> = &'a u32;
      fn extract(row: &Arc<u32>) -> Self::Ref<'_> {
        row
      }
    }

    struct UniqueRowKey;
    impl KeyExtractor<Arc<u32>> for UniqueRowKey {
      const NAME: &'static str = "unique.u32";
      type Key = u32;
      type Ref<'a> = &'a u32;
      fn extract(row: &Arc<u32>) -> Option<Self::Ref<'_>> {
        Some(row)
      }
    }

    let rows: Vec<Arc<u32>> = (0..COUNT).map(Arc::new).collect();
    {
      let idx = UniqueIndex::<Arc<u32>, UniqueRowKey>::new();
      let mut txn =
        <UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<Arc<u32>, UniqueRowPk>>::begin(&idx);
      for r in &rows {
        let rpk = r.to_be_bytes();
        <UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<Arc<u32>, UniqueRowPk>>::apply_insert(
          &mut txn, &rpk, r,
        );
      }
      for r in &rows {
        let rpk = r.to_be_bytes();
        <UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<Arc<u32>, UniqueRowPk>>::remove(
          &mut txn, &rpk, r,
        );
      }
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }
    {
      let idx = crate::unsync::UniqueIndex::<Arc<u32>, UniqueRowKey>::new();
      let mut txn = <crate::unsync::UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<
        Arc<u32>,
        UniqueRowPk,
      >>::begin(&idx);
      for r in &rows {
        let rpk = r.to_be_bytes();
        <crate::unsync::UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<
          Arc<u32>,
          UniqueRowPk,
        >>::apply_insert(&mut txn, &rpk, r);
      }
      for r in &rows {
        let rpk = r.to_be_bytes();
        <crate::unsync::UniqueIndex<Arc<u32>, UniqueRowKey> as TableIndex<
          Arc<u32>,
          UniqueRowPk,
        >>::remove(&mut txn, &rpk, r);
      }
      assert!(txn.trie().is_empty());
      assert_eq!(txn.roots.deferred_len(), 0);
    }
  }

  #[test]
  fn child_first_terminal_deletions_keep_retained_roots_bounded() {
    #[cfg(miri)]
    const PAIRS: u32 = 16;
    #[cfg(not(miri))]
    const PAIRS: u32 = 128;

    struct PairRow {
      id: u64,
      key: Vec<u32>,
    }

    struct PairPk;
    impl PrimaryKey<Arc<PairRow>> for PairPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &Arc<PairRow>) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct PairKey;
    impl KeyExtractor<Arc<PairRow>> for PairKey {
      const NAME: &'static str = "pair.key";
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      fn extract(row: &Arc<PairRow>) -> Option<Self::Ref<'_>> {
        Some(row.key.as_slice())
      }
    }

    struct PairMultiKey;
    impl MultiKeyExtractor<Arc<PairRow>> for PairMultiKey {
      const NAME: &'static str = "pair.multi";
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      type Iter<'a> = core::iter::Once<&'a [u32]>;
      fn extract(row: &Arc<PairRow>) -> Self::Iter<'_> {
        core::iter::once(row.key.as_slice())
      }
    }

    let pairs: Vec<(Arc<PairRow>, Arc<PairRow>)> = (0..PAIRS)
      .map(|i| {
        let parent = Arc::new(PairRow {
          id: (i as u64) * 2,
          key: vec![i],
        });
        let child = Arc::new(PairRow {
          id: (i as u64) * 2 + 1,
          key: vec![i, 0],
        });
        (parent, child)
      })
      .collect();

    macro_rules! verify_child_first {
      ($idx_ty:ty) => {{
        let idx = <$idx_ty>::new();
        let mut init = <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::begin(&idx);
        for (parent, child) in &pairs {
          let ppk = parent.id.to_be_bytes();
          let cpk = child.id.to_be_bytes();
          <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::apply_insert(&mut init, &ppk, parent);
          <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::apply_insert(&mut init, &cpk, child);
        }
        let committed = <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::commit(&mut init);
        let mut txn = <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::begin(&committed);
        for (parent, child) in &pairs {
          let ppk = parent.id.to_be_bytes();
          let cpk = child.id.to_be_bytes();
          <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::remove(&mut txn, &cpk, child);
          <$idx_ty as TableIndex<Arc<PairRow>, PairPk>>::remove(&mut txn, &ppk, parent);
        }
        assert!(txn.trie().is_empty());
        assert_eq!(txn.roots.deferred_len(), 0);
      }};
    }

    verify_child_first!(UniqueIndex<Arc<PairRow>, PairKey>);
    verify_child_first!(SecondaryIndex<Arc<PairRow>, PairKey>);
    verify_child_first!(MultiIndex<Arc<PairRow>, PairMultiKey>);
    verify_child_first!(crate::unsync::UniqueIndex<Arc<PairRow>, PairKey>);
    verify_child_first!(crate::unsync::SecondaryIndex<Arc<PairRow>, PairKey>);
    verify_child_first!(crate::unsync::MultiIndex<Arc<PairRow>, PairMultiKey>);
  }

  #[cfg(feature = "std")]
  #[test]
  fn standalone_remove_batch_stays_invalidated_on_mid_batch_or_drop_panic() {
    use core::{
      cmp::Ordering as CmpOrd,
      sync::atomic::{AtomicBool, Ordering},
    };

    struct BatchComp {
      val: u8,
      is_owned: bool,
      panic_on_drop: Arc<AtomicBool>,
    }
    impl Clone for BatchComp {
      fn clone(&self) -> Self {
        Self {
          val: self.val,
          is_owned: true,
          panic_on_drop: Arc::clone(&self.panic_on_drop),
        }
      }
    }
    impl PartialEq for BatchComp {
      fn eq(&self, other: &Self) -> bool {
        self.val == other.val
      }
    }
    impl Eq for BatchComp {}
    impl PartialOrd for BatchComp {
      fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
        Some(self.cmp(other))
      }
    }
    impl Ord for BatchComp {
      fn cmp(&self, other: &Self) -> CmpOrd {
        self.val.cmp(&other.val)
      }
    }
    impl Drop for BatchComp {
      fn drop(&mut self) {
        if self.is_owned && self.panic_on_drop.load(Ordering::SeqCst) {
          panic!("pk-buf-drop-boom");
        }
      }
    }

    struct BatchRow {
      pk: [BatchComp; 1],
      key: u64,
      panic_key_extract: Arc<AtomicBool>,
    }
    #[derive(Clone)]
    struct BatchRowHandle(Arc<BatchRow>);
    impl CheapClone for BatchRowHandle {}

    struct BatchPk;
    impl PrimaryKey<BatchRowHandle> for BatchPk {
      type Key = [BatchComp];
      type Ref<'a> = &'a [BatchComp];
      fn extract(row: &BatchRowHandle) -> Self::Ref<'_> {
        row.0.pk.as_slice()
      }
    }
    struct BatchKey;
    impl KeyExtractor<BatchRowHandle> for BatchKey {
      const NAME: &'static str = "batch.key";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &BatchRowHandle) -> Option<Self::Ref<'_>> {
        if row.0.panic_key_extract.load(Ordering::SeqCst) {
          panic!("second-row-extract-boom");
        }
        Some(&row.0.key)
      }
    }
    struct BatchMultiKey;
    impl MultiKeyExtractor<BatchRowHandle> for BatchMultiKey {
      const NAME: &'static str = "batch.multi";
      type Key = u64;
      type Ref<'a> = &'a u64;
      type Iter<'a> = core::iter::Once<&'a u64>;
      fn extract(row: &BatchRowHandle) -> Self::Iter<'_> {
        core::iter::once(&row.0.key)
      }
    }

    let mk_row = |val: u8, key: u64, drop_arm: &Arc<AtomicBool>, extract_arm: &Arc<AtomicBool>| {
      BatchRowHandle(Arc::new(BatchRow {
        pk: [BatchComp {
          val,
          is_owned: false,
          panic_on_drop: Arc::clone(drop_arm),
        }],
        key,
        panic_key_extract: Arc::clone(extract_arm),
      }))
    };

    macro_rules! verify_unique_mid_batch {
      ($uniq_ty:ty) => {{
        let drop_arm = Arc::new(AtomicBool::new(false));
        let ok_extract = Arc::new(AtomicBool::new(false));
        let boom_extract = Arc::new(AtomicBool::new(false));
        let r1 = mk_row(1, 10, &drop_arm, &ok_extract);
        let r2 = mk_row(2, 20, &drop_arm, &boom_extract);

        let idx = <$uniq_ty>::new();
        let mut init = <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::begin(&idx);
        <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::apply_insert(&mut init, &r1.0.pk, &r1);
        <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::apply_insert(&mut init, &r2.0.pk, &r2);
        let committed = <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::commit(&mut init);

        let mut txn = <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::begin(&committed);
        boom_extract.store(true, Ordering::SeqCst);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::__remove_batch(&mut txn, &[&r1, &r2]);
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("second-row-extract-boom")
        );
        let commit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$uniq_ty as TableIndex<BatchRowHandle, BatchPk>>::commit(&mut txn);
        }));
        assert_eq!(
          commit_res
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("index transaction was invalidated by a panic during a previous mutation")
        );
      }};
    }

    verify_unique_mid_batch!(UniqueIndex<BatchRowHandle, BatchKey>);
    verify_unique_mid_batch!(crate::unsync::UniqueIndex<BatchRowHandle, BatchKey>);

    macro_rules! verify_single_row_pk_drop {
      ($idx_ty:ty) => {{
        let drop_arm = Arc::new(AtomicBool::new(false));
        let extract_arm = Arc::new(AtomicBool::new(false));
        let r1 = mk_row(1, 10, &drop_arm, &extract_arm);

        let idx = <$idx_ty>::new();
        let mut init = <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::begin(&idx);
        <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::apply_insert(&mut init, &r1.0.pk, &r1);
        let committed = <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::commit(&mut init);

        let mut txn = <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::begin(&committed);
        drop_arm.store(true, Ordering::SeqCst);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::__remove_batch(&mut txn, &[&r1]);
        }));
        drop_arm.store(false, Ordering::SeqCst);
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("pk-buf-drop-boom")
        );
        let commit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<BatchRowHandle, BatchPk>>::commit(&mut txn);
        }));
        assert_eq!(
          commit_res
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("index transaction was invalidated by a panic during a previous mutation")
        );
      }};
    }

    verify_single_row_pk_drop!(SecondaryIndex<BatchRowHandle, BatchKey>);
    verify_single_row_pk_drop!(MultiIndex<BatchRowHandle, BatchMultiKey>);
    verify_single_row_pk_drop!(crate::unsync::SecondaryIndex<BatchRowHandle, BatchKey>);
    verify_single_row_pk_drop!(crate::unsync::MultiIndex<BatchRowHandle, BatchMultiKey>);
  }
}
