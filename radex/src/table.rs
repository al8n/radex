use core::marker::PhantomData;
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
  InsertError, PrimaryKey, QueryKey, RowIter, SchemaTable, TableIndex,
  key::{lcp_owned_to_key, lcp_slices},
};

#[cold]
#[inline(never)]
pub(crate) const fn txn_invalidated() -> ! {
  panic!("table transaction was invalidated by an earlier panic during mutation")
}

#[cold]
#[inline(never)]
pub(crate) const fn txn_committed() -> ! {
  panic!("table transaction has already been committed")
}

struct OpEntry {
  shared_prefix: usize,
  data_start: usize,
  len: usize,
  exact: bool,
}

/// Front-coded sequence of index-free primary-trie removal operations.
///
/// Adjacent operations share their common leading component prefix without duplicating it in
/// `data`. Each entry is either a maximal safe `delete_prefix` (`exact == false`) or an exact-key
/// removal (`exact == true`) for a selected ancestor that has surviving unselected descendants.
pub(crate) struct CompactRemovalOps<C> {
  entries: Vec<OpEntry>,
  data: crate::KeyBufGuard<C>,
}

impl<C> CompactRemovalOps<C> {
  #[inline]
  pub(crate) fn drop_now(self) {
    self.data.drop_now();
  }
}

impl<C: Clone> CompactRemovalOps<C> {
  /// Reconstructs each planned operation into a single reusable key buffer and invokes
  /// `on_op(key, exact)` in ascending key order.
  pub(crate) fn for_each_op(&self, mut on_op: impl FnMut(&[C], bool)) {
    let mut key_buf = crate::KeyBufGuard::new();
    for entry in &self.entries {
      let suffix_len = entry.len - entry.shared_prefix;
      key_buf.truncate(entry.shared_prefix);
      key_buf.extend_from_slice(&self.data[entry.data_start..entry.data_start + suffix_len]);
      on_op(key_buf.as_slice(), entry.exact);
    }
    key_buf.drop_now();
  }
}

pub(crate) enum RemovalPlan<C> {
  Empty,
  RemoveAll,
  Ops(CompactRemovalOps<C>),
}

struct RemovalPlanner<'a, Row, C> {
  entries: Vec<OpEntry>,
  data: crate::KeyBufGuard<C>,
  tip: crate::KeyBufGuard<C>,
  finalized_ops: usize,
  left_guard: usize,
  has_kept: bool,
  has_selected: bool,
  last_kept: Option<&'a Row>,
  #[cfg(test)]
  peak_entries: usize,
  #[cfg(test)]
  peak_data_len: usize,
}

impl<'a, Row, C: Ord + Clone> RemovalPlanner<'a, Row, C> {
  fn new() -> Self {
    Self {
      entries: Vec::new(),
      data: crate::KeyBufGuard::new(),
      tip: crate::KeyBufGuard::new(),
      finalized_ops: 0,
      left_guard: 0,
      has_kept: false,
      has_selected: false,
      last_kept: None,
      #[cfg(test)]
      peak_entries: 0,
      #[cfg(test)]
      peak_data_len: 0,
    }
  }

  fn push_op(&mut self, key: &[C]) {
    let shared_prefix = if self.entries.is_empty() {
      0
    } else {
      lcp_slices(&self.tip, key)
    };
    let data_start = self.data.len();
    self.data.extend_from_slice(&key[shared_prefix..]);
    self.entries.push(OpEntry {
      shared_prefix,
      data_start,
      len: key.len(),
      exact: false,
    });
    self.tip.truncate(shared_prefix);
    self.tip.extend_from_slice(&key[shared_prefix..]);
    #[cfg(test)]
    {
      self.peak_entries = self.peak_entries.max(self.entries.len());
      self.peak_data_len = self.peak_data_len.max(self.data.len());
    }
  }

  /// Compacts the unfinalized tail of operations that all share `self.tip[..target]` into a
  /// single maximal `DeletePrefix` operation of length `target`.
  fn collapse_tail(&mut self, target: usize) {
    if target == 0 || self.entries.len() == self.finalized_ops || self.tip.len() < target {
      return;
    }
    let mut idx = self.entries.len() - 1;
    while idx > self.finalized_ops && self.entries[idx].shared_prefix >= target {
      idx -= 1;
    }
    self.entries.truncate(idx + 1);
    let first = &mut self.entries[idx];
    debug_assert!(first.shared_prefix <= target);
    debug_assert!(first.len >= target);
    debug_assert!(!first.exact);
    first.len = target;
    self
      .data
      .truncate(first.data_start + (target - first.shared_prefix));
    self.tip.truncate(target);
  }

  fn on_selected<Pk: PrimaryKey<Row>>(&mut self, key: &[C])
  where
    Pk::Key: RadixKey<Owned = C>,
  {
    self.has_selected = true;
    if let Some(kept_row) = self.last_kept.take() {
      // First selected row after one or more kept rows. The caller has already dropped the
      // selected row's `Pk::extract` guard, so no two extractor guards overlap.
      let lcp_with_kept = {
        let kept_extracted = Pk::extract(kept_row);
        lcp_owned_to_key(key, &*kept_extracted)
      };
      self.left_guard = lcp_with_kept + 1;
      debug_assert_eq!(self.entries.len(), self.finalized_ops);
      self.push_op(key);
    } else if self.entries.len() == self.finalized_ops {
      // First selected row overall with no preceding kept rows.
      self.left_guard = 0;
      self.push_op(key);
    } else {
      let d = lcp_slices(&self.tip, key);
      let target = self.left_guard.max(d + 1);
      self.collapse_tail(target);
      if d < self.left_guard {
        self.finalized_ops = self.entries.len();
        self.left_guard = d + 1;
      }
      self.push_op(key);
    }
  }

  fn on_kept<Pk: PrimaryKey<Row>>(&mut self, row: &'a Row)
  where
    Pk::Key: RadixKey<Owned = C>,
  {
    self.has_kept = true;
    if self.entries.len() > self.finalized_ops {
      let d = {
        let extracted = Pk::extract(row);
        lcp_owned_to_key(&self.tip, &*extracted)
      };
      let target = self.left_guard.max(d + 1);
      self.collapse_tail(target);
      // Mark every unfinalized entry whose full key is a strict prefix of this surviving kept key
      // for exact-key removal. Monotonicity of sorted keys guarantees `common == lcp(entry, row)`.
      let mut common = d;
      for entry in self.entries[self.finalized_ops..].iter_mut().rev() {
        if entry.len <= common {
          entry.exact = true;
        }
        common = common.min(entry.shared_prefix);
      }
      self.finalized_ops = self.entries.len();
    }
    self.last_kept = Some(row);
  }

  fn finish(mut self) -> RemovalPlan<C> {
    if !self.has_selected {
      self.tip.drop_now();
      self.data.drop_now();
      return RemovalPlan::Empty;
    }
    if !self.has_kept {
      self.tip.drop_now();
      self.data.drop_now();
      return RemovalPlan::RemoveAll;
    }
    if self.entries.len() > self.finalized_ops {
      debug_assert!(self.left_guard >= 1);
      self.collapse_tail(self.left_guard);
    }
    self.tip.drop_now();
    RemovalPlan::Ops(CompactRemovalOps {
      entries: self.entries,
      data: self.data,
    })
  }
}

/// Plans compact, maximal-prefix deletions during a single ascending scan of a primary trie,
/// optionally recording the ascending ordinal positions of selected rows for index maintenance.
///
/// Online prefix collapsing merges wholly-selected subtrees (even when no row sits at the common
/// prefix, such as fixed-width integer or byte keys) as soon as their branch closes, and front-
/// coding avoids duplicating shared prefixes across retained entries. Selected ancestors with
/// surviving unselected descendants are marked for exact-key removal.
pub(crate) fn plan_removals<'a, Row: 'a, Pk: PrimaryKey<Row>>(
  rows: impl Iterator<Item = &'a Row>,
  mut predicate: impl FnMut(&Row) -> bool,
  mut selected_ordinals: Option<&mut Vec<usize>>,
) -> RemovalPlan<<Pk::Key as RadixKey>::Owned> {
  let mut planner = RemovalPlanner::new();
  let mut key_buf = crate::KeyBufGuard::new();
  for (ordinal, row) in rows.enumerate() {
    if predicate(row) {
      key_buf.clear();
      {
        let extracted = Pk::extract(row);
        key_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      planner.on_selected::<Pk>(&key_buf);
      if let Some(ordinals) = selected_ordinals.as_deref_mut() {
        ordinals.push(ordinal);
      }
    } else {
      planner.on_kept::<Pk>(row);
    }
  }
  key_buf.drop_now();
  planner.finish()
}

/// Removes the rows at `selected_ordinals` (ascending ordinal positions within `rows`) from
/// `indexes` while borrowing each row from a retained pre-delete primary snapshot.
pub(crate) fn remove_selected_from_indexes<'a, Row, Pk, Idx>(
  indexes: &mut Idx::Txn,
  rows: impl Iterator<Item = &'a Row>,
  selected_ordinals: &[usize],
) where
  Row: CheapClone + 'a,
  Pk: PrimaryKey<Row>,
  Idx: TableIndex<Row, Pk>,
{
  let mut selected = Vec::with_capacity(selected_ordinals.len());
  let mut sel_cursor = 0;
  for (ordinal, old) in rows.enumerate() {
    if sel_cursor == selected_ordinals.len() {
      break;
    }
    if ordinal == selected_ordinals[sel_cursor] {
      sel_cursor += 1;
      selected.push(old);
    }
  }
  Idx::__remove_batch(indexes, &selected);
}

#[cfg(test)]
pub(crate) fn plan_index_free_removals<'a, Row: 'a, Pk: PrimaryKey<Row>>(
  rows: impl Iterator<Item = &'a Row>,
  predicate: impl FnMut(&Row) -> bool,
) -> RemovalPlan<<Pk::Key as RadixKey>::Owned> {
  plan_removals::<Row, Pk>(rows, predicate, None)
}

/// A strongly typed, immutable, `O(1)`-clone in-memory table backed by persistent `iradix` tries.
///
/// - `Row`: stored row type. `Copy` and `CheapClone` structs are stored inline with zero forced
///   `Arc` allocation; heap-heavy rows can opt into `Arc<T>`, `Rc<T>`, or `triomphe::Arc<T>`.
/// - `Pk`: [`PrimaryKey`] extractor identifying the table's unique primary key.
/// - `Idx`: secondary index container (defaults to `()`; no bound on the type declaration).
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = ()> {
  primary: Option<Radix<<Pk::Key as RadixKey>::Owned, Row>>,
  indexes: Option<Idx>,
  _marker: PhantomData<fn() -> Pk>,
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx> Drop for Table<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    let primary_may_panic =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let indexes_may_panic = core::mem::needs_drop::<Idx>();
    if !primary_may_panic && !indexes_may_panic {
      return;
    }
    if !indexes_may_panic && !std::thread::panicking() && !crate::has_active_drop_scope() {
      return;
    }
    self.drop_isolated();
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Table<Row, Pk, Idx> {
  /// Creates an empty table with default-initialized secondary indexes.
  pub fn new() -> Self {
    Self::with_indexes(Idx::default())
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx> Table<Row, Pk, Idx> {
  /// Creates an empty table with explicitly constructed secondary indexes.
  pub fn with_indexes(indexes: Idx) -> Self {
    Self {
      primary: Some(Radix::new()),
      indexes: Some(indexes),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn primary_ref(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self.primary.as_ref().expect("active table primary")
  }

  #[inline]
  fn indexes_ref(&self) -> &Idx {
    self.indexes.as_ref().expect("active table indexes")
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_isolated(&mut self) {
    let mut first_panic = None;
    if let Some(primary) = self.primary.take() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(primary));
    }
    if let Some(indexes) = self.indexes.take() {
      crate::catch_first_panic_scoped(&mut first_panic, || drop(indexes));
    }
    if let Some(payload) = first_panic {
      crate::finish_drop_panic(payload);
    }
  }

  /// Returns the number of rows stored in this table.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.primary {
      Some(primary) => primary.len(),
      None => 0,
    }
  }

  /// Returns `true` if the table contains no rows.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Looks up a row by its primary key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, pk: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().get(pk.as_query_key())
  }

  /// Returns the row with the smallest primary key, or `None` if the table is empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.primary_ref().minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest primary key, or `None` if the table is empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.primary_ref().maximum().map(|(_, row)| row)
  }

  /// Iterates over every row in the table in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.primary_ref().values())
  }

  /// Iterates over every row in the table in descending primary-key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.primary_ref().values_rev())
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::descendants(
      self
        .primary_ref()
        .descendants_inclusive(prefix.as_query_key()),
    )
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in descending primary-key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let primary = self.primary_ref();
    RowIter::descendants_rev(primary.descendants_rev(q), primary.get(q))
  }

  /// Iterates over all rows whose primary key is `>= lower`, in ascending primary-key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range(self.primary_ref().seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose primary key is `<= upper`, in descending primary-key order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range_rev(
      self
        .primary_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Returns the row whose primary key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().get_ancestor(key.as_query_key())
  }

  /// Arms a [`Watch`] on `pk` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, pk: &Q) -> Watch
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().watch(pk.as_query_key())
  }

  /// Looks up `pk` and arms a [`Watch`] against the same immutable snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_watch<Q>(&self, pk: &Q) -> Watched<Option<&Row>>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let (value, watch) = self.primary_ref().get_watch(pk.as_query_key());
    Watched::new(value, watch)
  }

  /// Arms a [`Watch`] on every primary key starting with `prefix` (inclusive of exact matches).
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_prefix<Q>(&self, prefix: &Q) -> Watch
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().watch_prefix(prefix.as_query_key())
  }

  /// Iterates over rows whose primary key starts with `prefix` and arms a prefix [`Watch`] against
  /// the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let primary = self.primary_ref();
    let watch = primary.watch_prefix(q);
    Watched::new(
      RowIter::descendants(primary.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any row in this table is inserted, updated, or removed.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<Pk::Key as RadixKey>::Owned] = &[];
    self.primary_ref().watch_prefix(empty)
  }

  /// Returns a shared reference to the underlying primary-key radix trie.
  #[inline]
  pub fn primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self.primary_ref()
  }

  /// Returns a shared reference to the table's typed secondary indexes.
  #[inline]
  pub fn indexes(&self) -> &Idx {
    self.indexes_ref()
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> Table<Row, Pk, Idx> {
  /// Opens a lazy write transaction against this table.
  ///
  /// Untouched tables stay clean and return their original `O(1)`-cloned [`Table`] on commit
  /// without allocating per-index transactions.
  #[inline]
  pub fn txn(&self) -> TableTxn<Row, Pk, Idx>
  where
    Idx: Clone,
  {
    TableTxn {
      inner: Some(TxnInner::Clean(self.clone())),
      staging: TxnStaging::new(),
      invalidated: false,
    }
  }

  /// Fires watch notifications for the primary trie and every secondary index that changed
  /// between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  pub fn notify_changes_since(&self, old: &Self) {
    self.primary_ref().notify_changes_since(old.primary_ref());
    self.indexes_ref().notify_changes_since(old.indexes_ref());
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> + Clone> SchemaTable
  for Table<Row, Pk, Idx>
{
  type Txn = TableTxn<Row, Pk, Idx>;

  #[inline]
  fn begin_table(&self) -> Self::Txn {
    self.txn()
  }

  #[inline]
  fn commit_table(txn: &mut Self::Txn) -> Self {
    txn.commit_in_place()
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_table_changes_since(&self, old: &Self) {
    self.notify_changes_since(old);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Clone> Clone for Table<Row, Pk, Idx> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      primary: Some(self.primary_ref().clone()),
      indexes: Some(self.indexes_ref().clone()),
      _marker: PhantomData,
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: CheapClone> CheapClone for Table<Row, Pk, Idx> {}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Default for Table<Row, Pk, Idx> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Transaction-owned staging for incoming/removed rows and clean-table validation candidates so
/// neither rejected validations nor Phase 1 panics drop user values under an outer writer lock.
pub(crate) struct TxnStaging<Row, IdxTxn> {
  pub(crate) pending_row: Option<Row>,
  deferred_rows: Vec<Row>,
  pub(crate) pending_candidate: Option<IdxTxn>,
  deferred_candidates: Vec<IdxTxn>,
}

impl<Row, IdxTxn> TxnStaging<Row, IdxTxn> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      pending_row: None,
      deferred_rows: Vec::new(),
      pending_candidate: None,
      deferred_candidates: Vec::new(),
    }
  }

  #[inline]
  pub(crate) fn stage_row(&mut self, row: Row) -> &Row {
    if let Some(prev) = self.pending_row.replace(row)
      && core::mem::needs_drop::<Row>()
    {
      self.deferred_rows.push(prev);
    }
    self.pending_row.as_ref().expect("staged row")
  }

  #[inline]
  pub(crate) fn take_pending_row(&mut self) -> Row {
    self.pending_row.take().expect("staged row")
  }

  #[inline]
  pub(crate) fn stage_candidate(&mut self, candidate: IdxTxn) {
    if let Some(prev) = self.pending_candidate.replace(candidate)
      && core::mem::needs_drop::<IdxTxn>()
    {
      self.deferred_candidates.push(prev);
    }
  }

  #[inline]
  pub(crate) fn defer_pending_candidate(&mut self) {
    if let Some(candidate) = self.pending_candidate.take()
      && core::mem::needs_drop::<IdxTxn>()
    {
      self.deferred_candidates.push(candidate);
    }
  }

  #[cfg(feature = "std")]
  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.pending_row.is_none()
      && self.deferred_rows.is_empty()
      && self.pending_candidate.is_none()
      && self.deferred_candidates.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  pub(crate) fn drop_isolated(
    &mut self,
    first_panic: &mut Option<crate::PanicPayload>,
    explicit: bool,
    drop_candidate: fn(IdxTxn),
  ) {
    if let Some(row) = self.pending_row.take() {
      crate::catch_first_panic_leaf_mode(first_panic, explicit, || drop(row));
    }
    while let Some(row) = self.deferred_rows.pop() {
      crate::catch_first_panic_leaf_mode(first_panic, explicit, || drop(row));
    }
    if let Some(candidate) = self.pending_candidate.take() {
      crate::catch_first_panic_scoped_mode(first_panic, explicit, || drop_candidate(candidate));
    }
    while let Some(candidate) = self.deferred_candidates.pop() {
      crate::catch_first_panic_scoped_mode(first_panic, explicit, || drop_candidate(candidate));
    }
  }
}

/// Retained base table snapshot, pre-deletion trie snapshots, and displaced rows kept alive until
/// transaction teardown or after writer-lock release on commit.
struct DeferredCleanup<Row, Pk: PrimaryKey<Row>, Idx> {
  _base_table: Option<Table<Row, Pk, Idx>>,
  deferred_roots: Vec<Radix<<Pk::Key as RadixKey>::Owned, Row>>,
  deferred_rows: Vec<Row>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx> DeferredCleanup<Row, Pk, Idx> {
  #[inline]
  fn from_base(base_table: Table<Row, Pk, Idx>) -> Self {
    Self {
      _base_table: Some(base_table),
      deferred_roots: Vec::new(),
      deferred_rows: Vec::new(),
    }
  }

  #[inline]
  fn base_primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self
      ._base_table
      .as_ref()
      .expect("base table snapshot present")
      .primary_ref()
  }

  #[inline]
  fn latest_primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self
      .deferred_roots
      .last()
      .unwrap_or_else(|| self.base_primary())
  }

  #[inline]
  fn split_latest_and_rows(
    &mut self,
  ) -> (&Radix<<Pk::Key as RadixKey>::Owned, Row>, &mut Vec<Row>) {
    let latest = self.deferred_roots.last().unwrap_or_else(|| {
      self
        ._base_table
        .as_ref()
        .expect("base table snapshot present")
        .primary_ref()
    });
    (latest, &mut self.deferred_rows)
  }
}

#[inline]
fn sole_descendant_in<'a, C, Row, K>(primary: &'a RadixTxn<C, Row>, prefix: &K) -> Option<&'a Row>
where
  C: Ord,
  K: RadixKey<Owned = C> + ?Sized,
{
  let mut it = primary.descendants_inclusive(prefix);
  let only = it.next()?;
  it.next().is_none().then_some(only)
}

#[inline]
fn subtree_retained_in<C, Row, K>(
  primary: &RadixTxn<C, Row>,
  snap: &Radix<C, Row>,
  prefix: &K,
) -> bool
where
  C: Ord,
  K: RadixKey<Owned = C> + ?Sized,
{
  let mut cur_iter = primary.descendants_inclusive(prefix);
  let mut snap_iter = snap.descendants_inclusive(prefix);
  if core::mem::needs_drop::<C>() {
    let Some(first_cur) = cur_iter.next() else {
      return true;
    };
    if cur_iter.next().is_none() {
      return snap_iter.any(|orig| core::ptr::eq(first_cur, orig));
    }
    let mut cur_iter = primary.descendants_inclusive(prefix);
    loop {
      match (cur_iter.next(), snap_iter.next()) {
        (Some(cur), Some(orig)) if core::ptr::eq(cur, orig) => {}
        (None, None) => return true,
        _ => return false,
      }
    }
  }
  for cur in cur_iter {
    if !snap_iter.any(|orig| core::ptr::eq(cur, orig)) {
      return false;
    }
  }
  true
}

#[inline]
fn collect_retained_subtree_rows<'a, C, Row, K>(
  primary: &RadixTxn<C, Row>,
  snap: &'a Radix<C, Row>,
  prefix: &K,
  out: &mut Vec<&'a Row>,
) -> bool
where
  C: Ord,
  K: RadixKey<Owned = C> + ?Sized,
{
  let start = out.len();
  let mut cur_iter = primary.descendants_inclusive(prefix);
  let mut snap_iter = snap.descendants_inclusive(prefix);
  if core::mem::needs_drop::<C>() {
    let Some(first_cur) = cur_iter.next() else {
      return true;
    };
    if cur_iter.next().is_none() {
      if let Some(orig) = snap_iter.find(|orig| core::ptr::eq(first_cur, *orig)) {
        out.push(orig);
        return true;
      }
      return false;
    }
    let mut cur_iter = primary.descendants_inclusive(prefix);
    loop {
      match (cur_iter.next(), snap_iter.next()) {
        (Some(cur), Some(orig)) if core::ptr::eq(cur, orig) => out.push(orig),
        (None, None) => return true,
        _ => {
          out.truncate(start);
          return false;
        }
      }
    }
  }
  for cur in cur_iter {
    let Some(orig) = snap_iter.find(|orig| core::ptr::eq(cur, *orig)) else {
      out.truncate(start);
      return false;
    };
    out.push(orig);
  }
  true
}

fn all_ops_retained_in<C, Row>(
  primary: &RadixTxn<C, Row>,
  snap: &Radix<C, Row>,
  ops: &CompactRemovalOps<C>,
) -> bool
where
  C: Ord + Clone,
{
  let mut all = true;
  ops.for_each_op(|key, exact| {
    if !all {
      return;
    }
    if exact {
      let retained = primary
        .get(key)
        .zip(snap.get(key))
        .is_some_and(|(cur, orig)| core::ptr::eq(cur, orig));
      if !retained {
        all = false;
      }
    } else if !subtree_retained_in(primary, snap, key) {
      all = false;
    }
  });
  all
}

fn collect_retained_ops_rows<'a, C, Row>(
  primary: &RadixTxn<C, Row>,
  snap: &'a Radix<C, Row>,
  ops: &CompactRemovalOps<C>,
  out: &mut Vec<&'a Row>,
) -> bool
where
  C: Ord + Clone,
{
  let start = out.len();
  let mut all = true;
  ops.for_each_op(|key, exact| {
    if !all {
      return;
    }
    if exact {
      if let Some((cur, orig)) = primary.get(key).zip(snap.get(key))
        && core::ptr::eq(cur, orig)
      {
        out.push(orig);
      } else {
        all = false;
      }
    } else if !collect_retained_subtree_rows(primary, snap, key, out) {
      all = false;
    }
  });
  if !all {
    out.truncate(start);
  }
  all
}

fn private_ops_are_single_terminal<C, Row>(
  primary: &RadixTxn<C, Row>,
  snap: &Radix<C, Row>,
  ops: &CompactRemovalOps<C>,
) -> bool
where
  C: Ord + Clone,
{
  let mut ok = true;
  ops.for_each_op(|key, exact| {
    if !ok || exact {
      return;
    }
    if !subtree_retained_in(primary, snap, key) && sole_descendant_in(primary, key).is_none() {
      ok = false;
    }
  });
  ok
}

impl<Row, Pk: PrimaryKey<Row>, Idx> DeferredCleanup<Row, Pk, Idx> {
  #[cfg(feature = "std")]
  #[inline]
  fn is_empty(&self) -> bool {
    self._base_table.is_none() && self.deferred_rows.is_empty() && self.deferred_roots.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_non_empty(&mut self) {
    let mut first_panic = None;
    while let Some(row) = self.deferred_rows.pop() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(row));
    }
    while let Some(root) = self.deferred_roots.pop() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(root));
    }
    if let Some(base_table) = self._base_table.take() {
      crate::catch_first_panic_scoped(&mut first_panic, || drop(base_table));
    }
    if let Some(payload) = first_panic {
      crate::finish_drop_panic(payload);
    }
  }
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx> Drop for DeferredCleanup<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    if !self.is_empty() {
      self.drop_non_empty();
    }
  }
}

struct DirtyState<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  primary: RadixTxn<<Pk::Key as RadixKey>::Owned, Row>,
  indexes: Idx::Txn,
  cleanup: DeferredCleanup<Row, Pk, Idx>,
}

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  Clean(Table<Row, Pk, Idx>),
  Dirty(DirtyState<Row, Pk, Idx>),
  Committed {
    #[cfg(feature = "watch")]
    _dropped_primary: Option<RadixTxn<<Pk::Key as RadixKey>::Owned, Row>>,
    _committed_primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
    _indexes: Option<Idx::Txn>,
    _cleanup: Option<DeferredCleanup<Row, Pk, Idx>>,
  },
}

/// Write transaction handle for a single [`Table`], lazily promoted on first mutation.
///
/// Untouched tables remain clean and return the original `O(1)`-cloned [`Table`] untouched on
/// [`commit`](Self::commit). Reads through [`get`](Self::get) observe staged uncommitted writes.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = ()> {
  inner: Option<TxnInner<Row, Pk, Idx>>,
  staging: TxnStaging<Row, Idx::Txn>,
  /// Set while mutating primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable without moving or dropping previously staged rows while the
  /// outer writer lock is still held.
  invalidated: bool,
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_txn_parts<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>>(
  inner: Option<TxnInner<Row, Pk, Idx>>,
  staging: &mut TxnStaging<Row, Idx::Txn>,
) {
  let mut first_panic = None;
  if let Some(inner) = inner {
    match inner {
      TxnInner::Clean(table) => {
        crate::catch_first_panic_scoped(&mut first_panic, || drop(table));
      }
      TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup,
      }) => {
        crate::catch_first_panic_leaf(&mut first_panic, || drop(primary));
        if core::mem::needs_drop::<Idx::Txn>() {
          crate::catch_first_panic_scoped(&mut first_panic, || Idx::__drop_txn_isolated(indexes));
        }
        crate::catch_first_panic_scoped(&mut first_panic, || drop(cleanup));
      }
      TxnInner::Committed {
        #[cfg(feature = "watch")]
        _dropped_primary,
        _committed_primary,
        _indexes,
        _cleanup,
      } => {
        // Drop `_dropped_primary` before `_cleanup` so any retained `base` root stays referenced by
        // `_cleanup` and all row destructors run through `_cleanup`.
        #[cfg(feature = "watch")]
        crate::catch_first_panic_leaf(&mut first_panic, || drop(_dropped_primary));
        crate::catch_first_panic_leaf(&mut first_panic, || drop(_committed_primary));
        if let Some(indexes) = _indexes
          && core::mem::needs_drop::<Idx::Txn>()
        {
          crate::catch_first_panic_scoped(&mut first_panic, || Idx::__drop_txn_isolated(indexes));
        }
        crate::catch_first_panic_scoped(&mut first_panic, || drop(_cleanup));
      }
    }
  }
  staging.drop_isolated(&mut first_panic, false, Idx::__drop_txn_isolated);
  if let Some(payload) = first_panic {
    crate::finish_drop_panic(payload);
  }
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> Drop for TableTxn<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    if !core::mem::needs_drop::<Row>()
      && !core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>()
      && !core::mem::needs_drop::<Idx>()
      && !core::mem::needs_drop::<Idx::Txn>()
    {
      return;
    }
    if self.inner.is_none() && self.staging.is_empty() {
      return;
    }
    let inner = self.inner.take();
    drop_txn_parts(inner, &mut self.staging);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> TableTxn<Row, Pk, Idx> {
  /// Returns `true` if this table has been mutated in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      Some(TxnInner::Clean(_)) => false,
      Some(TxnInner::Dirty(_)) => true,
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the number of rows currently visible in this transaction.
  #[inline]
  pub const fn len(&self) -> usize {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      Some(TxnInner::Clean(table)) => table.len(),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.len(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns `true` if no rows are visible in this transaction.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Looks up a row by primary key using any compatible [`QueryKey`], reflecting staged
  /// uncommitted writes.
  #[inline]
  pub fn get<Q>(&self, pk: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.get(pk),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.get(pk.as_query_key()),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the row with the smallest primary key currently visible in this transaction.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.first(),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.values().next(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Iterates over every row currently visible in this transaction in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => RowIter::values(table.primary_ref().values()),
      Some(TxnInner::Dirty(dirty)) => RowIter::values(dirty.primary.values()),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Iterates over all rows currently visible in this transaction whose primary key starts with
  /// `prefix` (inclusive of exact matches), in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = prefix.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        RowIter::descendants(table.primary_ref().descendants_inclusive(q))
      }
      Some(TxnInner::Dirty(dirty)) => RowIter::descendants(dirty.primary.descendants_inclusive(q)),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the currently visible row whose primary key is the longest prefix of `key`
  /// (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = key.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.primary_ref().get_ancestor(q),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.get_ancestor(q),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  fn ensure_dirty_mut(&mut self) -> &mut DirtyState<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    if let Some(TxnInner::Clean(table)) = &self.inner {
      let primary = table.primary_ref().txn();
      let indexes = table.indexes_ref().begin();
      let Some(TxnInner::Clean(base_table)) = self.inner.take() else {
        unreachable!()
      };
      self.inner = Some(TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup: DeferredCleanup::from_base(base_table),
      }));
    }
    match self.inner.as_mut() {
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        dirty
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
      Some(TxnInner::Clean(_)) => unreachable!(),
    }
  }

  fn promote_clean_with_staged_candidate(&mut self) {
    if self.invalidated {
      txn_invalidated();
    }
    let primary = match &self.inner {
      Some(TxnInner::Clean(table)) => table.primary_ref().txn(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
      Some(TxnInner::Dirty(_)) => unreachable!(),
    };
    let Some(TxnInner::Clean(base_table)) = self.inner.take() else {
      unreachable!()
    };
    let indexes = self
      .staging
      .pending_candidate
      .take()
      .expect("staged validation candidate");
    self.inner = Some(TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup: DeferredCleanup::from_base(base_table),
    }));
    self.invalidated = true;
  }

  /// Atomically inserts or replaces a row, keeping primary and all secondary indexes consistent.
  ///
  /// Runs read-only Phase 1 validation across every index before promoting a clean table or
  /// mutating any trie. On failure, the table stays clean if untouched, zero state is modified,
  /// and ownership of `row` is returned inside [`InsertError`].
  pub fn insert(&mut self, row: Row) -> Result<Option<Row>, InsertError<Row>>
  where
    Row: CheapClone,
  {
    self.staging.stage_row(row);
    if self.invalidated {
      txn_invalidated();
    }
    let mut pk_owned = crate::KeyBufGuard::new();
    {
      let row_ref = self
        .staging
        .pending_row
        .as_ref()
        .expect("staged incoming row");
      let pk = Pk::extract(row_ref);
      pk_owned.extend(pk.components().map(Pk::Key::to_owned));
    }
    let (has_pending_candidate, is_update) = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        if Idx::SUPPORTS_CLEAN_VALIDATION {
          let row_ref = self
            .staging
            .pending_row
            .as_ref()
            .expect("staged incoming row");
          let res = match table.primary_ref().get(pk_owned.as_slice()) {
            Some(old) => table
              .indexes_ref()
              .validate_update_clean(&pk_owned, old, row_ref)
              .map(|()| (false, true)),
            None => table
              .indexes_ref()
              .validate_insert_clean(&pk_owned, row_ref)
              .map(|()| (false, false)),
          };
          match res {
            Ok(outcome) => outcome,
            Err(kind) => {
              pk_owned.drop_now();
              return Err(InsertError::new(self.staging.take_pending_row(), kind));
            }
          }
        } else {
          let candidate = table.indexes_ref().begin();
          self.staging.stage_candidate(candidate);
          let cand_ref = self
            .staging
            .pending_candidate
            .as_ref()
            .expect("staged validation candidate");
          let row_ref = self
            .staging
            .pending_row
            .as_ref()
            .expect("staged incoming row");
          let res = match table.primary_ref().get(pk_owned.as_slice()) {
            Some(old) => {
              Idx::validate_update(cand_ref, &pk_owned, old, row_ref).map(|()| (true, true))
            }
            None => Idx::validate_insert(cand_ref, &pk_owned, row_ref).map(|()| (true, false)),
          };
          match res {
            Ok(outcome) => outcome,
            Err(kind) => {
              self.staging.defer_pending_candidate();
              pk_owned.drop_now();
              return Err(InsertError::new(self.staging.take_pending_row(), kind));
            }
          }
        }
      }
      Some(TxnInner::Dirty(dirty)) => {
        let row_ref = self
          .staging
          .pending_row
          .as_ref()
          .expect("staged incoming row");
        let res = match dirty.primary.get(pk_owned.as_slice()) {
          Some(old) => {
            Idx::validate_update(&dirty.indexes, &pk_owned, old, row_ref).map(|()| (false, true))
          }
          None => Idx::validate_insert(&dirty.indexes, &pk_owned, row_ref).map(|()| (false, false)),
        };
        match res {
          Ok(outcome) => outcome,
          Err(kind) => {
            pk_owned.drop_now();
            return Err(InsertError::new(self.staging.take_pending_row(), kind));
          }
        }
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };

    if has_pending_candidate {
      self.promote_clean_with_staged_candidate();
    } else {
      let _ = self.ensure_dirty_mut();
    }
    let Some(TxnInner::Dirty(DirtyState {
      primary, indexes, ..
    })) = self.inner.as_mut()
    else {
      unreachable!()
    };
    let new_ref = self
      .staging
      .pending_row
      .as_ref()
      .expect("staged incoming row");
    if is_update {
      let old_ref = primary
        .get(pk_owned.as_slice())
        .expect("validated existing row present");
      Idx::apply_update(indexes, &pk_owned, old_ref, new_ref);
    } else {
      Idx::apply_insert(indexes, &pk_owned, new_ref);
    }
    let row = self.staging.take_pending_row();
    let displaced = primary.insert(pk_owned.as_slice(), row);
    if core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>()
      && let Some(old_row) = displaced
    {
      self.staging.stage_row(old_row);
      pk_owned.drop_now();
      self.invalidated = false;
      return Ok(Some(self.staging.take_pending_row()));
    }
    pk_owned.drop_now();
    self.invalidated = false;
    Ok(displaced)
  }

  /// Removes the row identified by `pk` from the primary and all secondary indexes.
  pub fn remove<Q>(&mut self, pk: &Q) -> Option<Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let pk = pk.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        table.primary_ref().get(pk)?;
      }
      Some(TxnInner::Dirty(dirty)) => {
        dirty.primary.get(pk)?;
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
    let _ = self.ensure_dirty_mut();
    let Some(TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup,
    })) = self.inner.as_mut()
    else {
      unreachable!()
    };
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let staged_via_prefix = if needs_root_defer
      && let Some(cur) = primary.get(pk)
      && primary.descendants_inclusive(pk).nth(1).is_none()
    {
      let retained = cleanup
        .latest_primary()
        .get(pk)
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      if retained
        || (core::mem::needs_drop::<Row>()
          && core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>())
      {
        let old_row = cur.cheap_clone();
        self.staging.stage_row(old_row);
        if !retained {
          #[cfg(feature = "watch")]
          let placeholder = cleanup.base_primary().txn();
          #[cfg(not(feature = "watch"))]
          let placeholder = Radix::new().txn();
          let snap = core::mem::replace(primary, placeholder).commit();
          *primary = snap.txn();
          cleanup.deferred_roots.push(snap);
        }
        let _ = primary.delete_prefix(pk);
        true
      } else {
        false
      }
    } else {
      false
    };
    if staged_via_prefix {
      if Idx::NEEDS_PER_ROW_REMOVE {
        let old_ref = self
          .staging
          .pending_row
          .as_ref()
          .expect("staged removed row");
        let mut old_pk = crate::KeyBufGuard::new();
        {
          let extracted = Pk::extract(old_ref);
          old_pk.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(indexes, &old_pk, old_ref);
        old_pk.drop_now();
      }
      self.invalidated = false;
      return Some(self.staging.take_pending_row());
    }
    let old = primary.remove(pk);
    if Idx::NEEDS_PER_ROW_REMOVE
      && let Some(old_row) = old
    {
      let old_ref = self.staging.stage_row(old_row);
      let mut old_pk = crate::KeyBufGuard::new();
      {
        let extracted = Pk::extract(old_ref);
        old_pk.extend(extracted.components().map(Pk::Key::to_owned));
      }
      Idx::remove(indexes, &old_pk, old_ref);
      old_pk.drop_now();
      self.invalidated = false;
      return Some(self.staging.take_pending_row());
    }
    self.invalidated = false;
    old
  }

  /// Removes every row whose primary key starts with `prefix` (inclusive of exact matches) from
  /// the primary and all secondary indexes, returning the number of rows removed.
  ///
  /// Keeps a clean table clean if no rows match `prefix`.
  pub fn remove_prefix<Q>(&mut self, prefix: &Q) -> usize
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = prefix.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        if table
          .primary_ref()
          .descendants_inclusive(q)
          .next()
          .is_none()
        {
          return 0;
        }
      }
      Some(TxnInner::Dirty(dirty)) => {
        if dirty.primary.descendants_inclusive(q).next().is_none() {
          return 0;
        }
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
    let _ = self.ensure_dirty_mut();
    let Some(TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup,
    })) = self.inner.as_mut()
    else {
      unreachable!()
    };
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let removed_count = if !needs_root_defer && !Idx::NEEDS_PER_ROW_REMOVE {
      primary.delete_prefix(q)
    } else if !Idx::NEEDS_PER_ROW_REMOVE
      && subtree_retained_in(primary, cleanup.latest_primary(), q)
    {
      primary.delete_prefix(q)
    } else if Idx::NEEDS_PER_ROW_REMOVE && {
      let mut selected = Vec::new();
      if collect_retained_subtree_rows(primary, cleanup.latest_primary(), q, &mut selected) {
        Idx::__remove_batch(indexes, &selected);
        true
      } else {
        false
      }
    } {
      primary.delete_prefix(q)
    } else if (!core::mem::needs_drop::<Row>()
      || !core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>())
      && let Some(only) = sole_descendant_in(primary, q)
    {
      let mut full_pk = crate::KeyBufGuard::new();
      {
        let extracted = Pk::extract(only);
        full_pk.extend(extracted.components().map(Pk::Key::to_owned));
      }
      let Some(old) = primary.remove(full_pk.as_slice()) else {
        unreachable!()
      };
      if Idx::NEEDS_PER_ROW_REMOVE {
        let old_ref = self.staging.stage_row(old);
        Idx::remove(indexes, &full_pk, old_ref);
        full_pk.drop_now();
        let removed = self.staging.take_pending_row();
        if core::mem::needs_drop::<Row>() {
          cleanup.deferred_rows.push(removed);
        }
      } else {
        if core::mem::needs_drop::<Row>() {
          cleanup.deferred_rows.push(old);
        }
        full_pk.drop_now();
      }
      1
    } else if !Idx::NEEDS_PER_ROW_REMOVE {
      if needs_root_defer {
        #[cfg(feature = "watch")]
        let placeholder = cleanup.base_primary().txn();
        #[cfg(not(feature = "watch"))]
        let placeholder = Radix::new().txn();
        let snap = core::mem::replace(primary, placeholder).commit();
        *primary = snap.txn();
        cleanup.deferred_roots.push(snap);
      }
      primary.delete_prefix(q)
    } else {
      #[cfg(feature = "watch")]
      let placeholder = cleanup.base_primary().txn();
      #[cfg(not(feature = "watch"))]
      let placeholder = Radix::new().txn();
      let snap = core::mem::replace(primary, placeholder).commit();
      *primary = snap.txn();
      cleanup.deferred_roots.push(snap);
      let snap_ref = cleanup
        .deferred_roots
        .last()
        .expect("just pushed pre-prefix snapshot");
      let selected: Vec<&Row> = snap_ref.descendants_inclusive(q).collect();
      Idx::__remove_batch(indexes, &selected);
      primary.delete_prefix(q)
    };
    self.invalidated = false;
    removed_count
  }

  /// Removes every row matching `predicate` from the primary and all secondary indexes, returning
  /// the number of rows removed.
  ///
  /// Keeps a clean table clean if no rows match `predicate`.
  pub fn remove_where(&mut self, predicate: impl FnMut(&Row) -> bool) -> usize
  where
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let mut selected_ordinals = Vec::new();
    let collect_ordinals = Idx::NEEDS_PER_ROW_REMOVE.then_some(&mut selected_ordinals);
    let plan = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        plan_removals::<Row, Pk>(table.primary_ref().values(), predicate, collect_ordinals)
      }
      Some(TxnInner::Dirty(dirty)) => {
        plan_removals::<Row, Pk>(dirty.primary.values(), predicate, collect_ordinals)
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };
    match plan {
      RemovalPlan::Empty => 0,
      RemovalPlan::RemoveAll => {
        let DirtyState {
          primary,
          indexes,
          cleanup,
        } = self.ensure_dirty_mut();
        let count = primary.len();
        if !needs_root_defer && !Idx::NEEDS_PER_ROW_REMOVE {
          primary.clear();
        } else if Idx::__SUPPORTS_BULK_CLEAR {
          #[cfg(feature = "watch")]
          let fresh = cleanup.base_primary().txn();
          #[cfg(not(feature = "watch"))]
          let fresh = Radix::new().txn();
          let old_snap = core::mem::replace(primary, fresh).commit();
          primary.clear();
          cleanup.deferred_roots.push(old_snap);
          Idx::__clear(indexes);
        } else {
          #[cfg(feature = "watch")]
          let fresh = cleanup.base_primary().txn();
          #[cfg(not(feature = "watch"))]
          let fresh = Radix::new().txn();
          let old_snap = core::mem::replace(primary, fresh).commit();
          primary.clear();
          cleanup.deferred_roots.push(old_snap);
          if Idx::NEEDS_PER_ROW_REMOVE {
            let old_snap_ref = cleanup
              .deferred_roots
              .last()
              .expect("just pushed pre-remove snapshot");
            let selected: Vec<&Row> = old_snap_ref.values().collect();
            Idx::__remove_batch(indexes, &selected);
          }
        }
        self.invalidated = false;
        count
      }
      RemovalPlan::Ops(ops) => {
        let DirtyState {
          primary,
          indexes,
          cleanup,
        } = self.ensure_dirty_mut();
        let mut removed = 0;
        if !needs_root_defer && !Idx::NEEDS_PER_ROW_REMOVE {
          ops.for_each_op(|key, exact| {
            if exact {
              if primary.remove(key).is_some() {
                removed += 1;
              }
            } else {
              removed += primary.delete_prefix(key);
            }
          });
        } else if !Idx::NEEDS_PER_ROW_REMOVE
          && all_ops_retained_in(primary, cleanup.latest_primary(), &ops)
        {
          ops.for_each_op(|key, exact| {
            if exact {
              if let Some(old) = primary.remove(key) {
                if core::mem::needs_drop::<Row>() {
                  cleanup.deferred_rows.push(old);
                }
                removed += 1;
              }
            } else {
              removed += primary.delete_prefix(key);
            }
          });
        } else if Idx::NEEDS_PER_ROW_REMOVE && {
          let mut selected = Vec::with_capacity(selected_ordinals.len());
          if collect_retained_ops_rows(primary, cleanup.latest_primary(), &ops, &mut selected) {
            Idx::__remove_batch(indexes, &selected);
            true
          } else {
            false
          }
        } {
          ops.for_each_op(|key, exact| {
            if exact {
              if let Some(old) = primary.remove(key) {
                if core::mem::needs_drop::<Row>() {
                  cleanup.deferred_rows.push(old);
                }
                removed += 1;
              }
            } else {
              removed += primary.delete_prefix(key);
            }
          });
        } else if (!core::mem::needs_drop::<Row>()
          || !core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>())
          && private_ops_are_single_terminal(primary, cleanup.latest_primary(), &ops)
        {
          if Idx::NEEDS_PER_ROW_REMOVE {
            let mut retained_op_ordinals = Vec::new();
            {
              let (latest, deferred_rows) = cleanup.split_latest_and_rows();
              let deferred_start = deferred_rows.len();
              let mut tmp_rows = Vec::new();
              let mut selected = Vec::with_capacity(selected_ordinals.len());
              let mut full_pk = crate::KeyBufGuard::new();
              let mut op_idx = 0usize;
              ops.for_each_op(|key, exact| {
                if !exact && collect_retained_subtree_rows(primary, latest, key, &mut selected) {
                  retained_op_ordinals.push(op_idx);
                } else {
                  let old = if exact {
                    primary.remove(key)
                  } else {
                    full_pk.clear();
                    {
                      let only =
                        sole_descendant_in(primary, key).expect("sole private descendant present");
                      let extracted = Pk::extract(only);
                      full_pk.extend(extracted.components().map(Pk::Key::to_owned));
                    }
                    primary.remove(full_pk.as_slice())
                  };
                  if let Some(old) = old {
                    if core::mem::needs_drop::<Row>() {
                      deferred_rows.push(old);
                    } else {
                      tmp_rows.push(old);
                    }
                    removed += 1;
                  }
                }
                op_idx += 1;
              });
              full_pk.drop_now();
              if core::mem::needs_drop::<Row>() {
                selected.extend(&deferred_rows[deferred_start..]);
              } else {
                selected.extend(&tmp_rows);
              }
              Idx::__remove_batch(indexes, &selected);
            }
            if !retained_op_ordinals.is_empty() {
              let mut cur_idx = 0usize;
              let mut ord_pos = 0usize;
              ops.for_each_op(|key, _exact| {
                if ord_pos < retained_op_ordinals.len() && cur_idx == retained_op_ordinals[ord_pos]
                {
                  removed += primary.delete_prefix(key);
                  ord_pos += 1;
                }
                cur_idx += 1;
              });
            }
          } else {
            let mut full_pk = crate::KeyBufGuard::new();
            ops.for_each_op(|key, exact| {
              if !exact && subtree_retained_in(primary, cleanup.latest_primary(), key) {
                removed += primary.delete_prefix(key);
              } else {
                let old = if exact {
                  primary.remove(key)
                } else {
                  full_pk.clear();
                  {
                    let only =
                      sole_descendant_in(primary, key).expect("sole private descendant present");
                    let extracted = Pk::extract(only);
                    full_pk.extend(extracted.components().map(Pk::Key::to_owned));
                  }
                  primary.remove(full_pk.as_slice())
                };
                if let Some(old) = old {
                  if core::mem::needs_drop::<Row>() {
                    cleanup.deferred_rows.push(old);
                  }
                  removed += 1;
                }
              }
            });
            full_pk.drop_now();
          }
        } else {
          if needs_root_defer || Idx::NEEDS_PER_ROW_REMOVE {
            #[cfg(feature = "watch")]
            let placeholder = cleanup.base_primary().txn();
            #[cfg(not(feature = "watch"))]
            let placeholder = Radix::new().txn();
            let snap = core::mem::replace(primary, placeholder).commit();
            *primary = snap.txn();
            cleanup.deferred_roots.push(snap);
            if Idx::NEEDS_PER_ROW_REMOVE {
              let snap_ref = cleanup
                .deferred_roots
                .last()
                .expect("just pushed pre-remove snapshot");
              remove_selected_from_indexes::<Row, Pk, Idx>(
                indexes,
                snap_ref.values(),
                &selected_ordinals,
              );
            }
          }
          ops.for_each_op(|key, exact| {
            if exact {
              // Mixed subtree (selected node with surviving descendants): `iradix 0.3` lacks a
              // non-cloning exact-node deletion; switch once `iradix::delete_exact` lands.
              if let Some(old) = primary.remove(key) {
                if core::mem::needs_drop::<Row>() {
                  cleanup.deferred_rows.push(old);
                }
                removed += 1;
              }
            } else {
              removed += primary.delete_prefix(key);
            }
          });
        }
        ops.drop_now();
        self.invalidated = false;
        removed
      }
    }
  }

  /// Removes every row from the primary and all secondary indexes, returning the number of rows
  /// removed.
  ///
  /// Keeps an already-empty clean table clean.
  pub fn clear(&mut self) -> usize
  where
    Row: CheapClone,
  {
    if self.is_empty() {
      return 0;
    }
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    if !Idx::NEEDS_PER_ROW_REMOVE && !needs_root_defer {
      let removed_count = primary.len();
      primary.clear();
      self.invalidated = false;
      return removed_count;
    }
    if Idx::__SUPPORTS_BULK_CLEAR {
      let removed_count = primary.len();
      #[cfg(feature = "watch")]
      let fresh = cleanup.base_primary().txn();
      #[cfg(not(feature = "watch"))]
      let fresh = Radix::new().txn();
      let old_snap = core::mem::replace(primary, fresh).commit();
      primary.clear();
      cleanup.deferred_roots.push(old_snap);
      Idx::__clear(indexes);
      self.invalidated = false;
      return removed_count;
    }
    #[cfg(feature = "watch")]
    let fresh = cleanup.base_primary().txn();
    #[cfg(not(feature = "watch"))]
    let fresh = Radix::new().txn();
    let old_snap = core::mem::replace(primary, fresh).commit();
    primary.clear();
    let removed_count = old_snap.len();
    cleanup.deferred_roots.push(old_snap);
    if Idx::NEEDS_PER_ROW_REMOVE {
      let old_snap_ref = cleanup
        .deferred_roots
        .last()
        .expect("just pushed pre-clear snapshot");
      let selected: Vec<&Row> = old_snap_ref.values().collect();
      Idx::__remove_batch(indexes, &selected);
    }
    self.invalidated = false;
    removed_count
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    #[cfg(feature = "std")]
    let _pause = crate::DropScopePauseGuard::enter();
    self.commit_inner()
  }

  #[inline]
  fn commit_inner(mut self) -> Table<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
        #[cfg(feature = "std")]
        if !self.staging.is_empty() {
          let mut first_panic = None;
          self
            .staging
            .drop_isolated(&mut first_panic, true, Idx::__drop_txn_isolated);
          if let Some(payload) = first_panic {
            let mut resume = Some(payload);
            crate::catch_first_panic_scoped(&mut resume, || drop(table));
            std::panic::resume_unwind(resume.expect("first panic payload preserved"));
          }
        }
        table
      }
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        let committed_indexes = Idx::commit(&mut dirty.indexes);
        let Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup,
        })) = self.inner.take()
        else {
          unreachable!()
        };
        #[cfg(feature = "watch")]
        let (committed_primary, dropped_primary) =
          if primary.is_empty() && cleanup.base_primary().is_empty() {
            (cleanup.base_primary().clone(), Some(primary))
          } else {
            (primary.commit(), None)
          };
        #[cfg(not(feature = "watch"))]
        let committed_primary = primary.commit();
        let committed = Table {
          primary: Some(committed_primary),
          indexes: Some(committed_indexes),
          _marker: PhantomData,
        };
        #[cfg(feature = "std")]
        {
          let mut first_panic = None;
          #[cfg(feature = "watch")]
          crate::catch_first_panic_leaf_mode(&mut first_panic, true, || drop(dropped_primary));
          if core::mem::needs_drop::<Idx::Txn>() {
            crate::catch_first_panic_scoped_explicit(&mut first_panic, || {
              Idx::__drop_txn_isolated(indexes)
            });
          }
          crate::catch_first_panic_scoped_explicit(&mut first_panic, || drop(cleanup));
          self
            .staging
            .drop_isolated(&mut first_panic, true, Idx::__drop_txn_isolated);
          self.invalidated = false;
          if let Some(payload) = first_panic {
            let mut resume = Some(payload);
            crate::catch_first_panic_scoped(&mut resume, || drop(committed));
            std::panic::resume_unwind(resume.expect("first panic payload preserved"));
          }
        }
        #[cfg(not(feature = "std"))]
        {
          let _cleanup = cleanup;
          let _indexes = indexes;
          #[cfg(feature = "watch")]
          let _dropped_primary = dropped_primary;
          self.invalidated = false;
        }
        committed
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  #[inline]
  pub(crate) fn commit_in_place(&mut self) -> Table<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        self.invalidated = true;
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
        let committed_primary = table.primary_ref().clone();
        self.inner = Some(TxnInner::Committed {
          #[cfg(feature = "watch")]
          _dropped_primary: None,
          _committed_primary: committed_primary,
          _indexes: None,
          _cleanup: None,
        });
        self.invalidated = false;
        table
      }
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        let committed_indexes = Idx::commit(&mut dirty.indexes);
        let Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup,
        })) = self.inner.take()
        else {
          unreachable!()
        };
        #[cfg(feature = "watch")]
        let (committed_primary, dropped_primary) =
          if primary.is_empty() && cleanup.base_primary().is_empty() {
            // Net None -> None transition: carry `base_primary`'s exact empty-epoch watch slot
            // regardless of intermediate snapshot swaps during bulk deletions.
            (cleanup.base_primary().clone(), Some(primary))
          } else {
            (primary.commit(), None)
          };
        #[cfg(not(feature = "watch"))]
        let committed_primary = primary.commit();
        let retained_primary = committed_primary.clone();
        let committed = Table {
          primary: Some(committed_primary),
          indexes: Some(committed_indexes),
          _marker: PhantomData,
        };
        self.inner = Some(TxnInner::Committed {
          #[cfg(feature = "watch")]
          _dropped_primary: dropped_primary,
          _committed_primary: retained_primary,
          _indexes: Some(indexes),
          _cleanup: Some(cleanup),
        });
        self.invalidated = false;
        committed
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }
}

#[cfg(test)]
mod planner_tests {
  use super::*;

  struct BytesPk;
  impl PrimaryKey<Vec<u8>> for BytesPk {
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(row: &Vec<u8>) -> Self::Ref<'_> {
      row.as_slice()
    }
  }

  struct U64Pk;
  impl PrimaryKey<u64> for U64Pk {
    type Key = u64;
    type Ref<'a> = &'a u64;

    fn extract(row: &u64) -> Self::Ref<'_> {
      row
    }
  }

  fn collect_ops<C: Clone>(plan: &RemovalPlan<C>) -> Vec<(Vec<C>, bool)> {
    match plan {
      RemovalPlan::Empty | RemovalPlan::RemoveAll => Vec::new(),
      RemovalPlan::Ops(ops) => {
        let mut out = Vec::new();
        ops.for_each_op(|key, exact| out.push((key.to_vec(), exact)));
        out
      }
    }
  }

  #[test]
  fn fixed_width_prefix_coalesces_without_prefix_row() {
    let rows = [std::vec![1u8, 0], std::vec![1, 1], std::vec![2, 0]];
    let plan = plan_index_free_removals::<Vec<u8>, BytesPk>(rows.iter(), |k| k[0] == 1);
    assert_eq!(collect_ops(&plan), std::vec![(std::vec![1u8], false)]);

    // Fixed-width u64 keys sharing 7 leading big-endian bytes coalesce into one 7-byte prefix.
    let u64_rows: [u64; 4] = [
      0x0000_0000_0000_0100,
      0x0000_0000_0000_0101,
      0x0000_0000_0000_01FF,
      0x0000_0000_0000_0200,
    ];
    let plan = plan_index_free_removals::<u64, U64Pk>(u64_rows.iter(), |&k| k < 0x200);
    assert_eq!(
      collect_ops(&plan),
      std::vec![(std::vec![0u8, 0, 0, 0, 0, 0, 1], false)]
    );
  }

  #[test]
  fn long_shared_prefix_bounds_peak_planning_memory() {
    #[cfg(miri)]
    const PREFIX_LEN: usize = 256;
    #[cfg(not(miri))]
    const PREFIX_LEN: usize = 4096;

    #[cfg(miri)]
    const SELECTED_COUNT: u32 = 300;
    #[cfg(not(miri))]
    const SELECTED_COUNT: u32 = 4096;

    let mut prefix = std::vec![0x42u8; PREFIX_LEN];
    prefix[0] = 1;

    // 1. Contiguous selected group with a trailing kept key in a sibling branch collapses to 1 op
    //    of length 1 and bounds peak planner storage far below `SELECTED_COUNT * PREFIX_LEN`.
    let mut planner = RemovalPlanner::<Vec<u8>, u8>::new();
    let mut key_buf = Vec::with_capacity(PREFIX_LEN + 4);
    for i in 0..SELECTED_COUNT {
      key_buf.clear();
      key_buf.extend_from_slice(&prefix);
      key_buf.extend_from_slice(&i.to_be_bytes());
      planner.on_selected::<BytesPk>(&key_buf);
    }
    let mut trailing_kept = std::vec![0x42u8; PREFIX_LEN + 4];
    trailing_kept[0] = 2;
    planner.on_kept::<BytesPk>(&trailing_kept);

    let peak_entries = planner.peak_entries;
    let peak_data_len = planner.peak_data_len;
    let plan = planner.finish();
    assert_eq!(collect_ops(&plan), std::vec![(std::vec![1u8], false)]);
    assert!(
      peak_entries <= 520,
      "expected online collapsing to bound pending ops, got {peak_entries}"
    );
    assert!(
      peak_data_len <= PREFIX_LEN + 1024,
      "expected front-coding + collapsing to avoid duplicating prefix, got {peak_data_len}"
    );

    // 2. Non-coalescable alternating keys sharing the same long prefix store the prefix once via
    //    front-coding rather than once per selected key.
    let kept_rows: Vec<Vec<u8>> = (0..SELECTED_COUNT)
      .filter(|i| i % 2 == 1)
      .map(|i| {
        let mut row = Vec::with_capacity(PREFIX_LEN + 4);
        row.extend_from_slice(&prefix);
        row.extend_from_slice(&i.to_be_bytes());
        row
      })
      .collect();
    let mut alt_planner = RemovalPlanner::<Vec<u8>, u8>::new();
    for i in 0..SELECTED_COUNT {
      if i % 2 == 0 {
        key_buf.clear();
        key_buf.extend_from_slice(&prefix);
        key_buf.extend_from_slice(&i.to_be_bytes());
        alt_planner.on_selected::<BytesPk>(&key_buf);
      } else {
        alt_planner.on_kept::<BytesPk>(&kept_rows[(i / 2) as usize]);
      }
    }
    let alt_peak_data = alt_planner.peak_data_len;
    let alt_plan = alt_planner.finish();
    let expected_selected = (SELECTED_COUNT / 2) as usize;
    match alt_plan {
      RemovalPlan::Ops(ops) => {
        assert_eq!(ops.entries.len(), expected_selected);
        assert!(
          alt_peak_data <= PREFIX_LEN + expected_selected * 4 + 16,
          "expected front-coded alternating data <= ~prefix + suffixes, got {alt_peak_data}"
        );
      }
      _ => panic!("expected Ops plan for alternating selection"),
    }
  }

  #[test]
  fn exhaustive_subsets_match_exact_oracle_and_maximal_prefixes() {
    #[cfg(miri)]
    let keys = [
      std::vec![],
      std::vec![0],
      std::vec![0, 0],
      std::vec![1],
      std::vec![1, 0, 0],
      std::vec![1, 0, 1],
      std::vec![1, 1],
      std::vec![2, 0],
    ];
    #[cfg(not(miri))]
    let keys = [
      std::vec![],
      std::vec![0],
      std::vec![0, 0],
      std::vec![0, 0, 1],
      std::vec![0, 1],
      std::vec![1],
      std::vec![1, 0],
      std::vec![1, 0, 0],
      std::vec![1, 0, 1],
      std::vec![1, 1],
      std::vec![2, 0],
    ];

    let n = keys.len();
    for mask in 0usize..(1usize << n) {
      let plan = plan_index_free_removals::<Vec<u8>, BytesPk>(keys.iter(), |k| {
        let idx = keys.iter().position(|x| x == k).unwrap();
        (mask & (1usize << idx)) != 0
      });

      let expected_kept: Vec<Vec<u8>> = keys
        .iter()
        .enumerate()
        .filter(|(i, _)| (mask & (1usize << i)) == 0)
        .map(|(_, k)| k.clone())
        .collect();

      if mask == 0 {
        assert!(matches!(plan, RemovalPlan::Empty));
        continue;
      }
      if mask == (1usize << n) - 1 {
        assert!(matches!(plan, RemovalPlan::RemoveAll));
        continue;
      }

      let ops = collect_ops(&plan);
      assert!(!ops.is_empty(), "mask={mask:#b} must emit at least one op");

      let mut state = keys.to_vec();
      for (op_key, exact) in &ops {
        let before = state.len();
        if *exact {
          // Exact removal is emitted only when a surviving kept key is a strict descendant.
          assert!(
            expected_kept
              .iter()
              .any(|kept| kept.len() > op_key.len() && kept.starts_with(op_key)),
            "mask={mask:#b}: unnecessary exact op {op_key:?}"
          );
          state.retain(|k| k != op_key);
          assert_eq!(state.len() + 1, before);
        } else {
          // DeletePrefix must never hit a kept key and must be maximal (shortening by 1 hits a
          // kept key).
          assert!(
            !expected_kept.iter().any(|kept| kept.starts_with(op_key)),
            "mask={mask:#b}: prefix op {op_key:?} hits kept key"
          );
          assert!(
            !op_key.is_empty(),
            "mask={mask:#b}: empty prefix with kept keys"
          );
          let shorter = &op_key[..op_key.len() - 1];
          assert!(
            expected_kept.iter().any(|kept| kept.starts_with(shorter)),
            "mask={mask:#b}: prefix op {op_key:?} could shorten to {shorter:?}"
          );
          state.retain(|k| !k.starts_with(op_key));
          assert!(
            state.len() < before,
            "mask={mask:#b}: redundant no-op prefix {op_key:?}"
          );
        }
      }
      assert_eq!(state, expected_kept, "mask={mask:#b}: final state mismatch");
    }
  }

  #[test]
  fn repeated_intra_txn_terminal_table_removals_reuse_latest_deferred_snapshot() {
    #[cfg(miri)]
    const COUNT: u64 = 32;
    #[cfg(not(miri))]
    const COUNT: u64 = 128;

    struct ArcU64Pk;
    impl PrimaryKey<std::sync::Arc<u64>> for ArcU64Pk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &std::sync::Arc<u64>) -> Self::Ref<'_> {
        row
      }
    }

    let tbl = Table::<std::sync::Arc<u64>, ArcU64Pk>::new();
    let mut txn = tbl.txn();
    for i in 0..COUNT {
      assert!(txn.insert(std::sync::Arc::new(i)).unwrap().is_none());
    }
    for i in 0..COUNT {
      assert!(txn.remove(&i).is_some());
    }
    match txn.inner.as_ref() {
      Some(TxnInner::Dirty(dirty)) => {
        assert!(dirty.primary.is_empty());
        assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
      }
      _ => panic!("expected dirty table transaction"),
    }

    // Destructible primary-key components retain at most one pre-delete snapshot.
    struct ArcStringSlicePk;
    impl PrimaryKey<std::sync::Arc<[std::string::String; 1]>> for ArcStringSlicePk {
      type Key = [std::string::String];
      type Ref<'a> = &'a [std::string::String];
      fn extract(row: &std::sync::Arc<[std::string::String; 1]>) -> Self::Ref<'_> {
        row.as_slice()
      }
    }
    let stbl = Table::<std::sync::Arc<[std::string::String; 1]>, ArcStringSlicePk>::new();
    let mut stxn = stbl.txn();
    for i in 0..COUNT {
      let row = std::sync::Arc::new([std::format!("k/{i:04}")]);
      assert!(stxn.insert(row).unwrap().is_none());
    }
    for i in 0..COUNT {
      let key = [std::format!("k/{i:04}")];
      assert!(stxn.remove(key.as_slice()).is_some());
    }
    match stxn.inner.as_ref() {
      Some(TxnInner::Dirty(dirty)) => {
        assert!(dirty.primary.is_empty());
        assert_eq!(dirty.cleanup.deferred_roots.len(), 1);
      }
      _ => panic!("expected dirty string-key table transaction"),
    }
  }

  #[test]
  fn child_first_remove_repeated_prefix_and_two_row_bucket_clear_keep_roots_bounded() {
    use crate::{KeyExtractor, MultiIndex, MultiKeyExtractor, SecondaryIndex};

    #[cfg(miri)]
    const N: u32 = 16;
    #[cfg(not(miri))]
    const N: u32 = 128;

    #[derive(Debug)]
    struct Row {
      pk: Vec<u32>,
      grp_u32: [u32; 1],
      grp_str: [std::string::String; 1],
    }

    struct RowPk;
    impl PrimaryKey<std::sync::Arc<Row>> for RowPk {
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      fn extract(row: &std::sync::Arc<Row>) -> Self::Ref<'_> {
        row.pk.as_slice()
      }
    }

    struct GrpU32;
    impl KeyExtractor<std::sync::Arc<Row>> for GrpU32 {
      const NAME: &'static str = "grp_u32";
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      fn extract(row: &std::sync::Arc<Row>) -> Option<Self::Ref<'_>> {
        Some(row.grp_u32.as_slice())
      }
    }

    struct GrpU32Multi;
    impl MultiKeyExtractor<std::sync::Arc<Row>> for GrpU32Multi {
      const NAME: &'static str = "grp_u32_multi";
      type Key = [u32];
      type Ref<'a> = &'a [u32];
      type Iter<'a> = core::iter::Once<&'a [u32]>;
      fn extract(row: &std::sync::Arc<Row>) -> Self::Iter<'_> {
        core::iter::once(row.grp_u32.as_slice())
      }
    }

    struct GrpStr;
    impl KeyExtractor<std::sync::Arc<Row>> for GrpStr {
      const NAME: &'static str = "grp_str";
      type Key = [std::string::String];
      type Ref<'a> = &'a [std::string::String];
      fn extract(row: &std::sync::Arc<Row>) -> Option<Self::Ref<'_>> {
        Some(row.grp_str.as_slice())
      }
    }

    struct GrpStrMulti;
    impl MultiKeyExtractor<std::sync::Arc<Row>> for GrpStrMulti {
      const NAME: &'static str = "grp_str_multi";
      type Key = [std::string::String];
      type Ref<'a> = &'a [std::string::String];
      type Iter<'a> = core::iter::Once<&'a [std::string::String]>;
      fn extract(row: &std::sync::Arc<Row>) -> Self::Iter<'_> {
        core::iter::once(row.grp_str.as_slice())
      }
    }

    let mk = |pk: Vec<u32>, g: u32| {
      std::sync::Arc::new(Row {
        pk,
        grp_u32: [g],
        grp_str: [std::format!("g/{g:04}")],
      })
    };

    // 1. Child-first TableTxn::remove (`[i, 0]` then `[i]`) retains 0 extra primary roots.
    let mut base = Table::<std::sync::Arc<Row>, RowPk>::new();
    {
      let mut tx = base.txn();
      for i in 0..N {
        tx.insert(mk(std::vec![i], i)).unwrap();
        tx.insert(mk(std::vec![i, 0], i)).unwrap();
      }
      base = tx.commit();
    }
    {
      let mut tx = base.txn();
      for i in 0..N {
        assert!(tx.remove([i, 0].as_slice()).is_some());
        assert!(tx.remove([i].as_slice()).is_some());
      }
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
        }
        _ => panic!("expected dirty table transaction"),
      }
    }

    // 2. Repeated remove_prefix (from committed base AND from fresh intra-txn inserts) retains at
    //    most 1 root across all N disjoint subtrees.
    {
      let mut tx = base.txn();
      for i in 0..N {
        assert_eq!(tx.remove_prefix([i].as_slice()), 2);
      }
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
        }
        _ => panic!("expected dirty table transaction"),
      }
    }
    {
      let empty = Table::<std::sync::Arc<Row>, RowPk>::new();
      let mut tx = empty.txn();
      for i in 0..N {
        tx.insert(mk(std::vec![i, 0], i)).unwrap();
        tx.insert(mk(std::vec![i, 1], i)).unwrap();
      }
      for i in 0..N {
        assert_eq!(tx.remove_prefix([i].as_slice()), 2);
      }
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert_eq!(dirty.cleanup.deferred_roots.len(), 1);
        }
        _ => panic!("expected dirty table transaction"),
      }
    }

    // 3. Clearing and partial remove_where over N two-row buckets (both `[u32]` and `[String]`
    //    keys) keep primary, SecondaryIndex, and MultiIndex retained roots <= 1.
    type BucketIdx = (
      SecondaryIndex<std::sync::Arc<Row>, GrpU32>,
      MultiIndex<std::sync::Arc<Row>, GrpU32Multi>,
      SecondaryIndex<std::sync::Arc<Row>, GrpStr>,
      MultiIndex<std::sync::Arc<Row>, GrpStrMulti>,
    );
    let mut indexed = Table::<std::sync::Arc<Row>, RowPk, BucketIdx>::new();
    {
      let mut tx = indexed.txn();
      for i in 0..N {
        tx.insert(mk(std::vec![i, 0], i)).unwrap();
        tx.insert(mk(std::vec![i, 1], i)).unwrap();
      }
      indexed = tx.commit();
    }
    for use_remove_where_all in [false, true] {
      let mut tx = indexed.txn();
      let removed = if use_remove_where_all {
        tx.remove_where(|_| true)
      } else {
        tx.clear()
      };
      assert_eq!(removed, (N as usize) * 2);
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert!(dirty.cleanup.deferred_roots.len() <= 1);
          assert!(dirty.indexes.0.roots.deferred_len() <= 1);
          assert!(dirty.indexes.1.roots.deferred_len() <= 1);
          assert!(dirty.indexes.2.roots.deferred_len() <= 1);
          assert!(dirty.indexes.3.roots.deferred_len() <= 1);
        }
        _ => panic!("expected dirty indexed table transaction"),
      }
    }
    // Partial remove_where deleting N - 1 two-row buckets (Ops path + __remove_batch).
    {
      let mut tx = indexed.txn();
      assert_eq!(
        tx.remove_where(|r| r.grp_u32[0] > 0),
        ((N - 1) as usize) * 2
      );
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert_eq!(dirty.primary.len(), 2);
          assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
          assert_eq!(dirty.indexes.0.roots.deferred_len(), 0);
          assert_eq!(dirty.indexes.1.roots.deferred_len(), 0);
          assert_eq!(dirty.indexes.2.roots.deferred_len(), 0);
          assert_eq!(dirty.indexes.3.roots.deferred_len(), 0);
        }
        _ => panic!("expected dirty indexed table transaction"),
      }
    }
    // Partial remove_where over freshly inserted (same-txn) two-row buckets with `[String]` keys.
    {
      let empty_idx = Table::<std::sync::Arc<Row>, RowPk, BucketIdx>::new();
      let mut tx = empty_idx.txn();
      for i in 0..N {
        tx.insert(mk(std::vec![i, 0], i)).unwrap();
        tx.insert(mk(std::vec![i, 1], i)).unwrap();
      }
      assert_eq!(
        tx.remove_where(|r| r.grp_u32[0] > 0),
        ((N - 1) as usize) * 2
      );
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert_eq!(dirty.primary.len(), 2);
          assert!(dirty.cleanup.deferred_roots.len() <= 1);
          assert_eq!(dirty.indexes.0.roots.deferred_len(), 0);
          assert_eq!(dirty.indexes.1.roots.deferred_len(), 0);
          assert_eq!(dirty.indexes.2.roots.deferred_len(), 1);
          assert_eq!(dirty.indexes.3.roots.deferred_len(), 1);
        }
        _ => panic!("expected dirty indexed table transaction"),
      }
    }

    // 4. Overlapping prefix deletions (`remove([i, 0])` then `remove_prefix([i])` and
    //    `remove_where` shortened prefixes) keep retained roots at 0 for both committed and
    //    private pairs, including 3-row committed prefixes.
    {
      // Committed 2-row prefixes (index-free and indexed).
      for is_indexed in [false, true] {
        if is_indexed {
          let mut tx = indexed.txn();
          for i in 0..N {
            assert!(tx.remove([i, 0].as_slice()).is_some());
            assert_eq!(tx.remove_prefix([i].as_slice()), 1);
          }
          match tx.inner.as_ref() {
            Some(TxnInner::Dirty(dirty)) => {
              assert!(dirty.primary.is_empty());
              assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
            }
            _ => panic!("expected dirty indexed table transaction"),
          }
          let committed = tx.commit();
          assert!(committed.is_empty());
          assert!(committed.indexes().0.is_empty());
          assert!(committed.indexes().1.is_empty());
          assert!(committed.indexes().2.is_empty());
          assert!(committed.indexes().3.is_empty());
        } else {
          let mut pair_plain = Table::<std::sync::Arc<Row>, RowPk>::new();
          {
            let mut tx = pair_plain.txn();
            for i in 0..N {
              tx.insert(mk(std::vec![i, 0], i)).unwrap();
              tx.insert(mk(std::vec![i, 1], i)).unwrap();
            }
            pair_plain = tx.commit();
          }
          let mut tx = pair_plain.txn();
          for i in 0..N {
            assert!(tx.remove([i, 0].as_slice()).is_some());
            assert_eq!(tx.remove_prefix([i].as_slice()), 1);
          }
          match tx.inner.as_ref() {
            Some(TxnInner::Dirty(dirty)) => {
              assert!(dirty.primary.is_empty());
              assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
            }
            _ => panic!("expected dirty table transaction"),
          }
        }
      }

      // Committed 3-row prefixes: remove `[i, 0]` then `remove_prefix([i])` removes `[i, 1..=2]`
      // with 0 new retained roots and leaves secondary indexes empty.
      let mut three =
        Table::<std::sync::Arc<Row>, RowPk, SecondaryIndex<std::sync::Arc<Row>, GrpU32>>::new();
      {
        let mut tx = three.txn();
        for i in 0..N {
          tx.insert(mk(std::vec![i, 0], i)).unwrap();
          tx.insert(mk(std::vec![i, 1], i)).unwrap();
          tx.insert(mk(std::vec![i, 2], i)).unwrap();
        }
        three = tx.commit();
      }
      {
        let mut tx = three.txn();
        for i in 0..N {
          assert!(tx.remove([i, 0].as_slice()).is_some());
          assert_eq!(tx.remove_prefix([i].as_slice()), 2);
        }
        match tx.inner.as_ref() {
          Some(TxnInner::Dirty(dirty)) => {
            assert!(dirty.primary.is_empty());
            assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
          }
          _ => panic!("expected dirty 3-row indexed table transaction"),
        }
        let done = tx.commit();
        assert!(done.is_empty());
        assert!(done.indexes().is_empty());
      }

      // Private uncommitted `[i, 0]` / `[i, 1]`: `remove([i, 0])` then `remove_prefix([i])`
      // resolves the sole descendant `[i, 1]` without retaining redundant roots.
      {
        let empty_idx = Table::<std::sync::Arc<Row>, RowPk, BucketIdx>::new();
        let mut tx = empty_idx.txn();
        for i in 0..N {
          tx.insert(mk(std::vec![i, 0], i)).unwrap();
          tx.insert(mk(std::vec![i, 1], i)).unwrap();
        }
        for i in 0..N {
          assert!(tx.remove([i, 0].as_slice()).is_some());
          assert_eq!(tx.remove_prefix([i].as_slice()), 1);
        }
        match tx.inner.as_ref() {
          Some(TxnInner::Dirty(dirty)) => {
            assert!(dirty.primary.is_empty());
            assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
          }
          _ => panic!("expected dirty private indexed table transaction"),
        }
        let done = tx.commit();
        assert!(done.is_empty());
        assert!(done.indexes().0.is_empty());
      }

      // `remove_where` shortened prefixes after removing `[i, 0]` (both committed and private).
      for is_private in [false, true] {
        let mut tbl =
          Table::<std::sync::Arc<Row>, RowPk, SecondaryIndex<std::sync::Arc<Row>, GrpU32>>::new();
        let mut tx = if is_private {
          let mut tx = tbl.txn();
          for i in 0..N {
            tx.insert(mk(std::vec![i, 0], i)).unwrap();
            tx.insert(mk(std::vec![i, 1], i)).unwrap();
          }
          tx.insert(mk(std::vec![N + 10, 0], N + 10)).unwrap();
          tx
        } else {
          {
            let mut tx = tbl.txn();
            for i in 0..N {
              tx.insert(mk(std::vec![i, 0], i)).unwrap();
              tx.insert(mk(std::vec![i, 1], i)).unwrap();
            }
            tx.insert(mk(std::vec![N + 10, 0], N + 10)).unwrap();
            tbl = tx.commit();
          }
          tbl.txn()
        };
        for i in 0..N {
          assert!(tx.remove([i, 0].as_slice()).is_some());
        }
        assert_eq!(tx.remove_where(|r| r.pk[0] < N), N as usize);
        match tx.inner.as_ref() {
          Some(TxnInner::Dirty(dirty)) => {
            assert_eq!(dirty.primary.len(), 1);
            assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
          }
          _ => panic!("expected dirty remove_where table transaction"),
        }
        let done = tx.commit();
        assert_eq!(done.len(), 1);
        assert_eq!(done.indexes().len(), 1);
      }
    }

    // 5. Clearing private drop-free indexed tries detaches and retains old primary and index
    //    roots for post-unlock teardown, while preserving the drop-free index-free fast path.
    #[derive(Clone, Copy, Debug)]
    struct CopyRow {
      id: u64,
      grp: u64,
    }
    impl cheap_clone::CheapClone for CopyRow {}

    struct CopyPk;
    impl PrimaryKey<CopyRow> for CopyPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &CopyRow) -> Self::Ref<'_> {
        &row.id
      }
    }
    struct CopyUniq;
    impl KeyExtractor<CopyRow> for CopyUniq {
      const NAME: &'static str = "copy.uniq";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &CopyRow) -> Option<Self::Ref<'_>> {
        Some(&row.id)
      }
    }
    struct CopySec;
    impl KeyExtractor<CopyRow> for CopySec {
      const NAME: &'static str = "copy.sec";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &CopyRow) -> Option<Self::Ref<'_>> {
        Some(&row.grp)
      }
    }
    struct CopyMulti;
    impl MultiKeyExtractor<CopyRow> for CopyMulti {
      const NAME: &'static str = "copy.multi";
      type Key = u64;
      type Ref<'a> = &'a u64;
      type Iter<'a> = core::iter::Once<&'a u64>;
      fn extract(row: &CopyRow) -> Self::Iter<'_> {
        core::iter::once(&row.grp)
      }
    }
    type CopyIdx = (
      crate::UniqueIndex<CopyRow, CopyUniq>,
      SecondaryIndex<CopyRow, CopySec>,
      MultiIndex<CopyRow, CopyMulti>,
    );
    for use_remove_where_all in [false, true] {
      let tbl = Table::<CopyRow, CopyPk, CopyIdx>::new();
      let mut tx = tbl.txn();
      for i in 0..u64::from(N) {
        tx.insert(CopyRow { id: i, grp: i }).unwrap();
      }
      let removed = if use_remove_where_all {
        tx.remove_where(|_| true)
      } else {
        tx.clear()
      };
      assert_eq!(removed, N as usize);
      match tx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert_eq!(dirty.cleanup.deferred_roots.len(), 1);
          assert_eq!(dirty.indexes.0.roots.deferred_len(), 1);
          assert_eq!(dirty.indexes.1.roots.deferred_len(), 1);
          assert_eq!(dirty.indexes.2.roots.deferred_len(), 1);
        }
        _ => panic!("expected dirty copy indexed table transaction"),
      }
      let done = tx.commit();
      assert!(done.is_empty());
      assert!(done.indexes().0.is_empty());
      assert!(done.indexes().1.is_empty());
      assert!(done.indexes().2.is_empty());

      // Drop-free, index-free fast path stays direct without retaining roots.
      let plain = Table::<CopyRow, CopyPk>::new();
      let mut ptx = plain.txn();
      for i in 0..u64::from(N) {
        ptx.insert(CopyRow { id: i, grp: i }).unwrap();
      }
      let premoved = if use_remove_where_all {
        ptx.remove_where(|_| true)
      } else {
        ptx.clear()
      };
      assert_eq!(premoved, N as usize);
      match ptx.inner.as_ref() {
        Some(TxnInner::Dirty(dirty)) => {
          assert!(dirty.primary.is_empty());
          assert_eq!(dirty.cleanup.deferred_roots.len(), 0);
        }
        _ => panic!("expected dirty copy plain table transaction"),
      }
    }
  }
}
