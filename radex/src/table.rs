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
  data: Vec<C>,
}

impl<C: Clone> CompactRemovalOps<C> {
  /// Reconstructs each planned operation into a single reusable key buffer and invokes
  /// `on_op(key, exact)` in ascending key order.
  pub(crate) fn for_each_op(&self, mut on_op: impl FnMut(&[C], bool)) {
    let mut key_buf = Vec::new();
    for entry in &self.entries {
      let suffix_len = entry.len - entry.shared_prefix;
      key_buf.truncate(entry.shared_prefix);
      key_buf.extend_from_slice(&self.data[entry.data_start..entry.data_start + suffix_len]);
      on_op(key_buf.as_slice(), entry.exact);
    }
  }
}

pub(crate) enum RemovalPlan<C> {
  Empty,
  RemoveAll,
  Ops(CompactRemovalOps<C>),
}

struct RemovalPlanner<'a, Row, C> {
  entries: Vec<OpEntry>,
  data: Vec<C>,
  tip: Vec<C>,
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
      data: Vec::new(),
      tip: Vec::new(),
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
      return RemovalPlan::Empty;
    }
    if !self.has_kept {
      return RemovalPlan::RemoveAll;
    }
    if self.entries.len() > self.finalized_ops {
      debug_assert!(self.left_guard >= 1);
      self.collapse_tail(self.left_guard);
    }
    RemovalPlan::Ops(CompactRemovalOps {
      entries: self.entries,
      data: self.data,
    })
  }
}

/// Plans compact, maximal-prefix deletions during a single ascending scan of an index-free primary
/// trie.
///
/// Online prefix collapsing merges wholly-selected subtrees (even when no row sits at the common
/// prefix, such as fixed-width integer or byte keys) as soon as their branch closes, and front-
/// coding avoids duplicating shared prefixes across retained entries. Selected ancestors with
/// surviving unselected descendants are marked for exact-key removal.
pub(crate) fn plan_index_free_removals<'a, Row: 'a, Pk: PrimaryKey<Row>>(
  rows: impl Iterator<Item = &'a Row>,
  mut predicate: impl FnMut(&Row) -> bool,
) -> RemovalPlan<<Pk::Key as RadixKey>::Owned> {
  let mut planner = RemovalPlanner::new();
  let mut key_buf = Vec::new();
  for row in rows {
    if predicate(row) {
      key_buf.clear();
      {
        let extracted = Pk::extract(row);
        key_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      planner.on_selected::<Pk>(&key_buf);
    } else {
      planner.on_kept::<Pk>(row);
    }
  }
  planner.finish()
}

/// A strongly typed, immutable, `O(1)`-clone in-memory table backed by persistent `iradix` tries.
///
/// - `Row`: stored row type. `Copy` and `CheapClone` structs are stored inline with zero forced
///   `Arc` allocation; heap-heavy rows can opt into `Arc<T>`, `Rc<T>`, or `triomphe::Arc<T>`.
/// - `Pk`: [`PrimaryKey`] extractor identifying the table's unique primary key.
/// - `Idx`: secondary index container (defaults to `()`; no bound on the type declaration).
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = ()> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
  indexes: Idx,
  _marker: PhantomData<fn() -> Pk>,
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
      primary: Radix::new(),
      indexes,
      _marker: PhantomData,
    }
  }

  /// Returns the number of rows stored in this table.
  #[inline]
  pub const fn len(&self) -> usize {
    self.primary.len()
  }

  /// Returns `true` if the table contains no rows.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.primary.is_empty()
  }

  /// Looks up a row by its primary key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, pk: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary.get(pk.as_query_key())
  }

  /// Returns the row with the smallest primary key, or `None` if the table is empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.primary.minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest primary key, or `None` if the table is empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.primary.maximum().map(|(_, row)| row)
  }

  /// Iterates over every row in the table in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.primary.values())
  }

  /// Iterates over every row in the table in descending primary-key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.primary.values_rev())
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::descendants(self.primary.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in descending primary-key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    RowIter::descendants_rev(self.primary.descendants_rev(q), self.primary.get(q))
  }

  /// Iterates over all rows whose primary key is `>= lower`, in ascending primary-key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range(self.primary.seek_lower_bound(lower.as_query_key()))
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
    RowIter::range_rev(self.primary.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Returns the row whose primary key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary.get_ancestor(key.as_query_key())
  }

  /// Arms a [`Watch`] on `pk` using any compatible [`QueryKey`].
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch<Q>(&self, pk: &Q) -> Watch
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary.watch(pk.as_query_key())
  }

  /// Looks up `pk` and arms a [`Watch`] against the same immutable snapshot in one call.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn get_watch<Q>(&self, pk: &Q) -> Watched<Option<&Row>>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let (value, watch) = self.primary.get_watch(pk.as_query_key());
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
    self.primary.watch_prefix(prefix.as_query_key())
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
    let watch = self.primary.watch_prefix(q);
    Watched::new(
      RowIter::descendants(self.primary.descendants_inclusive(q)),
      watch,
    )
  }

  /// Arms a [`Watch`] that fires when any row in this table is inserted, updated, or removed.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn watch_all(&self) -> Watch {
    let empty: &[<Pk::Key as RadixKey>::Owned] = &[];
    self.primary.watch_prefix(empty)
  }

  /// Returns a shared reference to the underlying primary-key radix trie.
  #[inline]
  pub fn primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    &self.primary
  }

  /// Returns a shared reference to the table's typed secondary indexes.
  #[inline]
  pub fn indexes(&self) -> &Idx {
    &self.indexes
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
      invalidated: false,
    }
  }

  /// Fires watch notifications for the primary trie and every secondary index that changed
  /// between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  pub fn notify_changes_since(&self, old: &Self) {
    self.primary.notify_changes_since(&old.primary);
    self.indexes.notify_changes_since(&old.indexes);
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
      primary: self.primary.clone(),
      indexes: self.indexes.clone(),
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

/// Retained pre-deletion trie snapshots and displaced rows kept alive until transaction teardown
/// or after writer-lock release on commit.
struct DeferredCleanup<C, Row> {
  #[cfg(feature = "watch")]
  base_primary: Option<Radix<C, Row>>,
  /// Single displaced/removed row held inline during fallible secondary-index maintenance so
  /// normal updates and point removals avoid heap allocation.
  pending_row: Option<Row>,
  deferred_roots: Vec<Radix<C, Row>>,
  deferred_rows: Vec<Row>,
}

impl<C, Row> DeferredCleanup<C, Row> {
  #[inline]
  fn from_primary(primary: &Radix<C, Row>) -> Self {
    #[cfg(not(feature = "watch"))]
    let _ = primary;
    Self {
      #[cfg(feature = "watch")]
      base_primary: Some(primary.clone()),
      pending_row: None,
      deferred_roots: Vec::new(),
      deferred_rows: Vec::new(),
    }
  }

  #[cfg(feature = "std")]
  #[inline]
  fn is_empty(&self) -> bool {
    #[cfg(feature = "watch")]
    if self.base_primary.is_some() {
      return false;
    }
    self.pending_row.is_none() && self.deferred_rows.is_empty() && self.deferred_roots.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_non_empty(&mut self) {
    let mut first_panic = None;
    if let Some(row) = self.pending_row.take() {
      crate::catch_first_panic(&mut first_panic, || drop(row));
    }
    while let Some(row) = self.deferred_rows.pop() {
      crate::catch_first_panic(&mut first_panic, || drop(row));
    }
    while let Some(root) = self.deferred_roots.pop() {
      crate::catch_first_panic(&mut first_panic, || drop(root));
    }
    #[cfg(feature = "watch")]
    if let Some(base_primary) = self.base_primary.take() {
      crate::catch_first_panic(&mut first_panic, || drop(base_primary));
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
impl<C, Row> Drop for DeferredCleanup<C, Row> {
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
  cleanup: DeferredCleanup<<Pk::Key as RadixKey>::Owned, Row>,
}

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  Clean(Table<Row, Pk, Idx>),
  Dirty(DirtyState<Row, Pk, Idx>),
  Committed {
    #[cfg(feature = "watch")]
    _dropped_primary: Option<RadixTxn<<Pk::Key as RadixKey>::Owned, Row>>,
    _committed: Table<Row, Pk, Idx>,
    _indexes: Option<Idx::Txn>,
    _cleanup: Option<DeferredCleanup<<Pk::Key as RadixKey>::Owned, Row>>,
  },
}

/// Write transaction handle for a single [`Table`], lazily promoted on first mutation.
///
/// Untouched tables remain clean and return the original `O(1)`-cloned [`Table`] untouched on
/// [`commit`](Self::commit). Reads through [`get`](Self::get) observe staged uncommitted writes.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = ()> {
  inner: Option<TxnInner<Row, Pk, Idx>>,
  /// Set while mutating primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable without moving or dropping previously staged rows while the
  /// outer writer lock is still held.
  invalidated: bool,
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_txn_inner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>>(
  inner: TxnInner<Row, Pk, Idx>,
) {
  let mut first_panic = None;
  match inner {
    TxnInner::Clean(table) => {
      crate::catch_first_panic(&mut first_panic, || drop(table));
    }
    TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup,
    }) => {
      crate::catch_first_panic(&mut first_panic, || drop(primary));
      crate::catch_first_panic(&mut first_panic, || drop(indexes));
      crate::catch_first_panic(&mut first_panic, || drop(cleanup));
    }
    TxnInner::Committed {
      #[cfg(feature = "watch")]
      _dropped_primary,
      _committed,
      _indexes,
      _cleanup,
    } => {
      // Drop `_dropped_primary` before `_cleanup` so any retained `base` root stays referenced by
      // `_cleanup` and all row destructors run through `_cleanup`.
      #[cfg(feature = "watch")]
      crate::catch_first_panic(&mut first_panic, || drop(_dropped_primary));
      crate::catch_first_panic(&mut first_panic, || drop(_committed));
      crate::catch_first_panic(&mut first_panic, || drop(_indexes));
      crate::catch_first_panic(&mut first_panic, || drop(_cleanup));
    }
  }
  if let Some(payload) = first_panic {
    if std::thread::panicking() {
      crate::drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> Drop for TableTxn<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    if let Some(inner) = self.inner.take() {
      drop_txn_inner(inner);
    }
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
      Some(TxnInner::Clean(table)) => RowIter::values(table.primary.values()),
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
      Some(TxnInner::Clean(table)) => RowIter::descendants(table.primary.descendants_inclusive(q)),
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
      Some(TxnInner::Clean(table)) => table.primary.get_ancestor(q),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.get_ancestor(q),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  fn ensure_dirty_mut(&mut self) -> &mut DirtyState<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    if let Some(TxnInner::Clean(table)) = &self.inner {
      let primary = table.primary.txn();
      let indexes = table.indexes.begin();
      let cleanup = DeferredCleanup::from_primary(&table.primary);
      self.inner = Some(TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup,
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

  fn ensure_dirty_with_indexes_mut(&mut self, indexes: Idx::Txn) -> &mut DirtyState<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      Some(TxnInner::Clean(table)) => {
        let primary = table.primary.txn();
        let cleanup = DeferredCleanup::from_primary(&table.primary);
        self.inner = Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup,
        }));
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
      Some(TxnInner::Dirty(_)) => unreachable!(),
    }
    self.invalidated = true;
    match self.inner.as_mut() {
      Some(TxnInner::Dirty(dirty)) => dirty,
      Some(TxnInner::Clean(_) | TxnInner::Committed { .. }) | None => unreachable!(),
    }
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
    if self.invalidated {
      txn_invalidated();
    }
    let pk_owned: Vec<<Pk::Key as RadixKey>::Owned> = {
      let pk = Pk::extract(&row);
      pk.components().map(Pk::Key::to_owned).collect()
    };
    let validation = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        if Idx::SUPPORTS_CLEAN_VALIDATION {
          match table.primary.get(pk_owned.as_slice()) {
            Some(old) => table
              .indexes
              .validate_update_clean(&pk_owned, old, &row)
              .map(|()| (None, true)),
            None => table
              .indexes
              .validate_insert_clean(&pk_owned, &row)
              .map(|()| (None, false)),
          }
        } else {
          let candidate = table.indexes.begin();
          match table.primary.get(pk_owned.as_slice()) {
            Some(old) => Idx::validate_update(&candidate, &pk_owned, old, &row)
              .map(|()| (Some(candidate), true)),
            None => {
              Idx::validate_insert(&candidate, &pk_owned, &row).map(|()| (Some(candidate), false))
            }
          }
        }
      }
      Some(TxnInner::Dirty(dirty)) => match dirty.primary.get(pk_owned.as_slice()) {
        Some(old) => {
          Idx::validate_update(&dirty.indexes, &pk_owned, old, &row).map(|()| (None, true))
        }
        None => Idx::validate_insert(&dirty.indexes, &pk_owned, &row).map(|()| (None, false)),
      },
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };
    let (pending_indexes, is_update) = match validation {
      Ok(res) => res,
      Err(kind) => return Err(InsertError::new(row, kind)),
    };

    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = match pending_indexes {
      Some(indexes_txn) => self.ensure_dirty_with_indexes_mut(indexes_txn),
      None => self.ensure_dirty_mut(),
    };
    let new_ref = cleanup.pending_row.insert(row);
    if is_update {
      let old_ref = primary
        .get(pk_owned.as_slice())
        .expect("validated existing row present");
      Idx::apply_update(indexes, &pk_owned, old_ref, new_ref);
    } else {
      Idx::apply_insert(indexes, &pk_owned, new_ref);
    }
    let row = cleanup.pending_row.take().expect("pending inserted row");
    let displaced = primary.insert(pk_owned.as_slice(), row);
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
        table.primary.get(pk)?;
      }
      Some(TxnInner::Dirty(dirty)) => {
        dirty.primary.get(pk)?;
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let old = primary.remove(pk);
    if Idx::NEEDS_PER_ROW_REMOVE
      && let Some(old_row) = old
    {
      let old_ref = cleanup.pending_row.insert(old_row);
      let old_pk: Vec<<Pk::Key as RadixKey>::Owned> = {
        let extracted = Pk::extract(old_ref);
        extracted.components().map(Pk::Key::to_owned).collect()
      };
      Idx::remove(indexes, &old_pk, old_ref);
      let removed = cleanup.pending_row.take();
      self.invalidated = false;
      return removed;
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
        if table.primary.descendants_inclusive(q).next().is_none() {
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
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      if core::mem::needs_drop::<Row>() {
        #[cfg(feature = "watch")]
        let placeholder = cleanup
          .base_primary
          .as_ref()
          .expect("base primary snapshot present")
          .txn();
        #[cfg(not(feature = "watch"))]
        let placeholder = Radix::new().txn();
        let snap = core::mem::replace(primary, placeholder).commit();
        *primary = snap.txn();
        cleanup.deferred_roots.push(snap);
      }
      primary.delete_prefix(q)
    } else {
      #[cfg(feature = "watch")]
      let placeholder = cleanup
        .base_primary
        .as_ref()
        .expect("base primary snapshot present")
        .txn();
      #[cfg(not(feature = "watch"))]
      let placeholder = Radix::new().txn();
      let snap = core::mem::replace(primary, placeholder).commit();
      *primary = snap.txn();
      let mut pk_buf = Vec::new();
      if core::mem::needs_drop::<Row>() {
        cleanup.deferred_roots.push(snap);
        let snap_ref = cleanup
          .deferred_roots
          .last()
          .expect("just pushed pre-prefix snapshot");
        for old in snap_ref.descendants_inclusive(q) {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      } else {
        for old in snap.descendants_inclusive(q) {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      }
      primary.delete_prefix(q)
    };
    self.invalidated = false;
    removed_count
  }

  /// Removes every row matching `predicate` from the primary and all secondary indexes, returning
  /// the number of rows removed.
  ///
  /// Keeps a clean table clean if no rows match `predicate`.
  pub fn remove_where(&mut self, mut predicate: impl FnMut(&Row) -> bool) -> usize
  where
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    if !Idx::NEEDS_PER_ROW_REMOVE {
      let plan = match self.inner.as_ref() {
        Some(TxnInner::Clean(table)) => {
          plan_index_free_removals::<Row, Pk>(table.primary.values(), predicate)
        }
        Some(TxnInner::Dirty(dirty)) => {
          plan_index_free_removals::<Row, Pk>(dirty.primary.values(), predicate)
        }
        Some(TxnInner::Committed { .. }) | None => txn_committed(),
      };
      return match plan {
        RemovalPlan::Empty => 0,
        RemovalPlan::RemoveAll => {
          let DirtyState {
            primary, cleanup, ..
          } = self.ensure_dirty_mut();
          let count = primary.len();
          if core::mem::needs_drop::<Row>() {
            #[cfg(feature = "watch")]
            let fresh = cleanup
              .base_primary
              .as_ref()
              .expect("base primary snapshot present")
              .txn();
            #[cfg(not(feature = "watch"))]
            let fresh = Radix::new().txn();
            let old_snap = core::mem::replace(primary, fresh).commit();
            cleanup.deferred_roots.push(old_snap);
          }
          primary.clear();
          self.invalidated = false;
          count
        }
        RemovalPlan::Ops(ops) => {
          let DirtyState {
            primary, cleanup, ..
          } = self.ensure_dirty_mut();
          if core::mem::needs_drop::<Row>() {
            #[cfg(feature = "watch")]
            let placeholder = cleanup
              .base_primary
              .as_ref()
              .expect("base primary snapshot present")
              .txn();
            #[cfg(not(feature = "watch"))]
            let placeholder = Radix::new().txn();
            let snap = core::mem::replace(primary, placeholder).commit();
            *primary = snap.txn();
            cleanup.deferred_roots.push(snap);
          }
          let mut removed = 0;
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
          self.invalidated = false;
          removed
        }
      };
    }

    let keys_to_remove: Vec<Vec<<Pk::Key as RadixKey>::Owned>> = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table
        .primary
        .values()
        .filter(|row| predicate(row))
        .map(|row| {
          let extracted = Pk::extract(row);
          extracted.components().map(Pk::Key::to_owned).collect()
        })
        .collect(),
      Some(TxnInner::Dirty(dirty)) => dirty
        .primary
        .values()
        .filter(|row| predicate(row))
        .map(|row| {
          let extracted = Pk::extract(row);
          extracted.components().map(Pk::Key::to_owned).collect()
        })
        .collect(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };
    if keys_to_remove.is_empty() {
      return 0;
    }
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let mut pk_buf = Vec::new();
    let mut removed = 0;
    for pk in &keys_to_remove {
      if let Some(old) = primary.remove(pk.as_slice()) {
        if core::mem::needs_drop::<Row>() {
          cleanup.deferred_rows.push(old);
          let old_ref = cleanup
            .deferred_rows
            .last()
            .expect("just pushed removed row");
          pk_buf.clear();
          {
            let extracted = Pk::extract(old_ref);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old_ref);
        } else {
          pk_buf.clear();
          {
            let extracted = Pk::extract(&old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, &old);
        }
        removed += 1;
      }
    }
    self.invalidated = false;
    removed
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
    if !Idx::NEEDS_PER_ROW_REMOVE && !core::mem::needs_drop::<Row>() {
      let removed_count = primary.len();
      primary.clear();
      self.invalidated = false;
      return removed_count;
    }
    #[cfg(feature = "watch")]
    let fresh = cleanup
      .base_primary
      .as_ref()
      .expect("base primary snapshot present")
      .txn();
    #[cfg(not(feature = "watch"))]
    let fresh = Radix::new().txn();
    let old_snap = core::mem::replace(primary, fresh).commit();
    primary.clear();
    let removed_count = old_snap.len();
    if core::mem::needs_drop::<Row>() {
      cleanup.deferred_roots.push(old_snap);
      if Idx::NEEDS_PER_ROW_REMOVE {
        let old_snap_ref = cleanup
          .deferred_roots
          .last()
          .expect("just pushed pre-clear snapshot");
        let mut pk_buf = Vec::new();
        for old in old_snap_ref.values() {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      }
    } else if Idx::NEEDS_PER_ROW_REMOVE {
      let mut pk_buf = Vec::new();
      for old in old_snap.values() {
        pk_buf.clear();
        {
          let extracted = Pk::extract(old);
          pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(indexes, &pk_buf, old);
      }
    }
    self.invalidated = false;
    removed_count
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(mut self) -> Table<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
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
          if primary.is_empty() && cleanup.base_primary.as_ref().is_some_and(Radix::is_empty) {
            (
              cleanup
                .base_primary
                .as_ref()
                .expect("base primary snapshot present")
                .clone(),
              Some(primary),
            )
          } else {
            (primary.commit(), None)
          };
        #[cfg(not(feature = "watch"))]
        let committed_primary = primary.commit();
        let committed = Table {
          primary: committed_primary,
          indexes: committed_indexes,
          _marker: PhantomData,
        };
        let _cleanup = cleanup;
        let _indexes = indexes;
        #[cfg(feature = "watch")]
        let _dropped_primary = dropped_primary;
        self.invalidated = false;
        committed
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  #[inline]
  pub(crate) fn commit_in_place(&mut self) -> Table<Row, Pk, Idx>
  where
    Idx: Clone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        self.invalidated = true;
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
        self.inner = Some(TxnInner::Committed {
          #[cfg(feature = "watch")]
          _dropped_primary: None,
          _committed: table,
          _indexes: None,
          _cleanup: None,
        });
        let Some(TxnInner::Committed { _committed, .. }) = self.inner.as_ref() else {
          unreachable!()
        };
        let committed = _committed.clone();
        self.invalidated = false;
        committed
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
          if primary.is_empty() && cleanup.base_primary.as_ref().is_some_and(Radix::is_empty) {
            // Net None -> None transition: carry `base_primary`'s exact empty-epoch watch slot
            // regardless of intermediate snapshot swaps during bulk deletions.
            (
              cleanup
                .base_primary
                .as_ref()
                .expect("base primary snapshot present")
                .clone(),
              Some(primary),
            )
          } else {
            (primary.commit(), None)
          };
        #[cfg(not(feature = "watch"))]
        let committed_primary = primary.commit();
        let committed = Table {
          primary: committed_primary,
          indexes: committed_indexes,
          _marker: PhantomData,
        };
        self.inner = Some(TxnInner::Committed {
          #[cfg(feature = "watch")]
          _dropped_primary: dropped_primary,
          _committed: committed,
          _indexes: Some(indexes),
          _cleanup: Some(cleanup),
        });
        let Some(TxnInner::Committed { _committed, .. }) = self.inner.as_ref() else {
          unreachable!()
        };
        let returned = _committed.clone();
        self.invalidated = false;
        returned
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
}
