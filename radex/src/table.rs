use core::{alloc::Allocator, marker::PhantomData};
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
  InsertError, PrimaryKey, QueryKey, RowIter, SchemaTable, TableIndex,
  key::{fill_owned_key, lcp_owned_to_key, lcp_slices, trim_scratch},
};

#[cold]
#[inline(never)]
const fn txn_invalidated() -> ! {
  panic!("table transaction was invalidated by an earlier panic during mutation")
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
pub(crate) struct CompactRemovalOps<C, A: Allocator> {
  entries: Vec<OpEntry, A>,
  data: Vec<C, A>,
}

impl<C: Clone, A: Allocator> CompactRemovalOps<C, A> {
  /// Reconstructs each planned operation into a single reusable key buffer and invokes
  /// `on_op(key, exact)` in ascending key order.
  pub(crate) fn for_each_op(&self, mut on_op: impl FnMut(&[C], bool)) {
    let mut key_buf = Vec::new_in(self.data.allocator());
    for entry in &self.entries {
      let suffix_len = entry.len - entry.shared_prefix;
      key_buf.truncate(entry.shared_prefix);
      key_buf.extend_from_slice(&self.data[entry.data_start..entry.data_start + suffix_len]);
      on_op(key_buf.as_slice(), entry.exact);
    }
  }
}

pub(crate) enum RemovalPlan<C, A: Allocator> {
  Empty,
  RemoveAll,
  Ops(CompactRemovalOps<C, A>),
}

struct RemovalPlanner<'a, Row, C, A: Allocator> {
  entries: Vec<OpEntry, A>,
  data: Vec<C, A>,
  tip: Vec<C, A>,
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

impl<'a, Row, C: Ord + Clone, A: Allocator> RemovalPlanner<'a, Row, C, A> {
  fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      entries: Vec::new_in(alloc.clone()),
      data: Vec::new_in(alloc.clone()),
      tip: Vec::new_in(alloc),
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

  fn finish(mut self) -> RemovalPlan<C, A> {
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

/// Plans compact, maximal-prefix deletions during a single ascending scan of a primary trie.
///
/// Online prefix collapsing merges wholly-selected subtrees (even when no row sits at the common
/// prefix, such as fixed-width integer or byte keys) as soon as their branch closes, and front-
/// coding avoids duplicating shared prefixes across retained entries. Selected ancestors with
/// surviving unselected descendants are marked for exact-key removal.
pub(crate) fn plan_removals<'a, Row: 'a, Pk: PrimaryKey<Row>, A: Allocator + Clone>(
  rows: impl Iterator<Item = &'a Row>,
  mut predicate: impl FnMut(&Row) -> bool,
  alloc: A,
) -> RemovalPlan<<Pk::Key as RadixKey>::Owned, A> {
  let mut planner = RemovalPlanner::new_in(alloc.clone());
  let mut key_buf = Vec::new_in(alloc);
  for row in rows {
    if predicate(row) {
      {
        let extracted = Pk::extract(row);
        fill_owned_key(&mut key_buf, &*extracted);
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
///   `Arc` allocation; heap-heavy rows can opt into `Arc<T>` or `Rc<T>`.
/// - `Pk`: [`PrimaryKey`] extractor identifying the table's unique primary key.
/// - `Idx`: secondary index container (defaults to `()`; no bound on the type declaration).
/// - `A`: [`Allocator`] backing the primary trie and transaction scratch buffers (defaults to
///   `Global`).
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = (), A: Allocator = Global> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row, A>,
  indexes: Idx,
  _marker: PhantomData<fn() -> Pk>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Table<Row, Pk, Idx, Global> {
  /// Creates an empty table with default-initialized secondary indexes using the global allocator.
  pub fn new() -> Self {
    Self::with_indexes(Idx::default())
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx> Table<Row, Pk, Idx, Global> {
  /// Creates an empty table with explicitly constructed secondary indexes using the global
  /// allocator.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn with_indexes(indexes: Idx) -> Self {
    Self::with_indexes_in(indexes, Global)
  }

  /// Creates an empty table with explicitly constructed secondary indexes using the global
  /// allocator.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn with_indexes(indexes: Idx) -> Self {
    Self::with_indexes_in(indexes, Global)
  }
}

impl<Row, Pk: PrimaryKey<Row>, A: Allocator> Table<Row, Pk, (), A> {
  /// Creates an empty table without secondary indexes backed by `alloc`.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self::with_indexes_in((), alloc)
  }

  /// Creates an empty table without secondary indexes backed by `alloc`.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    A: Clone,
  {
    Self::with_indexes_in((), alloc)
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx, A: Allocator> Table<Row, Pk, Idx, A> {
  /// Creates an empty table with explicitly constructed secondary indexes backed by `alloc`.
  #[cfg(not(feature = "watch"))]
  #[inline]
  pub const fn with_indexes_in(indexes: Idx, alloc: A) -> Self {
    Self {
      primary: Radix::new_in(alloc),
      indexes,
      _marker: PhantomData,
    }
  }

  /// Creates an empty table with explicitly constructed secondary indexes backed by `alloc`.
  #[cfg(feature = "watch")]
  #[inline]
  pub fn with_indexes_in(indexes: Idx, alloc: A) -> Self
  where
    A: Clone,
  {
    Self {
      primary: Radix::new_in(alloc),
      indexes,
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this table's primary trie.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.primary.allocator()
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
  pub const fn primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row, A> {
    &self.primary
  }

  /// Returns a shared reference to the table's typed secondary indexes.
  #[inline]
  pub const fn indexes(&self) -> &Idx {
    &self.indexes
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx, A: Allocator + Clone> Table<Row, Pk, Idx, A> {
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
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A> {
    RowIter::values(self.primary.values())
  }

  /// Iterates over every row in the table in descending primary-key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A> {
    RowIter::values_rev(self.primary.values_rev())
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::descendants(self.primary.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in descending primary-key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    RowIter::descendants_rev(self.primary.descendants_rev(q), self.primary.get(q))
  }

  /// Iterates over all rows whose primary key is `>= lower`, in ascending primary-key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>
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
  ) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range_rev(self.primary.seek_reverse_lower_bound(upper.as_query_key()))
  }

  /// Iterates over rows whose primary key starts with `prefix` and arms a prefix [`Watch`] against
  /// the same immutable snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn iter_prefix_watch<Q>(
    &self,
    prefix: &Q,
  ) -> Watched<RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>>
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
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator> Table<Row, Pk, Idx, A> {
  /// Fires watch notifications for the primary trie and every secondary index that changed
  /// between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  pub fn notify_changes_since(&self, old: &Self) {
    let hooks: &[fn(&Self, &Self)] = &[
      |cur, prev| cur.primary.notify_changes_since(&prev.primary),
      |cur, prev| cur.indexes.notify_changes_since(&prev.indexes),
    ];
    crate::__private::notify_fanout(self, old, hooks);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator + Clone>
  Table<Row, Pk, Idx, A>
{
  /// Opens a lazy write transaction against this table.
  ///
  /// Untouched tables stay clean and return their original `O(1)`-cloned [`Table`] on commit
  /// without allocating per-index transactions.
  #[inline]
  pub fn txn(&self) -> TableTxn<Row, Pk, Idx, A>
  where
    Idx: Clone,
  {
    TableTxn {
      inner: TxnInner::Clean(self.clone()),
      invalidated: false,
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> + Clone, A: Allocator + Clone> SchemaTable
  for Table<Row, Pk, Idx, A>
{
  type Txn = TableTxn<Row, Pk, Idx, A>;

  #[inline]
  fn begin_table(&self) -> Self::Txn {
    self.txn()
  }

  #[inline]
  fn commit_table(txn: Self::Txn) -> Self {
    txn.commit()
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_table_changes_since(&self, old: &Self) {
    self.notify_changes_since(old);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Clone, A: Allocator + Clone> Clone for Table<Row, Pk, Idx, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      primary: self.primary.clone(),
      indexes: self.indexes.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: CheapClone, A: Allocator + Clone> CheapClone
  for Table<Row, Pk, Idx, A>
{
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Default for Table<Row, Pk, Idx, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, Pk: PrimaryKey<Row>, Idx, A: Allocator + Clone> IntoIterator
  for &'a Table<Row, Pk, Idx, A>
{
  type Item = &'a Row;
  type IntoIter = RowIter<'a, <Pk::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

type DirtyParts<'a, Row, Pk, Idx, A> = (
  &'a mut RadixTxn<<<Pk as PrimaryKey<Row>>::Key as RadixKey>::Owned, Row, A>,
  &'a mut <Idx as TableIndex<Row, Pk>>::Txn,
  &'a mut Vec<<<Pk as PrimaryKey<Row>>::Key as RadixKey>::Owned, A>,
);

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator> {
  Clean(Table<Row, Pk, Idx, A>),
  Dirty {
    primary: RadixTxn<<Pk::Key as RadixKey>::Owned, Row, A>,
    #[cfg(feature = "watch")]
    base_primary: Radix<<Pk::Key as RadixKey>::Owned, Row, A>,
    indexes: Idx::Txn,
    pk_buf: Vec<<Pk::Key as RadixKey>::Owned, A>,
  },
}

/// Write transaction handle for a single [`Table`], lazily promoted on first mutation.
///
/// Untouched tables remain clean and return the original `O(1)`-cloned [`Table`] untouched on
/// [`commit`](Self::commit). Reads through [`get`](Self::get) observe staged uncommitted writes.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = (), A: Allocator = Global>
{
  inner: TxnInner<Row, Pk, Idx, A>,
  /// Set while mutating primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable.
  invalidated: bool,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator> TableTxn<Row, Pk, Idx, A> {
  /// Returns a reference to the allocator used by this transaction's primary trie.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => table.allocator(),
      TxnInner::Dirty { primary, .. } => primary.allocator(),
    }
  }

  /// Returns `true` if this table has been mutated in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(_) => false,
      TxnInner::Dirty { .. } => true,
    }
  }

  /// Returns the number of rows currently visible in this transaction.
  #[inline]
  pub const fn len(&self) -> usize {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => table.len(),
      TxnInner::Dirty { primary, .. } => primary.len(),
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
    match &self.inner {
      TxnInner::Clean(table) => table.get(pk),
      TxnInner::Dirty { primary, .. } => primary.get(pk.as_query_key()),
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
    match &self.inner {
      TxnInner::Clean(table) => table.primary.get_ancestor(q),
      TxnInner::Dirty { primary, .. } => primary.get_ancestor(q),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator + Clone>
  TableTxn<Row, Pk, Idx, A>
{
  /// Returns the row with the smallest primary key currently visible in this transaction.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => table.first(),
      TxnInner::Dirty { primary, .. } => primary.values().next(),
    }
  }

  /// Returns the row with the largest primary key currently visible in this transaction.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => table.last(),
      TxnInner::Dirty { primary, .. } => primary.values().last(),
    }
  }

  /// Iterates over every row currently visible in this transaction in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A> {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => RowIter::values(table.primary.values()),
      TxnInner::Dirty { primary, .. } => RowIter::values(primary.values()),
    }
  }

  /// Iterates over all rows currently visible in this transaction whose primary key starts with
  /// `prefix` (inclusive of exact matches), in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = prefix.as_query_key();
    match &self.inner {
      TxnInner::Clean(table) => RowIter::descendants(table.primary.descendants_inclusive(q)),
      TxnInner::Dirty { primary, .. } => RowIter::descendants(primary.descendants_inclusive(q)),
    }
  }

  fn ensure_dirty_mut(&mut self) -> DirtyParts<'_, Row, Pk, Idx, A> {
    if self.invalidated {
      txn_invalidated();
    }
    if let TxnInner::Clean(table) = &self.inner {
      let alloc = table.primary.allocator().clone();
      let primary = table.primary.txn();
      #[cfg(feature = "watch")]
      let base_primary = table.primary.clone();
      let indexes = table.indexes.begin();
      self.invalidated = true;
      self.inner = TxnInner::Dirty {
        primary,
        #[cfg(feature = "watch")]
        base_primary,
        indexes,
        pk_buf: Vec::new_in(alloc),
      };
    } else {
      self.invalidated = true;
    }
    match &mut self.inner {
      TxnInner::Dirty {
        primary,
        indexes,
        pk_buf,
        ..
      } => (primary, indexes, pk_buf),
      TxnInner::Clean(_) => unreachable!(),
    }
  }

  fn promote_clean_mut(
    &mut self,
    pk_buf: Vec<<Pk::Key as RadixKey>::Owned, A>,
    pending_indexes: Option<Idx::Txn>,
  ) -> DirtyParts<'_, Row, Pk, Idx, A> {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      TxnInner::Clean(table) => {
        let primary = table.primary.txn();
        #[cfg(feature = "watch")]
        let base_primary = table.primary.clone();
        let indexes = match pending_indexes {
          Some(indexes) => indexes,
          None => table.indexes.begin(),
        };
        self.invalidated = true;
        self.inner = TxnInner::Dirty {
          primary,
          #[cfg(feature = "watch")]
          base_primary,
          indexes,
          pk_buf,
        };
      }
      TxnInner::Dirty { .. } => unreachable!(),
    }
    match &mut self.inner {
      TxnInner::Dirty {
        primary,
        indexes,
        pk_buf,
        ..
      } => (primary, indexes, pk_buf),
      TxnInner::Clean(_) => unreachable!(),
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
    match &mut self.inner {
      TxnInner::Clean(table) => {
        if Idx::SUPPORTS_CLEAN_VALIDATION && !Idx::__NEEDS_PK_FOR_CLEAN_VALIDATION {
          let existing = {
            let pk = Pk::extract(&row);
            table.primary.get(&*pk)
          };
          let valid = match existing {
            Some(old) => table.indexes.validate_update_clean(&[], old, &row),
            None => table.indexes.validate_insert_clean(&[], &row),
          };
          if let Err(kind) = valid {
            return Err(InsertError::new(row, kind));
          }
          let mut pk_buf = Vec::new_in(table.primary.allocator().clone());
          {
            let pk = Pk::extract(&row);
            fill_owned_key(&mut pk_buf, &*pk);
          }
          let row_clone = row.cheap_clone();
          let (primary, indexes, pk_buf) = self.promote_clean_mut(pk_buf, None);
          let prev = primary.insert(pk_buf.as_slice(), row_clone);
          match &prev {
            Some(old) => Idx::apply_update(indexes, pk_buf.as_slice(), old, &row),
            None => Idx::apply_insert(indexes, pk_buf.as_slice(), &row),
          }
          drop(row);
          trim_scratch(pk_buf);
          self.invalidated = false;
          Ok(prev)
        } else {
          let mut pk_buf = Vec::new_in(table.primary.allocator().clone());
          {
            let pk = Pk::extract(&row);
            fill_owned_key(&mut pk_buf, &*pk);
          }
          let pending = if Idx::SUPPORTS_CLEAN_VALIDATION {
            match table.primary.get(pk_buf.as_slice()) {
              Some(old) => table.indexes.validate_update_clean(&pk_buf, old, &row),
              None => table.indexes.validate_insert_clean(&pk_buf, &row),
            }
            .map(|()| None)
          } else {
            let candidate = table.indexes.begin();
            match table.primary.get(pk_buf.as_slice()) {
              Some(old) => Idx::validate_update(&candidate, &pk_buf, old, &row),
              None => Idx::validate_insert(&candidate, &pk_buf, &row),
            }
            .map(|()| Some(candidate))
          };
          let pending = match pending {
            Ok(pending) => pending,
            Err(kind) => return Err(InsertError::new(row, kind)),
          };
          let row_clone = row.cheap_clone();
          let (primary, indexes, pk_buf) = self.promote_clean_mut(pk_buf, pending);
          let prev = primary.insert(pk_buf.as_slice(), row_clone);
          match &prev {
            Some(old) => Idx::apply_update(indexes, pk_buf.as_slice(), old, &row),
            None => Idx::apply_insert(indexes, pk_buf.as_slice(), &row),
          }
          drop(row);
          trim_scratch(pk_buf);
          self.invalidated = false;
          Ok(prev)
        }
      }
      TxnInner::Dirty {
        primary,
        indexes,
        pk_buf,
        ..
      } => {
        {
          let pk = Pk::extract(&row);
          fill_owned_key(pk_buf, &*pk);
        }
        let valid = match primary.get(pk_buf.as_slice()) {
          Some(old) => Idx::validate_update(indexes, pk_buf.as_slice(), old, &row),
          None => Idx::validate_insert(indexes, pk_buf.as_slice(), &row),
        };
        if let Err(kind) = valid {
          trim_scratch(pk_buf);
          return Err(InsertError::new(row, kind));
        }
        let row_clone = row.cheap_clone();
        self.invalidated = true;
        let prev = primary.insert(pk_buf.as_slice(), row_clone);
        match &prev {
          Some(old) => Idx::apply_update(indexes, pk_buf.as_slice(), old, &row),
          None => Idx::apply_insert(indexes, pk_buf.as_slice(), &row),
        }
        drop(row);
        trim_scratch(pk_buf);
        self.invalidated = false;
        Ok(prev)
      }
    }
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
    match &self.inner {
      TxnInner::Clean(table) => {
        table.primary.get(pk)?;
      }
      TxnInner::Dirty { primary, .. } => {
        primary.get(pk)?;
      }
    }
    let (primary, indexes, pk_buf) = self.ensure_dirty_mut();
    let old = primary.remove(pk);
    if Idx::NEEDS_PER_ROW_REMOVE
      && let Some(ref old_row) = old
    {
      {
        let extracted = Pk::extract(old_row);
        fill_owned_key(pk_buf, &*extracted);
      }
      Idx::remove(indexes, pk_buf.as_slice(), old_row);
      trim_scratch(pk_buf);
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
    match &self.inner {
      TxnInner::Clean(table) => {
        if table.primary.descendants_inclusive(q).next().is_none() {
          return 0;
        }
      }
      TxnInner::Dirty { primary, .. } => {
        if primary.descendants_inclusive(q).next().is_none() {
          return 0;
        }
      }
    }
    let (primary, indexes, pk_buf) = self.ensure_dirty_mut();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      primary.delete_prefix(q)
    } else {
      let removed = primary.drain_prefix(q);
      for old in &removed {
        {
          let extracted = Pk::extract(old);
          fill_owned_key(pk_buf, &*extracted);
        }
        Idx::remove(indexes, pk_buf.as_slice(), old);
      }
      trim_scratch(pk_buf);
      removed.len()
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
    let plan = match &self.inner {
      TxnInner::Clean(table) => {
        plan_removals::<Row, Pk, _>(table.primary.values(), predicate, table.allocator().clone())
      }
      TxnInner::Dirty { primary, .. } => {
        plan_removals::<Row, Pk, _>(primary.values(), predicate, primary.allocator().clone())
      }
    };
    match plan {
      RemovalPlan::Empty => 0,
      RemovalPlan::RemoveAll => self.clear(),
      RemovalPlan::Ops(ops) => {
        let (primary, indexes, pk_buf) = self.ensure_dirty_mut();
        let mut removed = 0;
        if !Idx::NEEDS_PER_ROW_REMOVE {
          ops.for_each_op(|key, exact| {
            if exact {
              if primary.delete_exact(key) {
                removed += 1;
              }
            } else {
              removed += primary.delete_prefix(key);
            }
          });
        } else {
          ops.for_each_op(|key, exact| {
            if exact {
              if let Some(old) = primary.remove(key) {
                Idx::remove(indexes, key, &old);
                removed += 1;
              }
            } else {
              let drained = primary.drain_prefix(key);
              for old in &drained {
                {
                  let extracted = Pk::extract(old);
                  fill_owned_key(pk_buf, &*extracted);
                }
                Idx::remove(indexes, pk_buf.as_slice(), old);
              }
              removed += drained.len();
            }
          });
          trim_scratch(pk_buf);
        }
        drop(ops);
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
    let (primary, indexes, pk_buf) = self.ensure_dirty_mut();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      let count = primary.len();
      primary.clear();
      count
    } else if Idx::__SUPPORTS_BULK_CLEAR {
      let count = primary.len();
      primary.clear();
      Idx::__clear(indexes);
      count
    } else {
      let empty: &[<Pk::Key as RadixKey>::Owned] = &[];
      let removed = primary.drain_prefix(empty);
      for old in &removed {
        {
          let extracted = Pk::extract(old);
          fill_owned_key(pk_buf, &*extracted);
        }
        Idx::remove(indexes, pk_buf.as_slice(), old);
      }
      trim_scratch(pk_buf);
      removed.len()
    };
    self.invalidated = false;
    removed_count
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx, A> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner {
      TxnInner::Clean(table) => table,
      TxnInner::Dirty {
        primary,
        #[cfg(feature = "watch")]
        base_primary,
        indexes,
        pk_buf: _,
      } => {
        #[cfg(feature = "watch")]
        let primary = if primary.is_empty() && base_primary.is_empty() {
          base_primary
        } else {
          primary.commit()
        };
        #[cfg(not(feature = "watch"))]
        let primary = primary.commit();
        Table {
          primary,
          indexes: Idx::commit(indexes),
          _marker: PhantomData,
        }
      }
    }
  }
}

impl<'a, Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator + Clone> IntoIterator
  for &'a TableTxn<Row, Pk, Idx, A>
{
  type Item = &'a Row;
  type IntoIter = RowIter<'a, <Pk::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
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

  fn collect_ops<C: Clone, A: Allocator>(plan: &RemovalPlan<C, A>) -> Vec<(Vec<C>, bool)> {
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
    let plan = plan_removals::<Vec<u8>, BytesPk, _>(rows.iter(), |k| k[0] == 1, Global);
    assert_eq!(collect_ops(&plan), std::vec![(std::vec![1u8], false)]);

    // Fixed-width u64 keys sharing 7 leading big-endian bytes coalesce into one 7-byte prefix.
    let u64_rows: [u64; 4] = [
      0x0000_0000_0000_0100,
      0x0000_0000_0000_0101,
      0x0000_0000_0000_01FF,
      0x0000_0000_0000_0200,
    ];
    let plan = plan_removals::<u64, U64Pk, _>(u64_rows.iter(), |&k| k < 0x200, Global);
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
    let mut planner = RemovalPlanner::<Vec<u8>, u8, Global>::new_in(Global);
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
    let mut alt_planner = RemovalPlanner::<Vec<u8>, u8, Global>::new_in(Global);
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
      let plan = plan_removals::<Vec<u8>, BytesPk, _>(
        keys.iter(),
        |k| {
          let idx = keys.iter().position(|x| x == k).unwrap();
          (mask & (1usize << idx)) != 0
        },
        Global,
      );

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
