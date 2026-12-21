use core::marker::PhantomData;
use std::vec::Vec;

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::RowIter;
use crate::{
  InsertError, PrimaryKey, QueryKey, SchemaTable, TableIndex,
  table::{RemovalPlan, plan_index_free_removals, txn_committed, txn_invalidated},
};

/// Single-threaded (`Rc`-backed), strongly typed, immutable, `O(1)`-clone in-memory table built on
/// `iradix::unsync::Radix` with zero atomic reference-count overhead.
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = ()> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
  indexes: Idx,
  _marker: PhantomData<fn() -> Pk>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Table<Row, Pk, Idx> {
  /// Creates an empty single-threaded table with default-initialized secondary indexes.
  pub fn new() -> Self {
    Self::with_indexes(Idx::default())
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx> Table<Row, Pk, Idx> {
  /// Creates an empty single-threaded table with explicitly constructed secondary indexes.
  pub const fn with_indexes(indexes: Idx) -> Self {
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
  /// Opens a lazy single-threaded write transaction against this table.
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

  /// Fires watch notifications for any watch-capable secondary indexes that changed between
  /// `old` and `self`.
  ///
  /// The `Rc`-backed primary trie is watch-less, while `Idx` may contain watch-capable indexes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn notify_changes_since(&self, old: &Self) {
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

struct DeferredCleanup<C, Row> {
  pending_row: Option<Row>,
  deferred_roots: Vec<Radix<C, Row>>,
  deferred_rows: Vec<Row>,
}

impl<C, Row> DeferredCleanup<C, Row> {
  #[inline]
  const fn new() -> Self {
    Self {
      pending_row: None,
      deferred_roots: Vec::new(),
      deferred_rows: Vec::new(),
    }
  }

  #[cfg(feature = "std")]
  #[inline]
  fn is_empty(&self) -> bool {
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
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
  indexes: Idx::Txn,
  cleanup: DeferredCleanup<<Pk::Key as RadixKey>::Owned, Row>,
}

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  Clean(Table<Row, Pk, Idx>),
  Dirty(DirtyState<Row, Pk, Idx>),
  Committed {
    _committed: Table<Row, Pk, Idx>,
    _indexes: Option<Idx::Txn>,
    _cleanup: Option<DeferredCleanup<<Pk::Key as RadixKey>::Owned, Row>>,
  },
}

/// Write transaction handle for an [`unsync::Table`](Table), lazily promoted on first mutation.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = ()> {
  inner: Option<TxnInner<Row, Pk, Idx>>,
  /// Set while mutating primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable without moving or dropping previously staged rows eagerly.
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
      _committed,
      _indexes,
      _cleanup,
    } => {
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
      Some(TxnInner::Dirty(dirty)) => dirty.primary.minimum().map(|(_, row)| row),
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
      let primary = table.primary.clone();
      let indexes = table.indexes.begin();
      self.inner = Some(TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup: DeferredCleanup::new(),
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
        let primary = table.primary.clone();
        self.inner = Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup: DeferredCleanup::new(),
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
        cleanup.deferred_roots.push(primary.clone());
      }
      primary.delete_prefix(q)
    } else {
      let snap = primary.clone();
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
          let old_snap = core::mem::replace(primary, Radix::new());
          if core::mem::needs_drop::<Row>() {
            cleanup.deferred_roots.push(old_snap);
          }
          self.invalidated = false;
          count
        }
        RemovalPlan::Ops(ops) => {
          let DirtyState {
            primary, cleanup, ..
          } = self.ensure_dirty_mut();
          if core::mem::needs_drop::<Row>() {
            cleanup.deferred_roots.push(primary.clone());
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
    let old_snap = core::mem::replace(primary, Radix::new());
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
        let committed = Table {
          primary,
          indexes: committed_indexes,
          _marker: PhantomData,
        };
        let _cleanup = cleanup;
        let _indexes = indexes;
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
        let committed = Table {
          primary,
          indexes: committed_indexes,
          _marker: PhantomData,
        };
        self.inner = Some(TxnInner::Committed {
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
