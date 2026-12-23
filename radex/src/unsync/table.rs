use core::{alloc::Allocator, marker::PhantomData};
use std::{alloc::Global, vec::Vec};

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::RowIter;
use crate::{
  InsertError, PrimaryKey, QueryKey, SchemaTable, TableIndex,
  key::{fill_owned_key, trim_scratch},
  table::{RemovalPlan, plan_removals},
};

#[cold]
#[inline(never)]
const fn txn_invalidated() -> ! {
  panic!("table transaction was invalidated by an earlier panic during mutation")
}

/// Single-threaded (`Rc`-backed), strongly typed, immutable, `O(1)`-clone in-memory table built on
/// `iradix::unsync::Radix` with zero atomic reference-count overhead.
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = (), A: Allocator = Global> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row, A>,
  indexes: Idx,
  _marker: PhantomData<fn() -> Pk>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Table<Row, Pk, Idx, Global> {
  /// Creates an empty single-threaded table with default-initialized secondary indexes using the
  /// global allocator.
  pub fn new() -> Self {
    Self::with_indexes(Idx::default())
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx> Table<Row, Pk, Idx, Global> {
  /// Creates an empty single-threaded table with explicitly constructed secondary indexes using
  /// the global allocator.
  #[inline]
  pub const fn with_indexes(indexes: Idx) -> Self {
    Self::with_indexes_in(indexes, Global)
  }
}

impl<Row, Pk: PrimaryKey<Row>, A: Allocator> Table<Row, Pk, (), A> {
  /// Creates an empty single-threaded table without secondary indexes backed by `alloc`.
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self::with_indexes_in((), alloc)
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx, A: Allocator> Table<Row, Pk, Idx, A> {
  /// Creates an empty single-threaded table with explicitly constructed secondary indexes backed
  /// by `alloc`.
  #[inline]
  pub const fn with_indexes_in(indexes: Idx, alloc: A) -> Self {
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
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator> Table<Row, Pk, Idx, A> {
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

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator + Clone>
  Table<Row, Pk, Idx, A>
{
  /// Opens a lazy single-threaded write transaction against this table.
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
  &'a mut Radix<<<Pk as PrimaryKey<Row>>::Key as RadixKey>::Owned, Row, A>,
  &'a mut <Idx as TableIndex<Row, Pk>>::Txn,
  &'a mut Vec<<<Pk as PrimaryKey<Row>>::Key as RadixKey>::Owned, A>,
);

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>, A: Allocator> {
  Clean(Table<Row, Pk, Idx, A>),
  Dirty {
    primary: Radix<<Pk::Key as RadixKey>::Owned, Row, A>,
    indexes: Idx::Txn,
    pk_buf: Vec<<Pk::Key as RadixKey>::Owned, A>,
  },
}

/// Write transaction handle for an [`unsync::Table`](Table), lazily promoted on first mutation.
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
        indexes,
        pk_buf: _,
      } => Table {
        primary,
        indexes: Idx::commit(indexes),
        _marker: PhantomData,
      },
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
      TxnInner::Dirty { primary, .. } => primary.minimum().map(|(_, row)| row),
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
      TxnInner::Dirty { primary, .. } => primary.maximum().map(|(_, row)| row),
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
      let primary = table.primary.clone();
      let indexes = table.indexes.begin();
      self.invalidated = true;
      self.inner = TxnInner::Dirty {
        primary,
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
        let primary = table.primary.clone();
        let indexes = match pending_indexes {
          Some(indexes) => indexes,
          None => table.indexes.begin(),
        };
        self.invalidated = true;
        self.inner = TxnInner::Dirty {
          primary,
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
