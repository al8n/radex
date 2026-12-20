use core::{marker::PhantomData, mem};
use std::vec::Vec;

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::RowIter;
use crate::{
  InsertError, PrimaryKey, QueryKey, SchemaTable, TableIndex, table::plan_index_free_removals,
};

#[cold]
#[inline(never)]
const fn poisoned() -> ! {
  panic!("table transaction was poisoned by an earlier panic during mutation")
}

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
      inner: TxnInner::Clean(self.clone()),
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
  fn commit_table(txn: Self::Txn) -> Self {
    txn.commit()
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

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  Clean(Table<Row, Pk, Idx>),
  Dirty {
    primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
    indexes: Idx::Txn,
  },
  /// Set while mutating both primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable rather than allowing divergent indexes to be published.
  Poisoned,
}

/// Write transaction handle for an [`unsync::Table`](Table), lazily promoted on first mutation.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = ()> {
  inner: TxnInner<Row, Pk, Idx>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> TableTxn<Row, Pk, Idx> {
  /// Returns `true` if this table has been mutated in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    match &self.inner {
      TxnInner::Clean(_) => false,
      TxnInner::Dirty { .. } => true,
      TxnInner::Poisoned => poisoned(),
    }
  }

  /// Returns the number of rows currently visible in this transaction.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.inner {
      TxnInner::Clean(table) => table.len(),
      TxnInner::Dirty { primary, .. } => primary.len(),
      TxnInner::Poisoned => poisoned(),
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
    match &self.inner {
      TxnInner::Clean(table) => table.get(pk),
      TxnInner::Dirty { primary, .. } => primary.get(pk.as_query_key()),
      TxnInner::Poisoned => poisoned(),
    }
  }

  /// Returns the row with the smallest primary key currently visible in this transaction.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    match &self.inner {
      TxnInner::Clean(table) => table.first(),
      TxnInner::Dirty { primary, .. } => primary.minimum().map(|(_, row)| row),
      TxnInner::Poisoned => poisoned(),
    }
  }

  /// Iterates over every row currently visible in this transaction in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    match &self.inner {
      TxnInner::Clean(table) => RowIter::values(table.primary.values()),
      TxnInner::Dirty { primary, .. } => RowIter::values(primary.values()),
      TxnInner::Poisoned => poisoned(),
    }
  }

  /// Iterates over all rows currently visible in this transaction whose primary key starts with
  /// `prefix` (inclusive of exact matches), in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    match &self.inner {
      TxnInner::Clean(table) => RowIter::descendants(table.primary.descendants_inclusive(q)),
      TxnInner::Dirty { primary, .. } => RowIter::descendants(primary.descendants_inclusive(q)),
      TxnInner::Poisoned => poisoned(),
    }
  }

  /// Returns the currently visible row whose primary key is the longest prefix of `key`
  /// (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = key.as_query_key();
    match &self.inner {
      TxnInner::Clean(table) => table.primary.get_ancestor(q),
      TxnInner::Dirty { primary, .. } => primary.get_ancestor(q),
      TxnInner::Poisoned => poisoned(),
    }
  }

  fn take_dirty(&mut self) -> (Radix<<Pk::Key as RadixKey>::Owned, Row>, Idx::Txn) {
    match &self.inner {
      TxnInner::Clean(table) => {
        let primary = table.primary.clone();
        let indexes = table.indexes.begin();
        self.inner = TxnInner::Poisoned;
        (primary, indexes)
      }
      TxnInner::Dirty { .. } => {
        let TxnInner::Dirty { primary, indexes } =
          mem::replace(&mut self.inner, TxnInner::Poisoned)
        else {
          unreachable!()
        };
        (primary, indexes)
      }
      TxnInner::Poisoned => poisoned(),
    }
  }

  fn take_dirty_with_indexes(
    &mut self,
    indexes: Idx::Txn,
  ) -> (Radix<<Pk::Key as RadixKey>::Owned, Row>, Idx::Txn) {
    match &self.inner {
      TxnInner::Clean(table) => {
        let primary = table.primary.clone();
        self.inner = TxnInner::Poisoned;
        (primary, indexes)
      }
      TxnInner::Dirty { .. } => unreachable!(),
      TxnInner::Poisoned => poisoned(),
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
    if matches!(self.inner, TxnInner::Poisoned) {
      poisoned();
    }
    let pk_owned: Vec<<Pk::Key as RadixKey>::Owned> = {
      let pk = Pk::extract(&row);
      pk.components().map(Pk::Key::to_owned).collect()
    };
    let pending_indexes = match &self.inner {
      TxnInner::Clean(table) => {
        if Idx::SUPPORTS_CLEAN_VALIDATION {
          match table.primary.get(pk_owned.as_slice()) {
            Some(old) => table.indexes.validate_update_clean(&pk_owned, old, &row),
            None => table.indexes.validate_insert_clean(&pk_owned, &row),
          }
          .map(|()| None)
        } else {
          let candidate = table.indexes.begin();
          match table.primary.get(pk_owned.as_slice()) {
            Some(old) => Idx::validate_update(&candidate, &pk_owned, old, &row),
            None => Idx::validate_insert(&candidate, &pk_owned, &row),
          }
          .map(|()| Some(candidate))
        }
      }
      TxnInner::Dirty { primary, indexes } => match primary.get(pk_owned.as_slice()) {
        Some(old) => Idx::validate_update(indexes, &pk_owned, old, &row),
        None => Idx::validate_insert(indexes, &pk_owned, &row),
      }
      .map(|()| None),
      TxnInner::Poisoned => poisoned(),
    };
    let pending_indexes = match pending_indexes {
      Ok(pending) => pending,
      Err(kind) => return Err(InsertError::new(row, kind)),
    };

    let row_clone = row.cheap_clone();
    let (mut primary, mut indexes) = match pending_indexes {
      Some(indexes_txn) => self.take_dirty_with_indexes(indexes_txn),
      None => self.take_dirty(),
    };
    let prev = primary.insert(pk_owned.as_slice(), row_clone);
    match &prev {
      Some(old) => Idx::apply_update(&mut indexes, &pk_owned, old, &row),
      None => Idx::apply_insert(&mut indexes, &pk_owned, &row),
    }
    self.inner = TxnInner::Dirty { primary, indexes };
    Ok(prev)
  }

  /// Removes the row identified by `pk` from the primary and all secondary indexes.
  pub fn remove<Q>(&mut self, pk: &Q) -> Option<Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    let pk = pk.as_query_key();
    match &self.inner {
      TxnInner::Clean(table) => {
        if table.primary.get(pk).is_none() {
          return None;
        }
      }
      TxnInner::Dirty { primary, .. } => {
        if primary.get(pk).is_none() {
          return None;
        }
      }
      TxnInner::Poisoned => poisoned(),
    }
    let (mut primary, mut indexes) = self.take_dirty();
    let old = primary.remove(pk);
    if Idx::NEEDS_PER_ROW_REMOVE
      && let Some(ref old_row) = old
    {
      let old_pk: Vec<<Pk::Key as RadixKey>::Owned> = {
        let extracted = Pk::extract(old_row);
        extracted.components().map(Pk::Key::to_owned).collect()
      };
      Idx::remove(&mut indexes, &old_pk, old_row);
    }
    self.inner = TxnInner::Dirty { primary, indexes };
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
      TxnInner::Poisoned => poisoned(),
    }
    let (mut primary, mut indexes) = self.take_dirty();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      primary.delete_prefix(q)
    } else {
      let removed = primary.drain_prefix(q);
      let mut pk_buf = Vec::new();
      for old in &removed {
        pk_buf.clear();
        {
          let extracted = Pk::extract(old);
          pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(&mut indexes, &pk_buf, old);
      }
      removed.len()
    };
    self.inner = TxnInner::Dirty { primary, indexes };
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
    if !Idx::NEEDS_PER_ROW_REMOVE {
      let plan = match &self.inner {
        TxnInner::Clean(table) => {
          plan_index_free_removals::<Row, Pk>(table.primary.values(), predicate)
        }
        TxnInner::Dirty { primary, .. } => {
          plan_index_free_removals::<Row, Pk>(primary.values(), predicate)
        }
        TxnInner::Poisoned => poisoned(),
      };
      if plan.ops.is_empty() {
        return 0;
      }
      let (mut primary, indexes) = self.take_dirty();
      let removed = if plan.remove_all {
        let count = primary.len();
        primary.clear();
        count
      } else {
        let mut removed = 0;
        let mut last_deleted_prefix: Option<&[<Pk::Key as RadixKey>::Owned]> = None;
        for (key, &has_kept_descendant) in &plan.ops {
          if last_deleted_prefix.is_some_and(|prefix| key.starts_with(prefix)) {
            continue;
          }
          if !has_kept_descendant {
            removed += primary.delete_prefix(key.as_slice());
            last_deleted_prefix = Some(key.as_slice());
          } else if primary.remove(key.as_slice()).is_some() {
            // Mixed subtree (selected node with surviving descendants): `iradix 0.3` lacks a
            // non-cloning exact-node deletion; switch once `iradix::delete_exact` lands.
            removed += 1;
          }
        }
        removed
      };
      self.inner = TxnInner::Dirty { primary, indexes };
      return removed;
    }

    let to_remove: Vec<Row> = match &self.inner {
      TxnInner::Clean(table) => table
        .primary
        .values()
        .filter(|row| predicate(row))
        .map(CheapClone::cheap_clone)
        .collect(),
      TxnInner::Dirty { primary, .. } => primary
        .values()
        .filter(|row| predicate(row))
        .map(CheapClone::cheap_clone)
        .collect(),
      TxnInner::Poisoned => poisoned(),
    };
    if to_remove.is_empty() {
      return 0;
    }
    let (mut primary, mut indexes) = self.take_dirty();
    let mut pk_buf = Vec::new();
    let mut removed = 0;
    for row in &to_remove {
      pk_buf.clear();
      {
        let extracted = Pk::extract(row);
        pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      if let Some(old) = primary.remove(pk_buf.as_slice()) {
        pk_buf.clear();
        {
          let extracted = Pk::extract(&old);
          pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(&mut indexes, &pk_buf, &old);
        removed += 1;
      }
    }
    self.inner = TxnInner::Dirty { primary, indexes };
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
    let (mut primary, mut indexes) = self.take_dirty();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      let count = primary.len();
      primary.clear();
      count
    } else {
      let empty: &[<Pk::Key as RadixKey>::Owned] = &[];
      let removed = primary.drain_prefix(empty);
      let mut pk_buf = Vec::new();
      for old in &removed {
        pk_buf.clear();
        {
          let extracted = Pk::extract(old);
          pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(&mut indexes, &pk_buf, old);
      }
      removed.len()
    };
    self.inner = TxnInner::Dirty { primary, indexes };
    removed_count
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    match self.inner {
      TxnInner::Clean(table) => table,
      TxnInner::Dirty { primary, indexes } => Table {
        primary,
        indexes: Idx::commit(indexes),
        _marker: PhantomData,
      },
      TxnInner::Poisoned => poisoned(),
    }
  }
}
