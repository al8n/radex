use alloc::sync::Arc;
use core::marker::PhantomData;

use iradix::{
  RadixKey,
  sync::{Radix, Txn as RadixTxn},
};

use crate::{Error, IndexSet, PrimaryKey};

/// A strongly typed, immutable, `O(1)`-clone in-memory table backed by persistent `iradix` tries.
///
/// - `Row`: stored row type (wrapped in `Arc<Row>` so snapshots share rows without cloning `Row`
///   and the borrow checker prevents in-place mutation).
/// - `Pk`: [`PrimaryKey`] extractor identifying the table's unique primary key.
/// - `Idx`: secondary index container (defaults to `()`; no bound on the type declaration).
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = ()> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Arc<Row>>,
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

  /// Looks up a row by its primary key.
  #[inline]
  pub fn get(&self, pk: &Pk::Key) -> Option<&Arc<Row>> {
    self.primary.get(pk)
  }

  /// Returns a shared reference to the underlying primary-key radix trie.
  #[inline]
  pub fn primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Arc<Row>> {
    &self.primary
  }

  /// Returns a shared reference to the table's typed secondary indexes.
  #[inline]
  pub fn indexes(&self) -> &Idx {
    &self.indexes
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: IndexSet<Row, Pk>> Table<Row, Pk, Idx> {
  /// Opens an eager write transaction against this table.
  #[inline]
  pub fn txn(&self) -> TableTxn<Row, Pk, Idx> {
    TableTxn {
      primary: self.primary.txn(),
      indexes: self.indexes.begin(),
      _marker: PhantomData,
    }
  }

  /// Opens a lazy write transaction that allocates nothing unless mutated.
  #[inline]
  pub fn lazy_txn(&self) -> LazyTableTxn<Row, Pk, Idx>
  where
    Idx: Clone,
  {
    LazyTableTxn::Clean(self.clone())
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

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Default for Table<Row, Pk, Idx> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a single [`Table`].
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: IndexSet<Row, Pk>> {
  primary: RadixTxn<<Pk::Key as RadixKey>::Owned, Arc<Row>>,
  indexes: Idx::Txn,
  _marker: PhantomData<fn() -> Pk>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: IndexSet<Row, Pk>> TableTxn<Row, Pk, Idx> {
  /// Returns a shared reference to the staged primary trie transaction.
  #[inline]
  pub fn primary(&self) -> &RadixTxn<<Pk::Key as RadixKey>::Owned, Arc<Row>> {
    &self.primary
  }

  /// Returns a shared reference to the staged secondary index transactions.
  #[inline]
  pub fn indexes(&self) -> &Idx::Txn {
    &self.indexes
  }

  /// Inserts or replaces a row, keeping primary and all secondary indexes atomically consistent.
  pub fn insert(&mut self, _row: Row) -> Result<Option<Arc<Row>>, Error> {
    todo!("TableTxn::insert: upsert into primary trie and dispatch IndexSet::insert/update")
  }

  /// Removes the row identified by `pk` from the primary and all secondary indexes.
  pub fn remove(&mut self, _pk: &Pk::Key) -> Option<Arc<Row>> {
    todo!("TableTxn::remove: remove from primary trie and dispatch IndexSet::remove")
  }

  /// Commits all staged primary and secondary mutations into the next immutable [`Table`].
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    Table {
      primary: self.primary.commit(),
      indexes: Idx::commit(self.indexes),
      _marker: PhantomData,
    }
  }
}

/// Lazily initialized per-table transaction wrapper for multi-table [`Schema`](crate::Schema)s.
///
/// Tables untouched during a multi-table write transaction remain [`Clean`](Self::Clean) and
/// return their original `O(1)`-cloned [`Table`] untouched on commit.
pub enum LazyTableTxn<Row, Pk: PrimaryKey<Row>, Idx: IndexSet<Row, Pk>> {
  /// Table has not been mutated in this transaction.
  Clean(Table<Row, Pk, Idx>),
  /// Table has an active [`TableTxn`] with staged mutations.
  Dirty(TableTxn<Row, Pk, Idx>),
}

impl<Row, Pk: PrimaryKey<Row>, Idx: IndexSet<Row, Pk>> LazyTableTxn<Row, Pk, Idx> {
  /// Returns `true` if this table has been opened for mutation in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    matches!(self, Self::Dirty(_))
  }

  /// Promotes this table to [`Dirty`](Self::Dirty) if needed and returns a mutable handle to its
  /// [`TableTxn`].
  pub fn get_mut(&mut self) -> &mut TableTxn<Row, Pk, Idx> {
    if let Self::Clean(table) = self {
      let txn = table.txn();
      *self = Self::Dirty(txn);
    }
    match self {
      Self::Dirty(txn) => txn,
      Self::Clean(_) => unreachable!(),
    }
  }

  /// Inserts or replaces a row, lazily opening the table transaction on first write.
  #[inline]
  pub fn insert(&mut self, row: Row) -> Result<Option<Arc<Row>>, Error> {
    self.get_mut().insert(row)
  }

  /// Removes a row by primary key, lazily opening the table transaction on first write.
  #[inline]
  pub fn remove(&mut self, pk: &Pk::Key) -> Option<Arc<Row>> {
    self.get_mut().remove(pk)
  }

  /// Finalizes into the next [`Table`] snapshot, returning the original unchanged if clean.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    match self {
      Self::Clean(table) => table,
      Self::Dirty(txn) => txn.commit(),
    }
  }
}
