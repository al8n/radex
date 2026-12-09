use core::marker::PhantomData;

use cheap_clone::CheapClone;
#[cfg(feature = "watch")]
use iradix::sync::Watch;
use iradix::{
  RadixKey,
  sync::{Radix, Txn as RadixTxn},
};

#[cfg(feature = "watch")]
use crate::Watched;
use crate::{InsertError, PrimaryKey, QueryKey, SchemaTable, TableIndex};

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
      inner: TxnInner::Clean(self.clone()),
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
    primary: RadixTxn<<Pk::Key as RadixKey>::Owned, Row>,
    indexes: Idx::Txn,
  },
}

/// Write transaction handle for a single [`Table`], lazily promoted on first mutation.
///
/// Untouched tables remain clean and return the original `O(1)`-cloned [`Table`] untouched on
/// [`commit`](Self::commit). Reads through [`get`](Self::get) observe staged uncommitted writes.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  inner: TxnInner<Row, Pk, Idx>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> TableTxn<Row, Pk, Idx> {
  /// Returns `true` if this table has been mutated in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    matches!(self.inner, TxnInner::Dirty { .. })
  }

  /// Returns the number of rows currently visible in this transaction.
  #[inline]
  pub const fn len(&self) -> usize {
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
    match &self.inner {
      TxnInner::Clean(table) => table.get(pk),
      TxnInner::Dirty { primary, .. } => primary.get(pk.as_query_key()),
    }
  }

  fn ensure_dirty(
    &mut self,
  ) -> (
    &mut RadixTxn<<Pk::Key as RadixKey>::Owned, Row>,
    &mut Idx::Txn,
  ) {
    if let TxnInner::Clean(table) = &self.inner {
      let primary = table.primary.txn();
      let indexes = table.indexes.begin();
      self.inner = TxnInner::Dirty { primary, indexes };
    }
    match &mut self.inner {
      TxnInner::Dirty { primary, indexes } => (primary, indexes),
      TxnInner::Clean(_) => unreachable!(),
    }
  }

  /// Atomically inserts or replaces a row, keeping primary and all secondary indexes consistent.
  ///
  /// Runs read-only Phase 1 validation across every index before mutating any trie. On failure,
  /// zero state is modified and ownership of `row` is returned inside [`InsertError`].
  pub fn insert(&mut self, row: Row) -> Result<Option<Row>, InsertError<Row>>
  where
    Row: CheapClone,
  {
    let (primary, indexes) = self.ensure_dirty();
    let validation = {
      let pk = Pk::extract(&row);
      match primary.get(&*pk) {
        Some(old) => Idx::validate_update(indexes, &*pk, old, &row),
        None => Idx::validate_insert(indexes, &*pk, &row),
      }
    };
    if let Err(kind) = validation {
      return Err(InsertError::new(row, kind));
    }

    let old = {
      let pk = Pk::extract(&row);
      let prev = primary.insert(&*pk, row.cheap_clone());
      match &prev {
        Some(old) => Idx::apply_update(indexes, &*pk, old, &row),
        None => Idx::apply_insert(indexes, &*pk, &row),
      }
      prev
    };
    Ok(old)
  }

  /// Removes the row identified by `pk` from the primary and all secondary indexes.
  pub fn remove<Q>(&mut self, pk: &Q) -> Option<Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    let pk = pk.as_query_key();
    if let TxnInner::Clean(table) = &self.inner
      && table.primary.get(pk).is_none()
    {
      return None;
    }
    let (primary, indexes) = self.ensure_dirty();
    let old = primary.remove(pk)?;
    {
      let old_pk = Pk::extract(&old);
      Idx::remove(indexes, &*old_pk, &old);
    }
    Some(old)
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    match self.inner {
      TxnInner::Clean(table) => table,
      TxnInner::Dirty { primary, indexes } => Table {
        primary: primary.commit(),
        indexes: Idx::commit(indexes),
        _marker: PhantomData,
      },
    }
  }
}
