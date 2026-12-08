use alloc::sync::Arc;
use core::{marker::PhantomData, ops::Deref};

use iradix::{
  RadixKey,
  sync::{Radix, Txn as RadixTxn},
};

use crate::{Error, PairComp};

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

/// Write-path maintenance contract implemented by every index and tuple/struct of indexes on a
/// [`Table`](crate::Table).
///
/// Read queries bypass this trait and call strongly typed methods directly on [`UniqueIndex`],
/// [`SecondaryIndex`], or [`MultiIndex`].
pub trait IndexSet<Row, Pk: RadixKey + ?Sized>: Clone {
  /// Per-transaction staged mutation state for this index or set of indexes.
  type Txn;

  /// Opens a write transaction against this index set.
  fn begin(&self) -> Self::Txn;

  /// Inserts a brand-new row into every index in this set.
  fn insert(txn: &mut Self::Txn, pk: &Pk, row: &Arc<Row>) -> Result<(), Error>;

  /// Updates an existing row across every index in this set (diffing old vs. new keys).
  fn update(txn: &mut Self::Txn, pk: &Pk, old: &Row, new: &Arc<Row>) -> Result<(), Error>;

  /// Removes an existing row from every index in this set.
  fn remove(txn: &mut Self::Txn, pk: &Pk, old: &Row);

  /// Finalizes staged mutations into the next immutable index set without firing watches.
  fn commit(txn: Self::Txn) -> Self;

  /// Fires watch notifications for every index that changed between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}

impl<Row, Pk: RadixKey + ?Sized> IndexSet<Row, Pk> for () {
  type Txn = ();

  #[inline]
  fn begin(&self) -> Self::Txn {}

  #[inline]
  fn insert(_txn: &mut Self::Txn, _pk: &Pk, _row: &Arc<Row>) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn update(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row, _new: &Arc<Row>) -> Result<(), Error> {
    Ok(())
  }

  #[inline]
  fn remove(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row) {}

  #[inline]
  fn commit(_txn: Self::Txn) -> Self {}

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

macro_rules! impl_index_set_tuple {
  ($(($idx:tt, $T:ident)),+ $(,)?) => {
    impl<Row, Pk: RadixKey + ?Sized, $($T: IndexSet<Row, Pk>),+> IndexSet<Row, Pk> for ($($T,)+) {
      type Txn = ($($T::Txn,)+);

      #[inline]
      fn begin(&self) -> Self::Txn {
        ($(self.$idx.begin(),)+)
      }

      #[inline]
      fn insert(txn: &mut Self::Txn, pk: &Pk, row: &Arc<Row>) -> Result<(), Error> {
        $($T::insert(&mut txn.$idx, pk, row)?;)+
        Ok(())
      }

      #[inline]
      fn update(txn: &mut Self::Txn, pk: &Pk, old: &Row, new: &Arc<Row>) -> Result<(), Error> {
        $($T::update(&mut txn.$idx, pk, old, new)?;)+
        Ok(())
      }

      #[inline]
      fn remove(txn: &mut Self::Txn, pk: &Pk, old: &Row) {
        $($T::remove(&mut txn.$idx, pk, old);)+
      }

      #[inline]
      fn commit(txn: Self::Txn) -> Self {
        ($($T::commit(txn.$idx),)+)
      }

      #[cfg(feature = "watch")]
      #[inline]
      fn notify_changes_since(&self, old: &Self) {
        $(self.$idx.notify_changes_since(&old.$idx);)+
      }
    }
  };
}

impl_index_set_tuple!((0, I0));
impl_index_set_tuple!((0, I0), (1, I1));
impl_index_set_tuple!((0, I0), (1, I1), (2, I2));
impl_index_set_tuple!((0, I0), (1, I1), (2, I2), (3, I3));
impl_index_set_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4));
impl_index_set_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4), (5, I5));
impl_index_set_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6)
);
impl_index_set_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6),
  (7, I7)
);

/// A unique secondary index mapping `E::Key -> Arc<Row>`.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E> {
  /// Creates an empty unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Arc<Row>> {
    &self.trie
  }

  /// Looks up a row by exact unique key.
  #[inline]
  pub fn get(&self, key: &E::Key) -> Option<&Arc<Row>> {
    self.trie.get(key)
  }

  /// Iterates over all rows whose key starts with `prefix`.
  pub fn iter_prefix<'a>(&'a self, _prefix: &'a E::Key) -> impl Iterator<Item = &'a Arc<Row>> {
    let _ = &self.trie;
    core::iter::empty()
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for UniqueIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`UniqueIndex`].
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>> {
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Arc<Row>> {
    &self.trie
  }
}

impl<Row, Pk: RadixKey + ?Sized, E: KeyExtractor<Row>> IndexSet<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    UniqueIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk, _row: &Arc<Row>) -> Result<(), Error> {
    todo!("UniqueIndex::insert: extract key, enforce uniqueness / ALLOW_MISSING, insert into trie")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row, _new: &Arc<Row>) -> Result<(), Error> {
    todo!("UniqueIndex::update: diff old vs new key, delete stale key, enforce uniqueness")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row) {
    todo!("UniqueIndex::remove: extract old key and remove from trie")
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie.commit(),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}

/// A non-unique secondary index mapping `(E::Key, Pk) -> Arc<Row>` via [`PairComp`].
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> {
  trie: Radix<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E, *const Pk)>,
}

impl<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> SecondaryIndex<Row, E, Pk> {
  /// Creates an empty non-unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>> {
    &self.trie
  }

  /// Iterates over all rows matching `key` exactly (using [`PairKey::exact`](crate::PairKey::exact)).
  pub fn iter_exact<'a>(&'a self, _key: &'a E::Key) -> impl Iterator<Item = &'a Arc<Row>> {
    let _ = &self.trie;
    core::iter::empty()
  }

  /// Iterates over all rows whose key starts with `prefix`
  /// (using [`PairKey::prefix`](crate::PairKey::prefix)).
  pub fn iter_prefix<'a>(&'a self, _prefix: &'a E::Key) -> impl Iterator<Item = &'a Arc<Row>> {
    let _ = &self.trie;
    core::iter::empty()
  }
}

impl<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> Clone for SecondaryIndex<Row, E, Pk> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> Default for SecondaryIndex<Row, E, Pk> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`SecondaryIndex`].
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> {
  trie: RadixTxn<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E, *const Pk)>,
}

impl<Row, E: KeyExtractor<Row>, Pk: RadixKey + ?Sized> SecondaryIndexTxn<Row, E, Pk> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>> {
    &self.trie
  }
}

impl<Row, Pk: RadixKey + ?Sized, E: KeyExtractor<Row>> IndexSet<Row, Pk>
  for SecondaryIndex<Row, E, Pk>
{
  type Txn = SecondaryIndexTxn<Row, E, Pk>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    SecondaryIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk, _row: &Arc<Row>) -> Result<(), Error> {
    todo!("SecondaryIndex::insert: extract key and insert PairKey::full(key, pk)")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row, _new: &Arc<Row>) -> Result<(), Error> {
    todo!("SecondaryIndex::update: diff old vs new key and update PairKey::full(key, pk)")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row) {
    todo!("SecondaryIndex::remove: extract old key and remove PairKey::full(old_key, pk)")
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie.commit(),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}

/// A one-to-many secondary index mapping each `(key, Pk) -> Arc<Row>` via [`PairComp`].
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> {
  trie: Radix<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E, *const Pk)>,
}

impl<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> MultiIndex<Row, E, Pk> {
  /// Creates an empty multi-value secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>> {
    &self.trie
  }

  /// Iterates over all rows indexed under exact `key`.
  pub fn iter_exact<'a>(&'a self, _key: &'a E::Key) -> impl Iterator<Item = &'a Arc<Row>> {
    let _ = &self.trie;
    core::iter::empty()
  }

  /// Iterates over all rows having a key starting with `prefix`.
  pub fn iter_prefix<'a>(&'a self, _prefix: &'a E::Key) -> impl Iterator<Item = &'a Arc<Row>> {
    let _ = &self.trie;
    core::iter::empty()
  }
}

impl<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> Clone for MultiIndex<Row, E, Pk> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> Default for MultiIndex<Row, E, Pk> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`MultiIndex`].
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> {
  trie: RadixTxn<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>>,
  _marker: PhantomData<fn() -> (Row, E, *const Pk)>,
}

impl<Row, E: MultiKeyExtractor<Row>, Pk: RadixKey + ?Sized> MultiIndexTxn<Row, E, Pk> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<PairComp<<E::Key as RadixKey>::Owned, Pk::Owned>, Arc<Row>> {
    &self.trie
  }
}

impl<Row, Pk: RadixKey + ?Sized, E: MultiKeyExtractor<Row>> IndexSet<Row, Pk>
  for MultiIndex<Row, E, Pk>
{
  type Txn = MultiIndexTxn<Row, E, Pk>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    MultiIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk, _row: &Arc<Row>) -> Result<(), Error> {
    todo!("MultiIndex::insert: iterate extracted keys and insert each PairKey::full(key, pk)")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row, _new: &Arc<Row>) -> Result<(), Error> {
    todo!("MultiIndex::update: diff old vs new extracted keys and update trie entries")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk, _old: &Row) {
    todo!("MultiIndex::remove: remove each PairKey::full(old_key, pk)")
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie.commit(),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, old: &Self) {
    self.trie.notify_changes_since(&old.trie);
  }
}
