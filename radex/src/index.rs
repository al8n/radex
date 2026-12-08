use core::{marker::PhantomData, ops::Deref};

use cheap_clone::CheapClone;
use iradix::{
  RadixKey,
  sync::{Radix, Txn as RadixTxn},
};

use crate::{Bucket, Error, QueryKey};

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
/// [`SecondaryIndex`], or [`MultiIndex`]. `Row: CheapClone` is required only on the mutating
/// methods that replicate handles across tries; `begin`, `commit`, and `notify_changes_since`
/// impose no `Row` bounds.
pub trait TableIndex<Row, Pk: PrimaryKey<Row>> {
  /// Per-transaction staged mutation state for this index or set of indexes.
  type Txn;

  /// Opens a write transaction against this index set.
  fn begin(&self) -> Self::Txn;

  /// Inserts a brand-new row into every index in this set.
  fn insert(txn: &mut Self::Txn, pk: &Pk::Key, row: &Row) -> Result<(), Error>
  where
    Row: CheapClone;

  /// Updates an existing row across every index in this set (diffing old vs. new keys).
  fn update(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row, new: &Row) -> Result<(), Error>
  where
    Row: CheapClone;

  /// Removes an existing row from every index in this set.
  fn remove(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row)
  where
    Row: CheapClone;

  /// Finalizes staged mutations into the next immutable index set without firing watches.
  fn commit(txn: Self::Txn) -> Self;

  /// Fires watch notifications for every index that changed between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}

impl<Row, Pk: PrimaryKey<Row>> TableIndex<Row, Pk> for () {
  type Txn = ();

  #[inline]
  fn begin(&self) -> Self::Txn {}

  #[inline]
  fn insert(_txn: &mut Self::Txn, _pk: &Pk::Key, _row: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    Ok(())
  }

  #[inline]
  fn update(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row, _new: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    Ok(())
  }

  #[inline]
  fn remove(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row)
  where
    Row: CheapClone,
  {
  }

  #[inline]
  fn commit(_txn: Self::Txn) -> Self {}

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

macro_rules! impl_table_index_tuple {
  ($(($idx:tt, $T:ident)),+ $(,)?) => {
    impl<Row, Pk: PrimaryKey<Row>, $($T: TableIndex<Row, Pk>),+> TableIndex<Row, Pk> for ($($T,)+) {
      type Txn = ($($T::Txn,)+);

      #[inline]
      fn begin(&self) -> Self::Txn {
        ($(self.$idx.begin(),)+)
      }

      #[inline]
      fn insert(txn: &mut Self::Txn, pk: &Pk::Key, row: &Row) -> Result<(), Error>
      where
        Row: CheapClone,
      {
        $($T::insert(&mut txn.$idx, pk, row)?;)+
        Ok(())
      }

      #[inline]
      fn update(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row, new: &Row) -> Result<(), Error>
      where
        Row: CheapClone,
      {
        $($T::update(&mut txn.$idx, pk, old, new)?;)+
        Ok(())
      }

      #[inline]
      fn remove(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row)
      where
        Row: CheapClone,
      {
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

impl_table_index_tuple!((0, I0));
impl_table_index_tuple!((0, I0), (1, I1));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4));
impl_table_index_tuple!((0, I0), (1, I1), (2, I2), (3, I3), (4, I4), (5, I5));
impl_table_index_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6)
);
impl_table_index_tuple!(
  (0, I0),
  (1, I1),
  (2, I2),
  (3, I3),
  (4, I4),
  (5, I5),
  (6, I6),
  (7, I7)
);

/// A unique secondary index mapping `E::Key -> Row` directly over `iradix::sync::Radix`
/// with zero key encoding.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row>,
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

  /// Returns the number of indexed rows.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no rows are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    &self.trie
  }

  /// Looks up a row by exact unique key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches).
  #[inline]
  pub fn iter_prefix<'a, Q>(&'a self, prefix: &Q) -> impl Iterator<Item = &'a Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.descendants_inclusive(prefix)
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

impl<Row, E: KeyExtractor<Row>> CheapClone for UniqueIndex<Row, E> {}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for a [`UniqueIndex`].
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>> {
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Row> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    UniqueIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk::Key, _row: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("UniqueIndex::insert: extract key, enforce uniqueness / ALLOW_MISSING, insert into trie")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row, _new: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("UniqueIndex::update: diff old vs new key, delete stale key, enforce uniqueness")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row)
  where
    Row: CheapClone,
  {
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

/// A non-unique secondary index mapping `E::Key -> Bucket<Row>` with zero key encoding.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E> {
  /// Creates an empty non-unique secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key)
  }

  /// Returns the number of rows matching `key` exactly in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key).map_or(0, Bucket::len)
  }

  /// Iterates over all rows matching `key` exactly.
  #[inline]
  pub fn iter_exact<'a, Q>(&'a self, key: &Q) -> impl Iterator<Item = &'a Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key).into_iter().flat_map(Bucket::iter)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches).
  #[inline]
  pub fn iter_prefix<'a, Q>(&'a self, prefix: &Q) -> impl Iterator<Item = &'a Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .descendants_inclusive(prefix)
      .flat_map(Bucket::iter)
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for SecondaryIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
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
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E>
{
  type Txn = SecondaryIndexTxn<Row, E>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    SecondaryIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk::Key, _row: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("SecondaryIndex::insert: extract key and insert row into Bucket at key")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row, _new: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("SecondaryIndex::update: diff old vs new key and update Bucket entries")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row)
  where
    Row: CheapClone,
  {
    todo!("SecondaryIndex::remove: extract old key and remove row from Bucket (prune if empty)")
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

/// A one-to-many secondary index mapping each extracted `E::Key -> Bucket<Row>` with zero key
/// encoding.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E> {
  /// Creates an empty multi-value secondary index.
  pub fn new() -> Self {
    Self {
      trie: Radix::new(),
      _marker: PhantomData,
    }
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    self.trie.len()
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.trie.is_empty()
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key)
  }

  /// Returns the number of rows indexed under exact `key` in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key).map_or(0, Bucket::len)
  }

  /// Iterates over all rows indexed under exact `key`.
  #[inline]
  pub fn iter_exact<'a, Q>(&'a self, key: &Q) -> impl Iterator<Item = &'a Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key).into_iter().flat_map(Bucket::iter)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches).
  #[inline]
  pub fn iter_prefix<'a, Q>(&'a self, prefix: &Q) -> impl Iterator<Item = &'a Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .descendants_inclusive(prefix)
      .flat_map(Bucket::iter)
  }
}

impl<Row, E: MultiKeyExtractor<Row>> Clone for MultiIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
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
  trie: RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix transaction.
  #[inline]
  pub fn trie(&self) -> &RadixTxn<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>> TableIndex<Row, Pk>
  for MultiIndex<Row, E>
{
  type Txn = MultiIndexTxn<Row, E>;

  #[inline]
  fn begin(&self) -> Self::Txn {
    MultiIndexTxn {
      trie: self.trie.txn(),
      _marker: PhantomData,
    }
  }

  fn insert(_txn: &mut Self::Txn, _pk: &Pk::Key, _row: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("MultiIndex::insert: iterate extracted keys and insert row into each Bucket")
  }

  fn update(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row, _new: &Row) -> Result<(), Error>
  where
    Row: CheapClone,
  {
    todo!("MultiIndex::update: diff old vs new extracted keys and update Bucket entries")
  }

  fn remove(_txn: &mut Self::Txn, _pk: &Pk::Key, _old: &Row)
  where
    Row: CheapClone,
  {
    todo!("MultiIndex::remove: remove row from each Bucket for old extracted keys")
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
