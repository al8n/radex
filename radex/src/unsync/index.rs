use core::{cmp::Ordering, marker::PhantomData};

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::Bucket;
use crate::{
  Error, KeyExtractor, MultiKeyExtractor, PrimaryKey, QueryKey, TableIndex,
  index::{MultiKeyOp, collect_multi_keys, diff_multi_keys, extract_owned_key},
  key::{OwnedKeySlice, cmp_owned_to_key},
};

/// Single-threaded (`Rc`-backed) unique secondary index mapping `E::Key -> Row` directly over
/// `iradix::unsync::Radix` with zero key encoding and zero atomic refcount overhead.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E> {
  /// Creates an empty single-threaded unique secondary index.
  pub const fn new() -> Self {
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
    self.trie.get(key.as_query_key())
  }

  /// Returns the row with the smallest indexed key, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest indexed key, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().map(|(_, row)| row)
  }

  /// Iterates over every indexed row in ascending key order.
  #[inline]
  pub fn iter(&self) -> impl Iterator<Item = &Row> {
    self.trie.values()
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> impl Iterator<Item = &Row> {
    self.trie.values_rev()
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.descendants_inclusive(prefix.as_query_key())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    self.trie.descendants_rev(q).chain(self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<'a, Q>(
    &'a self,
    lower: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_lower_bound(lower.as_query_key())
      .map(|(_, row)| row)
  }

  /// Iterates over all rows whose key is `<= upper`, in descending key order.
  #[inline]
  pub fn iter_reverse_lower_bound<'a, Q>(
    &'a self,
    upper: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_reverse_lower_bound(upper.as_query_key())
      .map(|(_, row)| row)
  }

  /// Returns the row whose indexed key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get_ancestor(key.as_query_key())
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

/// Active write transaction handle for an [`unsync::UniqueIndex`](UniqueIndex).
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    UniqueIndexTxn {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(&self, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if self.trie.get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update_clean(&self, _pk: &Pk::Key, old: &Row, new: &Row) -> Result<(), Error> {
    let old_key = extract_owned_key::<Row, E>(old);
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || self.trie.get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    }
  }

  fn validate_insert(txn: &Self::Txn, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if txn.trie.get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update(txn: &Self::Txn, _pk: &Pk::Key, old: &Row, new: &Row) -> Result<(), Error> {
    let old_key = extract_owned_key::<Row, E>(old);
    match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || txn.trie.get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    }
  }

  fn apply_insert(txn: &mut Self::Txn, _pk: &Pk::Key, row: &Row)
  where
    Row: CheapClone,
  {
    if let Some(key) = E::extract(row) {
      txn.trie.insert(&*key, row.cheap_clone());
    }
  }

  #[inline]
  fn apply_insert_owned(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    if let Some(key) = E::extract(row) {
      txn.trie.insert(&*key, row.cheap_clone());
    }
  }

  fn apply_update(txn: &mut Self::Txn, _pk: &Pk::Key, old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if !unchanged {
        txn.trie.remove(ok);
      }
    }
    if let Some(nk) = new_key.as_deref() {
      txn.trie.insert(nk, new.cheap_clone());
    }
  }

  #[inline]
  fn apply_update_owned(
    txn: &mut Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) where
    Row: CheapClone,
  {
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if !unchanged {
        txn.trie.remove(ok);
      }
    }
    if let Some(nk) = new_key.as_deref() {
      txn.trie.insert(nk, new.cheap_clone());
    }
  }

  fn remove(txn: &mut Self::Txn, _pk: &Pk::Key, old: &Row)
  where
    Row: CheapClone,
  {
    if let Some(ok) = E::extract(old) {
      txn.trie.remove(&*ok);
    }
  }

  #[inline]
  fn remove_owned(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if let Some(ok) = E::extract(old) {
      txn.trie.remove(&*ok);
    }
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

#[inline]
fn bucket_txn_insert<Row, Pk, K, Q>(
  trie: &mut Radix<K::Owned, Bucket<Row>>,
  key: &K,
  pk: &Q,
  row: Row,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Q: QueryKey<Pk::Key> + ?Sized,
  Row: CheapClone,
{
  let next = match trie.remove(key) {
    Some(bucket) => bucket.insert::<Pk, Q>(pk, row),
    None => Bucket::single(row),
  };
  trie.insert(key, next);
}

#[inline]
fn bucket_txn_remove<Row, Pk, K, Q>(trie: &mut Radix<K::Owned, Bucket<Row>>, key: &K, pk: &Q)
where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Q: QueryKey<Pk::Key> + ?Sized,
  Row: CheapClone,
{
  if let Some(bucket) = trie.remove(key)
    && let Some(remaining) = bucket.remove::<Pk, Q>(pk)
  {
    trie.insert(key, remaining);
  }
}

/// Single-threaded (`Rc`-backed) non-unique secondary index mapping `E::Key -> Bucket<Row>` with
/// zero key encoding and zero atomic refcount overhead.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E> {
  /// Creates an empty single-threaded non-unique secondary index.
  pub const fn new() -> Self {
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
    self.trie.get(key.as_query_key())
  }

  /// Returns the number of rows matching `key` exactly in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) matching exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) matching exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::last)
  }

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> impl Iterator<Item = &Row> {
    self.trie.values().flat_map(Bucket::iter)
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> impl Iterator<Item = &Row> {
    self.trie.values_rev().flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<'a, Q>(&'a self, key: &Q) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .get(key.as_query_key())
      .into_iter()
      .flat_map(Bucket::iter)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<'a, Q>(
    &'a self,
    key: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .get(key.as_query_key())
      .into_iter()
      .flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .descendants_inclusive(prefix.as_query_key())
      .flat_map(Bucket::iter)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    self
      .trie
      .descendants_rev(q)
      .chain(self.trie.get(q))
      .flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<'a, Q>(
    &'a self,
    lower: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_lower_bound(lower.as_query_key())
      .flat_map(|(_, b)| b.iter())
  }

  /// Iterates over all rows whose key is `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<'a, Q>(
    &'a self,
    upper: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_reverse_lower_bound(upper.as_query_key())
      .flat_map(|(_, b)| b.iter().rev())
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

/// Active write transaction handle for an [`unsync::SecondaryIndex`](SecondaryIndex).
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E>
{
  type Txn = SecondaryIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    SecondaryIndexTxn {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(&self, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(&self, _pk: &Pk::Key, _old: &Row, new: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(_txn: &Self::Txn, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(_txn: &Self::Txn, _pk: &Pk::Key, _old: &Row, new: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &Pk::Key, row: &Row)
  where
    Row: CheapClone,
  {
    if let Some(key) = extract_owned_key::<Row, E>(row) {
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, key.as_slice(), pk, row.cheap_clone());
    }
  }

  fn apply_insert_owned(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    if let Some(key) = extract_owned_key::<Row, E>(row) {
      let pk = OwnedKeySlice::<Pk::Key>(pk);
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, key.as_slice(), &pk, row.cheap_clone());
    }
  }

  fn apply_update(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if unchanged {
        bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, ok, pk, new.cheap_clone());
        return;
      }
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, pk);
    }
    if let Some(nk) = new_key.as_deref() {
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, nk, pk, new.cheap_clone());
    }
  }

  fn apply_update_owned(
    txn: &mut Self::Txn,
    pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) where
    Row: CheapClone,
  {
    let pk = OwnedKeySlice::<Pk::Key>(pk);
    let old_key = extract_owned_key::<Row, E>(old);
    let new_key = extract_owned_key::<Row, E>(new);
    if let Some(ok) = old_key.as_deref() {
      let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
      if unchanged {
        bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, ok, &pk, new.cheap_clone());
        return;
      }
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, &pk);
    }
    if let Some(nk) = new_key.as_deref() {
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, nk, &pk, new.cheap_clone());
    }
  }

  fn remove(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row)
  where
    Row: CheapClone,
  {
    if let Some(ok) = extract_owned_key::<Row, E>(old) {
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok.as_slice(), pk);
    }
  }

  fn remove_owned(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if let Some(ok) = extract_owned_key::<Row, E>(old) {
      let pk = OwnedKeySlice::<Pk::Key>(pk);
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok.as_slice(), &pk);
    }
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

/// Single-threaded (`Rc`-backed) one-to-many secondary index mapping each extracted
/// `E::Key -> Bucket<Row>` with zero key encoding and zero atomic refcount overhead.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E> {
  /// Creates an empty single-threaded multi-value secondary index.
  pub const fn new() -> Self {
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
    self.trie.get(key.as_query_key())
  }

  /// Returns the number of rows indexed under exact `key` in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie.minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie.maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) indexed under exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) indexed under exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get(key.as_query_key()).and_then(Bucket::last)
  }

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> impl Iterator<Item = &Row> {
    self.trie.values().flat_map(Bucket::iter)
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> impl Iterator<Item = &Row> {
    self.trie.values_rev().flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<'a, Q>(&'a self, key: &Q) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .get(key.as_query_key())
      .into_iter()
      .flat_map(Bucket::iter)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<'a, Q>(
    &'a self,
    key: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .get(key.as_query_key())
      .into_iter()
      .flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .descendants_inclusive(prefix.as_query_key())
      .flat_map(Bucket::iter)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<'a, Q>(
    &'a self,
    prefix: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    self
      .trie
      .descendants_rev(q)
      .chain(self.trie.get(q))
      .flat_map(|b| b.iter().rev())
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<'a, Q>(
    &'a self,
    lower: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_lower_bound(lower.as_query_key())
      .flat_map(|(_, b)| b.iter())
  }

  /// Iterates over all rows having a key `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<'a, Q>(
    &'a self,
    upper: &Q,
  ) -> impl Iterator<Item = &'a Row> + use<'a, Row, E, Q>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie
      .seek_reverse_lower_bound(upper.as_query_key())
      .flat_map(|(_, b)| b.iter().rev())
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

/// Active write transaction handle for an [`unsync::MultiIndex`](MultiIndex).
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>> TableIndex<Row, Pk>
  for MultiIndex<Row, E>
{
  type Txn = MultiIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    MultiIndexTxn {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(&self, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(&self, _pk: &Pk::Key, _old: &Row, new: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(_txn: &Self::Txn, _pk: &Pk::Key, row: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(_txn: &Self::Txn, _pk: &Pk::Key, _old: &Row, new: &Row) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &Pk::Key, row: &Row)
  where
    Row: CheapClone,
  {
    let keys = collect_multi_keys::<Row, E>(row);
    for key in keys.iter() {
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, key, pk, row.cheap_clone());
    }
  }

  fn apply_insert_owned(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    let pk = OwnedKeySlice::<Pk::Key>(pk);
    let keys = collect_multi_keys::<Row, E>(row);
    for key in keys.iter() {
      bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, key, &pk, row.cheap_clone());
    }
  }

  fn apply_update(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    diff_multi_keys::<Row, E>(old, new, |op| match op {
      MultiKeyOp::Remove(ok) => bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, pk),
      MultiKeyOp::Insert(nk) => {
        bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, nk, pk, new.cheap_clone())
      }
    });
  }

  fn apply_update_owned(
    txn: &mut Self::Txn,
    pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) where
    Row: CheapClone,
  {
    let pk = OwnedKeySlice::<Pk::Key>(pk);
    diff_multi_keys::<Row, E>(old, new, |op| match op {
      MultiKeyOp::Remove(ok) => bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, &pk),
      MultiKeyOp::Insert(nk) => {
        bucket_txn_insert::<Row, Pk, _, _>(&mut txn.trie, nk, &pk, new.cheap_clone())
      }
    });
  }

  fn remove(txn: &mut Self::Txn, pk: &Pk::Key, old: &Row)
  where
    Row: CheapClone,
  {
    let keys = collect_multi_keys::<Row, E>(old);
    for ok in keys.iter() {
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, pk);
    }
  }

  fn remove_owned(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    let pk = OwnedKeySlice::<Pk::Key>(pk);
    let keys = collect_multi_keys::<Row, E>(old);
    for ok in keys.iter() {
      bucket_txn_remove::<Row, Pk, _, _>(&mut txn.trie, ok, &pk);
    }
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    Self {
      trie: txn.trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}
