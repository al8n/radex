use core::{alloc::Allocator, cmp::Ordering, marker::PhantomData};
use std::{alloc::Global, vec::Vec};

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::{Bucket, BucketedIter, ExactBucketIter, RowIter};
use crate::{
  Error, KeyExtractor, MultiKeyExtractor, PrimaryKey, QueryKey, TableIndex,
  index::{
    MultiKeyOp, OwnedKeySet, collect_multi_keys_into, diff_multi_keys_into, extract_owned_key,
    index_txn_invalidated,
  },
  key::{cmp_owned_to_key, fill_owned_key, trim_scratch},
};

/// Single-threaded (`Rc`-backed) unique secondary index mapping `E::Key -> Row` directly over
/// `iradix::unsync::Radix` with zero key encoding and zero atomic refcount overhead.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E, Global> {
  /// Creates an empty single-threaded unique secondary index using the global allocator.
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> UniqueIndex<Row, E, A> {
  /// Creates an empty single-threaded unique secondary index backed by `alloc`.
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row, A> {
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

  /// Returns the row whose indexed key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie.get_ancestor(key.as_query_key())
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> UniqueIndex<Row, E, A> {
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
  pub fn iter(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    RowIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    RowIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    RowIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending key order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> Clone for UniqueIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> CheapClone for UniqueIndex<Row, E, A> {}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: KeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a UniqueIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = RowIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for an [`unsync::UniqueIndex`](UniqueIndex).
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Row, A>,
  key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  alt_key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> UniqueIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for UniqueIndex<Row, E, A>
{
  type Txn = UniqueIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    UniqueIndexTxn {
      trie: self.trie.clone(),
      key_buf: Vec::new_in(alloc.clone()),
      alt_key_buf: Vec::new_in(alloc),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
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

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let old_key = extract_owned_key::<Row, E, _>(old, self.trie.allocator());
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

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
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

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
    let old_key = extract_owned_key::<Row, E, _>(old, txn.trie.allocator());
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

  #[inline]
  fn apply_insert(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let UniqueIndexTxn { trie, key_buf, .. } = txn;
      let has_key = if let Some(key) = E::extract(row) {
        fill_owned_key(key_buf, &*key);
        true
      } else {
        false
      };
      if has_key {
        trie.insert(key_buf.as_slice(), row.cheap_clone());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn apply_update(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      enum UniqueUpdateAction {
        None,
        RemoveOld,
        ReplaceInKeyBuf,
        RemoveOldAndInsertAlt,
      }

      let UniqueIndexTxn {
        trie,
        key_buf,
        alt_key_buf,
        ..
      } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      let action = if let Some(nk) = E::extract(new) {
        if !has_old {
          fill_owned_key(key_buf, &*nk);
          UniqueUpdateAction::ReplaceInKeyBuf
        } else if cmp_owned_to_key(key_buf, &*nk) == Ordering::Equal {
          UniqueUpdateAction::ReplaceInKeyBuf
        } else {
          fill_owned_key(alt_key_buf, &*nk);
          UniqueUpdateAction::RemoveOldAndInsertAlt
        }
      } else if has_old {
        UniqueUpdateAction::RemoveOld
      } else {
        UniqueUpdateAction::None
      };
      match action {
        UniqueUpdateAction::None => {}
        UniqueUpdateAction::RemoveOld => {
          trie.remove(key_buf.as_slice());
        }
        UniqueUpdateAction::ReplaceInKeyBuf => {
          trie.insert(key_buf.as_slice(), new.cheap_clone());
        }
        UniqueUpdateAction::RemoveOldAndInsertAlt => {
          trie.remove(key_buf.as_slice());
          trie.insert(alt_key_buf.as_slice(), new.cheap_clone());
        }
      }
      trim_scratch(key_buf);
      trim_scratch(alt_key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn remove(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let UniqueIndexTxn { trie, key_buf, .. } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      if has_old {
        trie.remove(key_buf.as_slice());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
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
fn bucket_txn_insert<Row, Pk, K, A>(
  trie: &mut Radix<K::Owned, Bucket<Row, A>, A>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
  row: Row,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
  A: Allocator + Clone,
{
  let next = match trie.remove(key) {
    Some(bucket) => bucket.insert_key::<Pk, _>(pk, row),
    None => Bucket::single_in(row, trie.allocator().clone()),
  };
  trie.insert(key, next);
}

#[inline]
fn bucket_txn_remove<Row, Pk, K, A>(
  trie: &mut Radix<K::Owned, Bucket<Row, A>, A>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
  A: Allocator + Clone,
{
  if let Some(bucket) = trie.remove(key)
    && let Some(remaining) = bucket.remove_key::<Pk, _>(pk)
  {
    trie.insert(key, remaining);
  }
}

/// Single-threaded (`Rc`-backed) non-unique secondary index mapping `E::Key -> Bucket<Row, A>`
/// with zero key encoding and zero atomic refcount overhead.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E, Global> {
  /// Creates an empty single-threaded non-unique secondary index using the global allocator.
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> SecondaryIndex<Row, E, A> {
  /// Creates an empty single-threaded non-unique secondary index backed by `alloc`.
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row, A>>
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
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> SecondaryIndex<Row, E, A> {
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

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(
    &self,
    prefix: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(
    &self,
    lower: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> Clone for SecondaryIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>, A: Allocator + Clone> CheapClone for SecondaryIndex<Row, E, A> {}

impl<Row, E: KeyExtractor<Row>> Default for SecondaryIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: KeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a SecondaryIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = BucketedIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for an [`unsync::SecondaryIndex`](SecondaryIndex).
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  alt_key_buf: Vec<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: KeyExtractor<Row>, A: Allocator> SecondaryIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E, A>
{
  type Txn = SecondaryIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    SecondaryIndexTxn {
      trie: self.trie.clone(),
      key_buf: Vec::new_in(alloc.clone()),
      alt_key_buf: Vec::new_in(alloc),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn { trie, key_buf, .. } = txn;
      let has_key = if let Some(key) = E::extract(row) {
        fill_owned_key(key_buf, &*key);
        true
      } else {
        false
      };
      if has_key {
        bucket_txn_insert::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk, row.cheap_clone());
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn {
        trie,
        key_buf,
        alt_key_buf,
        ..
      } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      let has_new = if let Some(nk) = E::extract(new) {
        fill_owned_key(alt_key_buf, &*nk);
        true
      } else {
        false
      };
      if has_old {
        if has_new && key_buf.as_slice() == alt_key_buf.as_slice() {
          bucket_txn_insert::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk, new.cheap_clone());
        } else {
          bucket_txn_remove::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk);
          if has_new {
            bucket_txn_insert::<Row, Pk, _, A>(trie, alt_key_buf.as_slice(), pk, new.cheap_clone());
          }
        }
      } else if has_new {
        bucket_txn_insert::<Row, Pk, _, A>(trie, alt_key_buf.as_slice(), pk, new.cheap_clone());
      }
      trim_scratch(key_buf);
      trim_scratch(alt_key_buf);
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let SecondaryIndexTxn { trie, key_buf, .. } = txn;
      let has_old = if let Some(ok) = E::extract(old) {
        fill_owned_key(key_buf, &*ok);
        true
      } else {
        false
      };
      if has_old {
        bucket_txn_remove::<Row, Pk, _, A>(trie, key_buf.as_slice(), pk);
      }
      trim_scratch(key_buf);
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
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
/// `E::Key -> Bucket<Row, A>` with zero key encoding and zero atomic refcount overhead.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E, Global> {
  /// Creates an empty single-threaded multi-value secondary index using the global allocator.
  #[inline]
  pub const fn new() -> Self {
    Self::new_in(Global)
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator> MultiIndex<Row, E, A> {
  /// Creates an empty single-threaded multi-value secondary index backed by `alloc`.
  #[inline]
  pub const fn new_in(alloc: A) -> Self {
    Self {
      trie: Radix::new_in(alloc),
      _marker: PhantomData,
    }
  }

  /// Returns a reference to the allocator used by this index.
  #[inline]
  pub const fn allocator(&self) -> &A {
    self.trie.allocator()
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
  pub const fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    &self.trie
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row, A>>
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
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> MultiIndex<Row, E, A> {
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

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values(self.trie.values())
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A> {
    BucketedIter::values_rev(self.trie.values_rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), false)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie.get(key.as_query_key()), true)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie.descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(
    &self,
    prefix: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    BucketedIter::descendants_rev(self.trie.descendants_rev(q), self.trie.get(q))
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(
    &self,
    lower: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie.seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows having a key `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row, A>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(self.trie.seek_reverse_lower_bound(upper.as_query_key()))
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> Clone for MultiIndex<Row, E, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: self.trie.clone(),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> CheapClone for MultiIndex<Row, E, A> {}

impl<Row, E: MultiKeyExtractor<Row>> Default for MultiIndex<Row, E, Global> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<'a, Row, E: MultiKeyExtractor<Row>, A: Allocator + Clone> IntoIterator
  for &'a MultiIndex<Row, E, A>
{
  type Item = &'a Row;
  type IntoIter = BucketedIter<'a, <E::Key as RadixKey>::Owned, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Active write transaction handle for an [`unsync::MultiIndex`](MultiIndex).
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>, A: Allocator = Global> {
  trie: Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A>,
  new_set: OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  removed_set: OwnedKeySet<<E::Key as RadixKey>::Owned, A>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

impl<Row, E: MultiKeyExtractor<Row>, A: Allocator> MultiIndexTxn<Row, E, A> {
  /// Returns a reference to the allocator used by this index transaction.
  #[inline]
  pub const fn allocator(&self) -> &A {
    if self.invalidated {
      index_txn_invalidated();
    }
    self.trie.allocator()
  }

  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row, A>, A> {
    if self.invalidated {
      index_txn_invalidated();
    }
    &self.trie
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>, A: Allocator + Clone> TableIndex<Row, Pk>
  for MultiIndex<Row, E, A>
{
  type Txn = MultiIndexTxn<Row, E, A>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  const __SUPPORTS_BULK_CLEAR: bool = true;
  const __NEEDS_PK_FOR_CLEAN_VALIDATION: bool = false;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let alloc = self.trie.allocator().clone();
    MultiIndexTxn {
      trie: self.trie.clone(),
      new_set: OwnedKeySet::new_in(alloc.clone()),
      removed_set: OwnedKeySet::new_in(alloc),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn { trie, new_set, .. } = txn;
      collect_multi_keys_into::<Row, E, A>(row, new_set);
      for key in new_set.iter() {
        bucket_txn_insert::<Row, Pk, _, A>(trie, key, pk, row.cheap_clone());
      }
      new_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn {
        trie,
        new_set,
        removed_set,
        ..
      } = txn;
      diff_multi_keys_into::<Row, E, A>(old, new, new_set, removed_set, |op| match op {
        MultiKeyOp::Remove(ok) => bucket_txn_remove::<Row, Pk, _, A>(trie, ok, pk),
        MultiKeyOp::Insert(nk) => {
          bucket_txn_insert::<Row, Pk, _, A>(trie, nk, pk, new.cheap_clone())
        }
      });
      new_set.trim_scratch();
      removed_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    {
      let MultiIndexTxn { trie, new_set, .. } = txn;
      collect_multi_keys_into::<Row, E, A>(old, new_set);
      for ok in new_set.iter() {
        bucket_txn_remove::<Row, Pk, _, A>(trie, ok, pk);
      }
      new_set.trim_scratch();
    }
    txn.invalidated = false;
  }

  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    if txn.invalidated {
      index_txn_invalidated();
    }
    txn.invalidated = true;
    txn.trie.clear();
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    Self {
      trie: txn.trie,
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}
