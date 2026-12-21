use core::{fmt, iter::FusedIterator};

use cheap_clone::CheapClone;
use iradix::RadixKey;

use crate::{PrimaryKey, QueryKey};

/// Maximum number of rows kept in the flat sorted `Small` tier before promoting to a persistent
/// COW B-tree (`Tree`).
pub(crate) const SMALL_PROMOTE_THRESHOLD: usize = 64;

/// Low-water mark below/at which a `Tree` bucket demotes back to the flat sorted `Small` tier.
///
/// The hysteresis gap (`17..=64`) prevents promotion/demotion thrashing around the boundary.
pub(crate) const TREE_DEMOTE_THRESHOLD: usize = 16;

#[macro_use]
mod btree;
#[macro_use]
mod storage;

pub(crate) mod sync_core {
  mod btree {
    use std::sync::Arc;
    define_btree!(Arc);
  }
  use std::sync::Arc;
  define_bucket_core!(Arc);
}

pub(crate) mod unsync_core {
  mod btree {
    use std::rc::Rc;
    define_btree!(Rc);
  }
  use std::rc::Rc;
  define_bucket_core!(Rc);
}

/// Zero-encoding, `O(1)`-clone container for rows sharing the same key in a non-unique
/// [`SecondaryIndex`](crate::SecondaryIndex) or [`MultiIndex`](crate::MultiIndex).
///
/// Internally uses a three-tier layout to stay fast across both high-cardinality and
/// low-cardinality indexes:
/// 1. **Single** (`1` row): stored inline with zero extra container allocation.
/// 2. **Small** (`2..=64` rows): cache-local sorted `Arc<Vec<Row>>` mutated in place at refcount 1.
/// 3. **Tree** (`> 64` rows, hysteresis demotion at `<= 16`): watch-less persistent COW B-tree
///    providing `O(log N)` structural-sharing writes under live snapshots.
pub struct Bucket<Row> {
  core: sync_core::BucketCore<Row>,
}

impl<Row> Bucket<Row> {
  /// Creates a single-row bucket with zero extra container allocation.
  #[inline]
  pub const fn single(row: Row) -> Self {
    Self {
      core: sync_core::BucketCore::single(row),
    }
  }

  /// Returns the number of rows stored in this bucket in `O(1)` time.
  #[inline]
  pub fn len(&self) -> usize {
    self.core.len()
  }

  /// Returns `true` if this bucket contains no rows.
  #[inline]
  pub fn is_empty(&self) -> bool {
    self.core.is_empty()
  }

  /// Returns the smallest row in this bucket (by primary key).
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.core.first()
  }

  /// Returns the largest row in this bucket (by primary key).
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.core.last()
  }

  /// Returns an iterator over every row stored in this bucket, ordered by primary key.
  #[inline]
  pub fn iter(&self) -> BucketIter<'_, Row> {
    BucketIter {
      core: self.core.iter(),
    }
  }

  /// Looks up a row inside this bucket by primary key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Pk, Q>(&self, pk: &Q) -> Option<&Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.core.get::<Pk, _>(pk.as_query_key())
  }

  /// Inserts or replaces `row` inside this bucket, maintaining primary-key order.
  ///
  /// Takes `self` by value so `Arc::make_mut` mutates in place without cloning when no older
  /// snapshot shares the backing storage.
  #[inline]
  pub fn insert<Pk, Q>(self, pk: &Q, row: Row) -> Self
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    Self {
      core: self.core.insert::<Pk, _>(pk.as_query_key(), row),
    }
  }

  /// Removes the row matching `pk` (using any compatible [`QueryKey`]) from this bucket,
  /// demoting tiers as needed or returning `None` if the bucket becomes empty.
  #[inline]
  pub fn remove<Pk, Q>(self, pk: &Q) -> Option<Self>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    self
      .core
      .remove::<Pk, _>(pk.as_query_key())
      .map(|core| Self { core })
  }

  #[inline]
  pub(crate) fn contains_pk<Pk>(&self, pk: &[<Pk::Key as RadixKey>::Owned]) -> bool
  where
    Pk: PrimaryKey<Row>,
  {
    self.core.get::<Pk, _>(pk).is_some()
  }

  #[inline]
  pub(crate) fn into_single(self) -> Option<Row> {
    self.core.into_single()
  }
}

pub(crate) struct BucketScratch<Row> {
  core: sync_core::BucketScratchCore<Row>,
}

impl<Row> BucketScratch<Row> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      core: sync_core::BucketScratchCore::new(),
    }
  }

  #[inline]
  pub(crate) fn set_bucket(&mut self, bucket: Bucket<Row>) {
    self.core.set_bucket(bucket.core);
  }

  #[inline]
  pub(crate) fn take_bucket(&mut self) -> Option<Bucket<Row>> {
    self.core.take_bucket().map(|core| Bucket { core })
  }

  #[inline]
  pub(crate) fn insert_in_place<Pk, K>(&mut self, pk: &K, row: &Row) -> Option<Row>
  where
    Pk: PrimaryKey<Row>,
    K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
    Row: CheapClone,
  {
    self.core.insert_in_place::<Pk, K>(pk, row)
  }

  #[inline]
  pub(crate) fn remove_in_place<Pk, K>(&mut self, pk: &K) -> Option<Row>
  where
    Pk: PrimaryKey<Row>,
    K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
    Row: CheapClone,
  {
    self.core.remove_in_place::<Pk, K>(pk)
  }

  #[cfg(feature = "std")]
  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.core.is_empty()
  }

  #[cfg(feature = "std")]
  #[inline]
  pub(crate) fn drop_isolated(&mut self, first_panic: &mut Option<crate::PanicPayload>) {
    self.core.drop_isolated(first_panic);
  }
}

impl<Row: CheapClone> Clone for Bucket<Row> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      core: self.core.clone(),
    }
  }
}

impl<Row: CheapClone> CheapClone for Bucket<Row> {}

impl<'a, Row> IntoIterator for &'a Bucket<Row> {
  type Item = &'a Row;
  type IntoIter = BucketIter<'a, Row>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Iterator over rows stored in a [`Bucket`].
pub struct BucketIter<'a, Row> {
  core: sync_core::BucketIterCore<'a, Row>,
}

impl<Row> Clone for BucketIter<'_, Row> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      core: self.core.clone(),
    }
  }
}

impl<Row: fmt::Debug> fmt::Debug for BucketIter<'_, Row> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_list().entries(self.clone()).finish()
  }
}

impl<'a, Row> Iterator for BucketIter<'a, Row> {
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    self.core.next()
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    self.core.size_hint()
  }
}

impl<Row> DoubleEndedIterator for BucketIter<'_, Row> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    self.core.next_back()
  }
}

impl<Row> ExactSizeIterator for BucketIter<'_, Row> {}
impl<Row> FusedIterator for BucketIter<'_, Row> {}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BucketTier {
  Single,
  Small,
  Tree,
}

#[cfg(test)]
impl<Row> Bucket<Row> {
  pub(crate) fn tier(&self) -> BucketTier {
    self.core.tier()
  }

  pub(crate) fn assert_invariants<Pk>(&self)
  where
    Pk: PrimaryKey<Row>,
  {
    self.core.assert_invariants::<Pk>();
  }

  pub(crate) fn tree_height(&self) -> Option<usize> {
    self.core.tree_height()
  }

  pub(crate) fn shares_root_with(&self, other: &Self) -> bool {
    self.core.shares_root_with(&other.core)
  }

  pub(crate) fn shared_root_child_count(&self, other: &Self) -> usize {
    self.core.shared_root_child_count(&other.core)
  }
}

#[cfg(test)]
mod tests;
