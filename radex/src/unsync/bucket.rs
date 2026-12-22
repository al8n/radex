use core::{alloc::Allocator, fmt, iter::FusedIterator};
use std::alloc::Global;

use cheap_clone::CheapClone;
use iradix::RadixKey;

use crate::{PrimaryKey, QueryKey, bucket::unsync_core};

/// Single-threaded (non-atomic), zero-encoding, `O(1)`-clone container for rows sharing the same
/// key in a non-unique [`unsync::SecondaryIndex`](super::SecondaryIndex) or
/// [`unsync::MultiIndex`](super::MultiIndex).
///
/// Uses the same three-tier (`Single` / `Small` / `Tree`) allocator-aware layout as
/// [`crate::Bucket`] with non-atomic reference counts instead of atomic ones.
pub struct Bucket<Row, A: Allocator = Global> {
  core: unsync_core::BucketCore<Row, A>,
}

impl<Row> Bucket<Row, Global> {
  /// Creates a single-row bucket using the global allocator with zero extra container allocation.
  #[inline]
  pub const fn single(row: Row) -> Self {
    Self::single_in(row, Global)
  }
}

impl<Row, A: Allocator> Bucket<Row, A> {
  /// Creates a single-row bucket backed by `alloc` with zero extra container allocation.
  #[inline]
  pub const fn single_in(row: Row, alloc: A) -> Self {
    Self {
      core: unsync_core::BucketCore::single_in(row, alloc),
    }
  }

  /// Returns a reference to the allocator used by this bucket.
  #[inline]
  pub fn allocator(&self) -> &A {
    self.core.allocator()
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

  /// Looks up a row inside this bucket by primary key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Pk, Q>(&self, pk: &Q) -> Option<&Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.core.get::<Pk, _>(pk.as_query_key())
  }
}

impl<Row, A: Allocator + Clone> Bucket<Row, A> {
  /// Returns an iterator over every row stored in this bucket, ordered by primary key.
  #[inline]
  pub fn iter(&self) -> BucketIter<'_, Row, A> {
    BucketIter {
      core: self.core.iter(),
    }
  }
  /// Inserts or replaces `row` inside this bucket, maintaining primary-key order.
  ///
  /// Takes `self` by value so uniquely owned storage mutates in place without cloning when no
  /// older snapshot shares the backing allocation.
  #[inline]
  pub fn insert<Pk, Q>(self, pk: &Q, row: Row) -> Self
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    self.insert_key::<Pk, _>(pk.as_query_key(), row)
  }

  #[inline]
  pub(crate) fn insert_key<Pk, K>(self, pk: &K, row: Row) -> Self
  where
    Pk: PrimaryKey<Row>,
    K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
    Row: CheapClone,
  {
    Self {
      core: self.core.insert::<Pk, K>(pk, row),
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
    self.remove_key::<Pk, _>(pk.as_query_key())
  }

  #[inline]
  pub(crate) fn remove_key<Pk, K>(self, pk: &K) -> Option<Self>
  where
    Pk: PrimaryKey<Row>,
    K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
    Row: CheapClone,
  {
    self.core.remove::<Pk, K>(pk).map(|core| Self { core })
  }
}

impl<Row: CheapClone, A: Allocator + Clone> Clone for Bucket<Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      core: self.core.clone(),
    }
  }
}

impl<Row: CheapClone, A: Allocator + Clone> CheapClone for Bucket<Row, A> {}

impl<'a, Row, A: Allocator + Clone> IntoIterator for &'a Bucket<Row, A> {
  type Item = &'a Row;
  type IntoIter = BucketIter<'a, Row, A>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Iterator over rows stored in an [`unsync::Bucket`](Bucket).
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct BucketIter<'a, Row, A: Allocator = Global> {
  core: unsync_core::BucketIterCore<'a, Row, A>,
}

impl<Row, A: Allocator + Clone> Clone for BucketIter<'_, Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      core: self.core.clone(),
    }
  }
}

impl<Row: fmt::Debug, A: Allocator + Clone> fmt::Debug for BucketIter<'_, Row, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_list().entries(self.clone()).finish()
  }
}

impl<'a, Row, A: Allocator + Clone> Iterator for BucketIter<'a, Row, A> {
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    self.core.next()
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    self.core.size_hint()
  }

  #[inline]
  fn count(self) -> usize {
    self.core.count()
  }

  #[inline]
  fn last(self) -> Option<Self::Item> {
    self.core.last()
  }

  #[inline]
  fn fold<B, F>(self, init: B, f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    self.core.fold(init, f)
  }
}

impl<Row, A: Allocator + Clone> DoubleEndedIterator for BucketIter<'_, Row, A> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    self.core.next_back()
  }

  #[inline]
  fn rfold<B, F>(self, init: B, f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    self.core.rfold(init, f)
  }
}

impl<Row, A: Allocator + Clone> ExactSizeIterator for BucketIter<'_, Row, A> {}
impl<Row, A: Allocator + Clone> FusedIterator for BucketIter<'_, Row, A> {}

#[cfg(test)]
impl<Row, A: Allocator> Bucket<Row, A> {
  pub(crate) fn tier(&self) -> crate::bucket::BucketTier {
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
