use alloc::{sync::Arc, vec::Vec};
use core::slice;

use crate::PrimaryKey;

enum BucketInner<Row> {
  /// High-cardinality fast path: a single row with zero extra heap container allocation.
  Single(Arc<Row>),
  /// Multi-row path: rows sharing the same secondary key, kept ordered by primary key.
  #[allow(dead_code)] // Constructed by `Bucket::insert` once implemented.
  Many(Arc<Vec<Arc<Row>>>),
}

/// Zero-encoding, `O(1)`-clone container for rows sharing the same key in a non-unique
/// [`SecondaryIndex`](crate::SecondaryIndex) or [`MultiIndex`](crate::MultiIndex).
///
/// Single-row keys store the `Arc<Row>` inline without allocating an inner collection or
/// secondary watch slot; multi-row keys promote to a copy-on-write sorted container.
pub struct Bucket<Row> {
  inner: BucketInner<Row>,
}

impl<Row> Bucket<Row> {
  /// Creates a single-row bucket with zero extra container allocation.
  #[inline]
  pub const fn single(row: Arc<Row>) -> Self {
    Self {
      inner: BucketInner::Single(row),
    }
  }

  /// Returns the number of rows stored in this bucket in `O(1)` time.
  #[inline]
  pub fn len(&self) -> usize {
    match &self.inner {
      BucketInner::Single(_) => 1,
      BucketInner::Many(rows) => rows.len(),
    }
  }

  /// Returns `true` if this bucket contains no rows.
  #[inline]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns an iterator over every row stored in this bucket.
  #[inline]
  pub fn iter(&self) -> BucketIter<'_, Row> {
    match &self.inner {
      BucketInner::Single(row) => BucketIter {
        inner: BucketIterInner::Single(Some(row)),
      },
      BucketInner::Many(rows) => BucketIter {
        inner: BucketIterInner::Many(rows.iter()),
      },
    }
  }

  /// Inserts or replaces `row` inside this bucket, ordered by `Pk`.
  pub fn insert<Pk>(&self, _pk: &Pk::Key, _row: Arc<Row>) -> Self
  where
    Pk: PrimaryKey<Row>,
  {
    todo!("Bucket::insert: promote Single -> Many or COW-insert ordered by Pk")
  }

  /// Removes the row matching `pk` from this bucket, returning `None` if the bucket becomes empty.
  pub fn remove<Pk>(&self, _pk: &Pk::Key) -> Option<Self>
  where
    Pk: PrimaryKey<Row>,
  {
    todo!("Bucket::remove: remove matching row by Pk and demote or return None when empty")
  }
}

impl<Row> Clone for Bucket<Row> {
  #[inline]
  fn clone(&self) -> Self {
    let inner = match &self.inner {
      BucketInner::Single(row) => BucketInner::Single(Arc::clone(row)),
      BucketInner::Many(rows) => BucketInner::Many(Arc::clone(rows)),
    };
    Self { inner }
  }
}

impl<'a, Row> IntoIterator for &'a Bucket<Row> {
  type Item = &'a Arc<Row>;
  type IntoIter = BucketIter<'a, Row>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

enum BucketIterInner<'a, Row> {
  Single(Option<&'a Arc<Row>>),
  Many(slice::Iter<'a, Arc<Row>>),
}

/// Iterator over rows stored in a [`Bucket`].
pub struct BucketIter<'a, Row> {
  inner: BucketIterInner<'a, Row>,
}

impl<'a, Row> Iterator for BucketIter<'a, Row> {
  type Item = &'a Arc<Row>;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      BucketIterInner::Single(slot) => slot.take(),
      BucketIterInner::Many(iter) => iter.next(),
    }
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match &self.inner {
      BucketIterInner::Single(slot) => {
        let n = usize::from(slot.is_some());
        (n, Some(n))
      }
      BucketIterInner::Many(iter) => iter.size_hint(),
    }
  }
}

impl<Row> DoubleEndedIterator for BucketIter<'_, Row> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      BucketIterInner::Single(slot) => slot.take(),
      BucketIterInner::Many(iter) => iter.next_back(),
    }
  }
}

impl<Row> ExactSizeIterator for BucketIter<'_, Row> {}

#[cfg(test)]
mod tests {
  use alloc::{sync::Arc, vec::Vec};

  use super::Bucket;

  #[test]
  fn single_bucket_iter_and_clone() {
    let row = Arc::new(42u64);
    let bucket = Bucket::single(Arc::clone(&row));
    let cloned = bucket.clone();

    assert_eq!(bucket.len(), 1);
    assert!(!bucket.is_empty());
    let collected: Vec<u64> = cloned.iter().map(|r| **r).collect();
    assert_eq!(collected, alloc::vec![42]);
  }
}
