use core::{cmp::Ordering, slice};
use std::{sync::Arc, vec, vec::Vec};

use cheap_clone::CheapClone;

use crate::{
  PrimaryKey, QueryKey,
  key::{cmp_radix_keys, eq_radix_keys},
};

enum BucketInner<Row> {
  /// High-cardinality fast path: a single row stored inline with zero extra container allocation.
  Single(Row),
  /// Multi-row path: rows sharing the same secondary key, kept ordered by primary key.
  Many(Arc<Vec<Row>>),
}

/// Zero-encoding, `O(1)`-clone container for rows sharing the same key in a non-unique
/// [`SecondaryIndex`](crate::SecondaryIndex) or [`MultiIndex`](crate::MultiIndex).
///
/// Single-row keys store `Row` inline without allocating an inner collection or secondary watch
/// slot; multi-row keys promote to a copy-on-write sorted container (`Arc::make_mut` mutates in
/// place at refcount 1 within a transaction).
pub struct Bucket<Row> {
  inner: BucketInner<Row>,
}

impl<Row> Bucket<Row> {
  /// Creates a single-row bucket with zero extra container allocation.
  #[inline]
  pub const fn single(row: Row) -> Self {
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

  /// Returns an iterator over every row stored in this bucket, ordered by primary key.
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

  /// Looks up a row inside this bucket by primary key using any compatible [`QueryKey`].
  pub fn get<Pk, Q>(&self, pk: &Q) -> Option<&Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    match &self.inner {
      BucketInner::Single(existing) => {
        let existing_pk = Pk::extract(existing);
        eq_radix_keys(&*existing_pk, pk).then_some(existing)
      }
      BucketInner::Many(rows) => rows
        .binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        })
        .ok()
        .map(|idx| &rows[idx]),
    }
  }

  /// Inserts or replaces `row` inside this bucket, maintaining primary-key order.
  ///
  /// Takes `self` by value so `Arc::make_mut` mutates in place without cloning when no older
  /// snapshot shares the backing `Vec`.
  pub fn insert<Pk, Q>(self, pk: &Q, row: Row) -> Self
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    match self.inner {
      BucketInner::Single(existing) => {
        let ord = {
          let existing_pk = Pk::extract(&existing);
          cmp_radix_keys(&*existing_pk, pk)
        };
        match ord {
          Ordering::Equal => Self::single(row),
          Ordering::Less => Self {
            inner: BucketInner::Many(Arc::new(vec![existing, row])),
          },
          Ordering::Greater => Self {
            inner: BucketInner::Many(Arc::new(vec![row, existing])),
          },
        }
      }
      BucketInner::Many(mut rows) => {
        let vec = Arc::make_mut(&mut rows);
        match vec.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        }) {
          Ok(idx) => vec[idx] = row,
          Err(idx) => vec.insert(idx, row),
        }
        Self {
          inner: BucketInner::Many(rows),
        }
      }
    }
  }

  /// Removes the row matching `pk` (using any compatible [`QueryKey`]) from this bucket, demoting
  /// `Many` of length 1 back to `Single` or returning `None` if the bucket becomes empty.
  pub fn remove<Pk, Q>(self, pk: &Q) -> Option<Self>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    match self.inner {
      BucketInner::Single(existing) => {
        let matches = {
          let existing_pk = Pk::extract(&existing);
          eq_radix_keys(&*existing_pk, pk)
        };
        if matches {
          None
        } else {
          Some(Self::single(existing))
        }
      }
      BucketInner::Many(mut rows) => {
        let found = rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        });
        let Ok(idx) = found else {
          return Some(Self {
            inner: BucketInner::Many(rows),
          });
        };
        let vec = Arc::make_mut(&mut rows);
        vec.remove(idx);
        match vec.len() {
          0 => None,
          1 => vec.pop().map(Self::single),
          _ => Some(Self {
            inner: BucketInner::Many(rows),
          }),
        }
      }
    }
  }
}

impl<Row: CheapClone> Clone for Bucket<Row> {
  #[inline]
  fn clone(&self) -> Self {
    let inner = match &self.inner {
      BucketInner::Single(row) => BucketInner::Single(row.cheap_clone()),
      BucketInner::Many(rows) => BucketInner::Many(Arc::clone(rows)),
    };
    Self { inner }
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

enum BucketIterInner<'a, Row> {
  Single(Option<&'a Row>),
  Many(slice::Iter<'a, Row>),
}

/// Iterator over rows stored in a [`Bucket`].
pub struct BucketIter<'a, Row> {
  inner: BucketIterInner<'a, Row>,
}

impl<'a, Row> Iterator for BucketIter<'a, Row> {
  type Item = &'a Row;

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
mod tests;
