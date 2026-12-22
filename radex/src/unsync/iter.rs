use core::{alloc::Allocator, fmt, iter::FusedIterator};
use std::alloc::Global;

use iradix::unsync::{Descendants, Range, RevDescendants, RevRange, RevValues, Values};

use super::{Bucket, BucketIter};

enum RowIterInner<'a, C, Row, A: Allocator> {
  Values(Values<'a, C, Row, A>),
  RevValues(RevValues<'a, C, Row, A>),
  Descendants(Descendants<'a, C, Row, A>),
  RevDescendants {
    inner: RevDescendants<'a, C, Row, A>,
    exact: Option<&'a Row>,
  },
  Range(Range<'a, C, Row, A>),
  RevRange(RevRange<'a, C, Row, A>),
}

/// Iterator over borrowed rows yielded by queries on [`unsync::Table`](super::Table),
/// [`unsync::TableTxn`](super::TableTxn), and [`unsync::UniqueIndex`](super::UniqueIndex).
///
/// The cursor borrows only the queried snapshot or transaction and retains no lifetimes from the
/// query key wrapper passed at construction time.
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct RowIter<'a, C, Row, A: Allocator = Global> {
  inner: RowIterInner<'a, C, Row, A>,
}

impl<'a, C, Row, A: Allocator> RowIter<'a, C, Row, A> {
  #[inline]
  pub(crate) const fn values(iter: Values<'a, C, Row, A>) -> Self {
    Self {
      inner: RowIterInner::Values(iter),
    }
  }

  #[inline]
  pub(crate) const fn values_rev(iter: RevValues<'a, C, Row, A>) -> Self {
    Self {
      inner: RowIterInner::RevValues(iter),
    }
  }

  #[inline]
  pub(crate) const fn descendants(iter: Descendants<'a, C, Row, A>) -> Self {
    Self {
      inner: RowIterInner::Descendants(iter),
    }
  }

  #[inline]
  pub(crate) const fn descendants_rev(
    inner: RevDescendants<'a, C, Row, A>,
    exact: Option<&'a Row>,
  ) -> Self {
    Self {
      inner: RowIterInner::RevDescendants { inner, exact },
    }
  }

  #[inline]
  pub(crate) const fn range(iter: Range<'a, C, Row, A>) -> Self {
    Self {
      inner: RowIterInner::Range(iter),
    }
  }

  #[inline]
  pub(crate) const fn range_rev(iter: RevRange<'a, C, Row, A>) -> Self {
    Self {
      inner: RowIterInner::RevRange(iter),
    }
  }
}

impl<'a, C, Row, A: Allocator + Clone> Iterator for RowIter<'a, C, Row, A>
where
  C: Ord + Clone,
{
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      RowIterInner::Values(iter) => iter.next(),
      RowIterInner::RevValues(iter) => iter.next(),
      RowIterInner::Descendants(iter) => iter.next(),
      RowIterInner::RevDescendants { inner, exact } => inner.next().or_else(|| exact.take()),
      RowIterInner::Range(iter) => iter.next().map(|(_, row)| row),
      RowIterInner::RevRange(iter) => iter.next().map(|(_, row)| row),
    }
  }
}

impl<C, Row, A: Allocator + Clone> FusedIterator for RowIter<'_, C, Row, A> where C: Ord + Clone {}

/// Iterator over borrowed rows matching an exact key in an
/// [`unsync::SecondaryIndex`](super::SecondaryIndex) or
/// [`unsync::MultiIndex`](super::MultiIndex).
///
/// The cursor borrows only the queried bucket (if present) and retains neither query lifetimes nor
/// index key-component types.
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ExactBucketIter<'a, Row, A: Allocator = Global> {
  inner: Option<BucketIter<'a, Row, A>>,
  reverse: bool,
}

impl<'a, Row, A: Allocator + Clone> ExactBucketIter<'a, Row, A> {
  #[inline]
  pub(crate) fn new(bucket: Option<&'a Bucket<Row, A>>, reverse: bool) -> Self {
    Self {
      inner: bucket.map(Bucket::iter),
      reverse,
    }
  }
}

impl<Row, A: Allocator + Clone> Clone for ExactBucketIter<'_, Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      inner: self.inner.clone(),
      reverse: self.reverse,
    }
  }
}

impl<Row: fmt::Debug, A: Allocator + Clone> fmt::Debug for ExactBucketIter<'_, Row, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_list().entries(self.clone()).finish()
  }
}

impl<'a, Row, A: Allocator + Clone> Iterator for ExactBucketIter<'a, Row, A> {
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    let iter = self.inner.as_mut()?;
    if self.reverse {
      iter.next_back()
    } else {
      iter.next()
    }
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match &self.inner {
      Some(iter) => iter.size_hint(),
      None => (0, Some(0)),
    }
  }
}

impl<Row, A: Allocator + Clone> DoubleEndedIterator for ExactBucketIter<'_, Row, A> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    let iter = self.inner.as_mut()?;
    if self.reverse {
      iter.next()
    } else {
      iter.next_back()
    }
  }
}

impl<Row, A: Allocator + Clone> ExactSizeIterator for ExactBucketIter<'_, Row, A> {
  #[inline]
  fn len(&self) -> usize {
    self.inner.as_ref().map_or(0, ExactSizeIterator::len)
  }
}

impl<Row, A: Allocator + Clone> FusedIterator for ExactBucketIter<'_, Row, A> {}

enum BucketSource<'a, C, Row, A: Allocator> {
  Values(Values<'a, C, Bucket<Row, A>, A>),
  RevValues(RevValues<'a, C, Bucket<Row, A>, A>),
  Descendants(Descendants<'a, C, Bucket<Row, A>, A>),
  RevDescendants {
    inner: RevDescendants<'a, C, Bucket<Row, A>, A>,
    exact: Option<&'a Bucket<Row, A>>,
  },
  Range(Range<'a, C, Bucket<Row, A>, A>),
  RevRange(RevRange<'a, C, Bucket<Row, A>, A>),
}

impl<'a, C, Row, A: Allocator + Clone> BucketSource<'a, C, Row, A>
where
  C: Ord + Clone,
{
  #[inline]
  fn next_bucket(&mut self) -> Option<&'a Bucket<Row, A>> {
    match self {
      Self::Values(iter) => iter.next(),
      Self::RevValues(iter) => iter.next(),
      Self::Descendants(iter) => iter.next(),
      Self::RevDescendants { inner, exact } => inner.next().or_else(|| exact.take()),
      Self::Range(iter) => iter.next().map(|(_, bucket)| bucket),
      Self::RevRange(iter) => iter.next().map(|(_, bucket)| bucket),
    }
  }
}

/// Iterator over borrowed rows flattened across buckets by queries on
/// [`unsync::SecondaryIndex`](super::SecondaryIndex) and
/// [`unsync::MultiIndex`](super::MultiIndex).
///
/// The cursor borrows only the queried snapshot and retains no lifetimes from the query key
/// wrapper passed at construction time.
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct BucketedIter<'a, C, Row, A: Allocator = Global> {
  source: BucketSource<'a, C, Row, A>,
  current: Option<BucketIter<'a, Row, A>>,
  reverse: bool,
}

impl<'a, C, Row, A: Allocator> BucketedIter<'a, C, Row, A> {
  #[inline]
  pub(crate) const fn values(iter: Values<'a, C, Bucket<Row, A>, A>) -> Self {
    Self {
      source: BucketSource::Values(iter),
      current: None,
      reverse: false,
    }
  }

  #[inline]
  pub(crate) const fn values_rev(iter: RevValues<'a, C, Bucket<Row, A>, A>) -> Self {
    Self {
      source: BucketSource::RevValues(iter),
      current: None,
      reverse: true,
    }
  }

  #[inline]
  pub(crate) const fn descendants(iter: Descendants<'a, C, Bucket<Row, A>, A>) -> Self {
    Self {
      source: BucketSource::Descendants(iter),
      current: None,
      reverse: false,
    }
  }

  #[inline]
  pub(crate) const fn descendants_rev(
    inner: RevDescendants<'a, C, Bucket<Row, A>, A>,
    exact: Option<&'a Bucket<Row, A>>,
  ) -> Self {
    Self {
      source: BucketSource::RevDescendants { inner, exact },
      current: None,
      reverse: true,
    }
  }

  #[inline]
  pub(crate) const fn range(iter: Range<'a, C, Bucket<Row, A>, A>) -> Self {
    Self {
      source: BucketSource::Range(iter),
      current: None,
      reverse: false,
    }
  }

  #[inline]
  pub(crate) const fn range_rev(iter: RevRange<'a, C, Bucket<Row, A>, A>) -> Self {
    Self {
      source: BucketSource::RevRange(iter),
      current: None,
      reverse: true,
    }
  }
}

impl<'a, C, Row, A: Allocator + Clone> Iterator for BucketedIter<'a, C, Row, A>
where
  C: Ord + Clone,
{
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    loop {
      if let Some(bucket) = &mut self.current {
        let item = if self.reverse {
          bucket.next_back()
        } else {
          bucket.next()
        };
        if item.is_some() {
          return item;
        }
        self.current = None;
      }
      let next_bucket = self.source.next_bucket()?;
      self.current = Some(next_bucket.iter());
    }
  }
}

impl<C, Row, A: Allocator + Clone> FusedIterator for BucketedIter<'_, C, Row, A> where C: Ord + Clone
{}
