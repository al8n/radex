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

impl<C: Clone, Row, A: Allocator + Clone> Clone for RowIter<'_, C, Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      inner: match &self.inner {
        RowIterInner::Values(iter) => RowIterInner::Values(iter.clone()),
        RowIterInner::RevValues(iter) => RowIterInner::RevValues(iter.clone()),
        RowIterInner::Descendants(iter) => RowIterInner::Descendants(iter.clone()),
        RowIterInner::RevDescendants { inner, exact } => RowIterInner::RevDescendants {
          inner: inner.clone(),
          exact: *exact,
        },
        RowIterInner::Range(iter) => RowIterInner::Range(iter.clone()),
        RowIterInner::RevRange(iter) => RowIterInner::RevRange(iter.clone()),
      },
    }
  }
}

impl<C: Ord + Clone, Row: fmt::Debug, A: Allocator + Clone> fmt::Debug for RowIter<'_, C, Row, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_list().entries(self.clone()).finish()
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

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match &self.inner {
      RowIterInner::Values(iter) => iter.size_hint(),
      RowIterInner::RevValues(iter) => iter.size_hint(),
      RowIterInner::Descendants(iter) => iter.size_hint(),
      RowIterInner::RevDescendants { inner, exact } => {
        let (lo, hi) = inner.size_hint();
        let extra = usize::from(exact.is_some());
        (
          lo.saturating_add(extra),
          hi.and_then(|h| h.checked_add(extra)),
        )
      }
      RowIterInner::Range(iter) => iter.size_hint(),
      RowIterInner::RevRange(iter) => iter.size_hint(),
    }
  }

  #[inline]
  fn count(self) -> usize {
    match self.inner {
      RowIterInner::Values(iter) => iter.count(),
      RowIterInner::RevValues(iter) => iter.count(),
      RowIterInner::Descendants(iter) => iter.count(),
      RowIterInner::RevDescendants { inner, exact } => inner.count() + usize::from(exact.is_some()),
      RowIterInner::Range(iter) => iter.count(),
      RowIterInner::RevRange(iter) => iter.count(),
    }
  }

  #[inline]
  fn last(self) -> Option<Self::Item> {
    match self.inner {
      RowIterInner::Values(iter) => iter.last(),
      RowIterInner::RevValues(iter) => iter.last(),
      RowIterInner::Descendants(iter) => iter.last(),
      RowIterInner::RevDescendants { inner, exact } => exact.or_else(|| inner.last()),
      RowIterInner::Range(iter) => iter.last().map(|(_, row)| row),
      RowIterInner::RevRange(iter) => iter.last().map(|(_, row)| row),
    }
  }

  #[inline]
  fn fold<B, F>(self, init: B, mut f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    match self.inner {
      RowIterInner::Values(iter) => iter.fold(init, f),
      RowIterInner::RevValues(iter) => iter.fold(init, f),
      RowIterInner::Descendants(iter) => iter.fold(init, f),
      RowIterInner::RevDescendants { inner, exact } => {
        let acc = inner.fold(init, &mut f);
        if let Some(row) = exact {
          f(acc, row)
        } else {
          acc
        }
      }
      RowIterInner::Range(iter) => iter.fold(init, move |acc, (_, row)| f(acc, row)),
      RowIterInner::RevRange(iter) => iter.fold(init, move |acc, (_, row)| f(acc, row)),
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

  #[inline]
  fn count(self) -> usize {
    self.len()
  }

  #[inline]
  fn last(mut self) -> Option<Self::Item> {
    self.next_back()
  }

  #[inline]
  fn fold<B, F>(self, init: B, f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    match self.inner {
      Some(iter) if self.reverse => iter.rfold(init, f),
      Some(iter) => iter.fold(init, f),
      None => init,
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

  #[inline]
  fn rfold<B, F>(self, init: B, f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    match self.inner {
      Some(iter) if self.reverse => iter.fold(init, f),
      Some(iter) => iter.rfold(init, f),
      None => init,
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

impl<C: Clone, Row, A: Allocator + Clone> Clone for BucketSource<'_, C, Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    match self {
      Self::Values(iter) => Self::Values(iter.clone()),
      Self::RevValues(iter) => Self::RevValues(iter.clone()),
      Self::Descendants(iter) => Self::Descendants(iter.clone()),
      Self::RevDescendants { inner, exact } => Self::RevDescendants {
        inner: inner.clone(),
        exact: *exact,
      },
      Self::Range(iter) => Self::Range(iter.clone()),
      Self::RevRange(iter) => Self::RevRange(iter.clone()),
    }
  }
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

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match self {
      Self::Values(iter) => iter.size_hint(),
      Self::RevValues(iter) => iter.size_hint(),
      Self::Descendants(iter) => iter.size_hint(),
      Self::RevDescendants { inner, exact } => {
        let (lo, hi) = inner.size_hint();
        let extra = usize::from(exact.is_some());
        (
          lo.saturating_add(extra),
          hi.and_then(|h| h.checked_add(extra)),
        )
      }
      Self::Range(iter) => iter.size_hint(),
      Self::RevRange(iter) => iter.size_hint(),
    }
  }

  #[inline]
  fn last_bucket(self) -> Option<&'a Bucket<Row, A>> {
    match self {
      Self::Values(iter) => iter.last(),
      Self::RevValues(iter) => iter.last(),
      Self::Descendants(iter) => iter.last(),
      Self::RevDescendants { inner, exact } => exact.or_else(|| inner.last()),
      Self::Range(iter) => iter.last().map(|(_, bucket)| bucket),
      Self::RevRange(iter) => iter.last().map(|(_, bucket)| bucket),
    }
  }

  #[inline]
  fn fold_buckets<B, F>(self, init: B, mut f: F) -> B
  where
    F: FnMut(B, &'a Bucket<Row, A>) -> B,
  {
    match self {
      Self::Values(iter) => iter.fold(init, f),
      Self::RevValues(iter) => iter.fold(init, f),
      Self::Descendants(iter) => iter.fold(init, f),
      Self::RevDescendants { inner, exact } => {
        let acc = inner.fold(init, &mut f);
        if let Some(bucket) = exact {
          f(acc, bucket)
        } else {
          acc
        }
      }
      Self::Range(iter) => iter.fold(init, move |acc, (_, bucket)| f(acc, bucket)),
      Self::RevRange(iter) => iter.fold(init, move |acc, (_, bucket)| f(acc, bucket)),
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

impl<C: Clone, Row, A: Allocator + Clone> Clone for BucketedIter<'_, C, Row, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      source: self.source.clone(),
      current: self.current.clone(),
      reverse: self.reverse,
    }
  }
}

impl<C: Ord + Clone, Row: fmt::Debug, A: Allocator + Clone> fmt::Debug
  for BucketedIter<'_, C, Row, A>
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_list().entries(self.clone()).finish()
  }
}

impl<'a, C, Row, A: Allocator + Clone> BucketedIter<'a, C, Row, A>
where
  C: Ord + Clone,
{
  // Keep bucket refill, six-way `BucketSource` dispatch, and `Option<BucketIter>` drop glue out of
  // `Iterator::next` so the per-row fast path stays small. Passing `reverse` by value instead of
  // taking `&mut self` lets LLVM prove `self.reverse` is invariant across the loop and eliminate
  // the unused direction branch.
  #[cold]
  #[inline(never)]
  fn next_from_source(
    source: &mut BucketSource<'a, C, Row, A>,
    current: &mut Option<BucketIter<'a, Row, A>>,
    reverse: bool,
  ) -> Option<&'a Row> {
    *current = None;
    loop {
      let next_bucket = source.next_bucket()?;
      if next_bucket.len() == 1 {
        return next_bucket.first();
      }
      let mut iter = next_bucket.iter();
      let item = if reverse {
        iter.next_back()
      } else {
        iter.next()
      };
      if let Some(row) = item {
        *current = Some(iter);
        return Some(row);
      }
    }
  }
}

impl<'a, C, Row, A: Allocator + Clone> Iterator for BucketedIter<'a, C, Row, A>
where
  C: Ord + Clone,
{
  type Item = &'a Row;

  // Always inline the short fast path so callers with a known direction constant-fold `self.reverse`
  // and eliminate the opposite `BucketIter` arm even when multiple call sites exist in one CGU.
  #[inline(always)]
  fn next(&mut self) -> Option<Self::Item> {
    if let Some(bucket) = &mut self.current {
      let item = if self.reverse {
        bucket.next_back()
      } else {
        bucket.next()
      };
      if let Some(row) = item {
        return Some(row);
      }
    }
    Self::next_from_source(&mut self.source, &mut self.current, self.reverse)
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    let current_len = self.current.as_ref().map_or(0, ExactSizeIterator::len);
    let (src_lo, src_hi) = self.source.size_hint();
    if src_hi == Some(0) {
      (current_len, Some(current_len))
    } else {
      (current_len.saturating_add(src_lo), None)
    }
  }

  #[inline]
  fn count(self) -> usize {
    let current_len = self.current.as_ref().map_or(0, ExactSizeIterator::len);
    self
      .source
      .fold_buckets(current_len, |acc, bucket| acc + bucket.len())
  }

  #[inline]
  fn last(self) -> Option<Self::Item> {
    let reverse = self.reverse;
    if let Some(last_bucket) = self.source.last_bucket() {
      return if reverse {
        last_bucket.first()
      } else {
        last_bucket.last()
      };
    }
    self.current.and_then(|mut iter| {
      if reverse {
        iter.next()
      } else {
        iter.next_back()
      }
    })
  }

  #[inline]
  fn fold<B, F>(self, mut init: B, mut f: F) -> B
  where
    F: FnMut(B, Self::Item) -> B,
  {
    let reverse = self.reverse;
    if let Some(bucket) = self.current {
      init = if reverse {
        bucket.rfold(init, &mut f)
      } else {
        bucket.fold(init, &mut f)
      };
    }
    self.source.fold_buckets(init, move |acc, bucket| {
      if reverse {
        bucket.iter().rfold(acc, &mut f)
      } else {
        bucket.iter().fold(acc, &mut f)
      }
    })
  }
}

impl<C, Row, A: Allocator + Clone> FusedIterator for BucketedIter<'_, C, Row, A> where C: Ord + Clone
{}
