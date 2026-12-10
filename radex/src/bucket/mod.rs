mod btree;

use core::{cmp::Ordering, iter::FusedIterator, ops::Deref, slice};
use std::{rc::Rc, sync::Arc, vec, vec::Vec};

use btree::{BTree, TreeIter};
use cheap_clone::CheapClone;

use crate::{
  PrimaryKey, QueryKey,
  key::{cmp_radix_keys, eq_radix_keys},
};

/// Maximum number of rows kept in the flat sorted `Small` tier before promoting to a persistent
/// COW B-tree (`Tree`).
pub(crate) const SMALL_PROMOTE_THRESHOLD: usize = 64;

/// Low-water mark below/at which a `Tree` bucket demotes back to the flat sorted `Small` tier.
///
/// The hysteresis gap (`17..=64`) prevents promotion/demotion thrashing around the boundary.
pub(crate) const TREE_DEMOTE_THRESHOLD: usize = 16;

/// Internal pointer strategy shared by thread-safe (`Arc`) and single-threaded (`Rc`) buckets.
pub(crate) trait PtrKind {
  type Ptr<T>: Deref<Target = T>;

  fn new<T>(val: T) -> Self::Ptr<T>;
  fn clone_ptr<T>(ptr: &Self::Ptr<T>) -> Self::Ptr<T>;
  fn make_mut<T: Clone>(ptr: &mut Self::Ptr<T>) -> &mut T;
  fn try_unwrap<T>(ptr: Self::Ptr<T>) -> Result<T, Self::Ptr<T>>;

  #[cfg(test)]
  fn ptr_eq<T>(a: &Self::Ptr<T>, b: &Self::Ptr<T>) -> bool;
}

/// Thread-safe (`Arc`) pointer strategy.
pub(crate) struct ArcKind;

impl PtrKind for ArcKind {
  type Ptr<T> = Arc<T>;

  #[inline]
  fn new<T>(val: T) -> Self::Ptr<T> {
    Arc::new(val)
  }

  #[inline]
  fn clone_ptr<T>(ptr: &Self::Ptr<T>) -> Self::Ptr<T> {
    Arc::clone(ptr)
  }

  #[inline]
  fn make_mut<T: Clone>(ptr: &mut Self::Ptr<T>) -> &mut T {
    Arc::make_mut(ptr)
  }

  #[inline]
  fn try_unwrap<T>(ptr: Self::Ptr<T>) -> Result<T, Self::Ptr<T>> {
    Arc::try_unwrap(ptr)
  }

  #[cfg(test)]
  #[inline]
  fn ptr_eq<T>(a: &Self::Ptr<T>, b: &Self::Ptr<T>) -> bool {
    Arc::ptr_eq(a, b)
  }
}

/// Single-threaded (`Rc`) pointer strategy with zero atomic refcount overhead.
pub(crate) struct RcKind;

impl PtrKind for RcKind {
  type Ptr<T> = Rc<T>;

  #[inline]
  fn new<T>(val: T) -> Self::Ptr<T> {
    Rc::new(val)
  }

  #[inline]
  fn clone_ptr<T>(ptr: &Self::Ptr<T>) -> Self::Ptr<T> {
    Rc::clone(ptr)
  }

  #[inline]
  fn make_mut<T: Clone>(ptr: &mut Self::Ptr<T>) -> &mut T {
    Rc::make_mut(ptr)
  }

  #[inline]
  fn try_unwrap<T>(ptr: Self::Ptr<T>) -> Result<T, Self::Ptr<T>> {
    Rc::try_unwrap(ptr)
  }

  #[cfg(test)]
  #[inline]
  fn ptr_eq<T>(a: &Self::Ptr<T>, b: &Self::Ptr<T>) -> bool {
    Rc::ptr_eq(a, b)
  }
}

enum BucketInner<P: PtrKind, Row> {
  /// Tier 1 (high-cardinality fast path): 1 row stored inline with zero extra container allocation.
  Single(Row),
  /// Tier 2 (small multi-row path): 2..=64 rows kept in a cache-local sorted `Vec`, mutated in
  /// place at refcount 1.
  Small(P::Ptr<Vec<Row>>),
  /// Tier 3 (low-cardinality path): >64 rows (hysteresis down to 16) in a watch-less persistent
  /// COW B-tree for `O(log N)` structural-sharing writes under live snapshots.
  Tree(BTree<P, Row>),
}

pub(crate) struct BucketCore<P: PtrKind, Row> {
  inner: BucketInner<P, Row>,
}

impl<P: PtrKind, Row> BucketCore<P, Row> {
  #[inline]
  pub(crate) const fn single(row: Row) -> Self {
    Self {
      inner: BucketInner::Single(row),
    }
  }

  #[inline]
  pub(crate) fn len(&self) -> usize {
    match &self.inner {
      BucketInner::Single(_) => 1,
      BucketInner::Small(rows) => rows.len(),
      BucketInner::Tree(tree) => tree.len(),
    }
  }

  #[inline]
  pub(crate) fn is_empty(&self) -> bool {
    self.len() == 0
  }

  #[inline]
  pub(crate) fn first(&self) -> Option<&Row> {
    match &self.inner {
      BucketInner::Single(row) => Some(row),
      BucketInner::Small(rows) => rows.first(),
      BucketInner::Tree(tree) => tree.first(),
    }
  }

  #[inline]
  pub(crate) fn last(&self) -> Option<&Row> {
    match &self.inner {
      BucketInner::Single(row) => Some(row),
      BucketInner::Small(rows) => rows.last(),
      BucketInner::Tree(tree) => tree.last(),
    }
  }

  #[inline]
  pub(crate) fn iter(&self) -> BucketIterCore<'_, P, Row> {
    match &self.inner {
      BucketInner::Single(row) => BucketIterCore {
        inner: BucketIterInner::Single(Some(row)),
      },
      BucketInner::Small(rows) => BucketIterCore {
        inner: BucketIterInner::Small(rows.iter()),
      },
      BucketInner::Tree(tree) => BucketIterCore {
        inner: BucketIterInner::Tree(tree.iter()),
      },
    }
  }

  pub(crate) fn get<Pk, Q>(&self, pk: &Q) -> Option<&Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    match &self.inner {
      BucketInner::Single(existing) => {
        let existing_pk = Pk::extract(existing);
        eq_radix_keys(&*existing_pk, pk).then_some(existing)
      }
      BucketInner::Small(rows) => rows
        .binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        })
        .ok()
        .map(|idx| &rows[idx]),
      BucketInner::Tree(tree) => tree.get::<Pk, Q>(pk),
    }
  }

  pub(crate) fn insert<Pk, Q>(self, pk: &Q, row: Row) -> Self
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
            inner: BucketInner::Small(P::new(vec![existing, row])),
          },
          Ordering::Greater => Self {
            inner: BucketInner::Small(P::new(vec![row, existing])),
          },
        }
      }
      BucketInner::Small(mut rows) => {
        match rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        }) {
          Ok(idx) => {
            P::make_mut(&mut rows)[idx] = row;
            Self {
              inner: BucketInner::Small(rows),
            }
          }
          Err(idx) => {
            if rows.len() < SMALL_PROMOTE_THRESHOLD {
              P::make_mut(&mut rows).insert(idx, row);
              Self {
                inner: BucketInner::Small(rows),
              }
            } else {
              let mut vec = P::try_unwrap(rows).unwrap_or_else(|shared| {
                let mut cloned = Vec::with_capacity(shared.len() + 1);
                cloned.extend(shared.iter().map(CheapClone::cheap_clone));
                cloned
              });
              vec.insert(idx, row);
              Self {
                inner: BucketInner::Tree(BTree::from_sorted_vec(vec)),
              }
            }
          }
        }
      }
      BucketInner::Tree(tree) => Self {
        inner: BucketInner::Tree(tree.insert::<Pk, Q>(pk, row)),
      },
    }
  }

  pub(crate) fn remove<Pk, Q>(self, pk: &Q) -> Option<Self>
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
      BucketInner::Small(mut rows) => {
        let Ok(idx) = rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_keys(&*r_pk, pk)
        }) else {
          return Some(Self {
            inner: BucketInner::Small(rows),
          });
        };
        if rows.len() <= 2 {
          let remaining = match P::try_unwrap(rows) {
            Ok(mut vec) => {
              vec.remove(idx);
              vec.pop()
            }
            Err(shared) => 1usize
              .checked_sub(idx)
              .and_then(|i| shared.get(i))
              .map(CheapClone::cheap_clone),
          };
          return remaining.map(Self::single);
        }
        let vec = P::make_mut(&mut rows);
        vec.remove(idx);
        Some(Self {
          inner: BucketInner::Small(rows),
        })
      }
      BucketInner::Tree(tree) => {
        let tree = tree.remove::<Pk, Q>(pk)?;
        if tree.len() <= TREE_DEMOTE_THRESHOLD {
          let mut vec = tree.into_sorted_vec();
          match vec.len() {
            0 => None,
            1 => vec.pop().map(Self::single),
            _ => Some(Self {
              inner: BucketInner::Small(P::new(vec)),
            }),
          }
        } else {
          Some(Self {
            inner: BucketInner::Tree(tree),
          })
        }
      }
    }
  }
}

impl<P: PtrKind, Row: CheapClone> Clone for BucketCore<P, Row> {
  #[inline]
  fn clone(&self) -> Self {
    let inner = match &self.inner {
      BucketInner::Single(row) => BucketInner::Single(row.cheap_clone()),
      BucketInner::Small(rows) => BucketInner::Small(P::clone_ptr(rows)),
      BucketInner::Tree(tree) => BucketInner::Tree(tree.clone()),
    };
    Self { inner }
  }
}

enum BucketIterInner<'a, P: PtrKind, Row> {
  Single(Option<&'a Row>),
  Small(slice::Iter<'a, Row>),
  Tree(TreeIter<'a, P, Row>),
}

pub(crate) struct BucketIterCore<'a, P: PtrKind, Row> {
  inner: BucketIterInner<'a, P, Row>,
}

impl<'a, P: PtrKind, Row> Iterator for BucketIterCore<'a, P, Row> {
  type Item = &'a Row;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      BucketIterInner::Single(slot) => slot.take(),
      BucketIterInner::Small(iter) => iter.next(),
      BucketIterInner::Tree(iter) => iter.next(),
    }
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match &self.inner {
      BucketIterInner::Single(slot) => {
        let n = usize::from(slot.is_some());
        (n, Some(n))
      }
      BucketIterInner::Small(iter) => iter.size_hint(),
      BucketIterInner::Tree(iter) => iter.size_hint(),
    }
  }
}

impl<P: PtrKind, Row> DoubleEndedIterator for BucketIterCore<'_, P, Row> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      BucketIterInner::Single(slot) => slot.take(),
      BucketIterInner::Small(iter) => iter.next_back(),
      BucketIterInner::Tree(iter) => iter.next_back(),
    }
  }
}

impl<P: PtrKind, Row> ExactSizeIterator for BucketIterCore<'_, P, Row> {}
impl<P: PtrKind, Row> FusedIterator for BucketIterCore<'_, P, Row> {}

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
  core: BucketCore<ArcKind, Row>,
}

impl<Row> Bucket<Row> {
  /// Creates a single-row bucket with zero extra container allocation.
  #[inline]
  pub const fn single(row: Row) -> Self {
    Self {
      core: BucketCore::single(row),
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
    self.core.get::<Pk, Q>(pk)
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
      core: self.core.insert::<Pk, Q>(pk, row),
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
    self.core.remove::<Pk, Q>(pk).map(|core| Self { core })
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
  core: BucketIterCore<'a, ArcKind, Row>,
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
impl<P: PtrKind, Row> BucketCore<P, Row> {
  pub(crate) fn tier(&self) -> BucketTier {
    match &self.inner {
      BucketInner::Single(_) => BucketTier::Single,
      BucketInner::Small(_) => BucketTier::Small,
      BucketInner::Tree(_) => BucketTier::Tree,
    }
  }

  pub(crate) fn assert_invariants<Pk>(&self)
  where
    Pk: PrimaryKey<Row>,
  {
    match &self.inner {
      BucketInner::Single(_) => {}
      BucketInner::Small(rows) => {
        assert!(
          rows.len() >= 2 && rows.len() <= SMALL_PROMOTE_THRESHOLD,
          "Small tier length out of range: {}",
          rows.len()
        );
        for pair in rows.windows(2) {
          let a = Pk::extract(&pair[0]);
          let b = Pk::extract(&pair[1]);
          assert_eq!(
            cmp_radix_keys(&*a, &*b),
            Ordering::Less,
            "Small tier rows must be strictly sorted"
          );
        }
      }
      BucketInner::Tree(tree) => {
        assert!(
          tree.len() > TREE_DEMOTE_THRESHOLD,
          "Tree tier length {} must exceed demotion threshold {TREE_DEMOTE_THRESHOLD}",
          tree.len()
        );
        tree.assert_invariants::<Pk>();
      }
    }
  }

  pub(crate) fn tree_height(&self) -> Option<usize> {
    match &self.inner {
      BucketInner::Tree(tree) => Some(tree.height()),
      _ => None,
    }
  }

  pub(crate) fn shares_root_with(&self, other: &Self) -> bool {
    match (&self.inner, &other.inner) {
      (BucketInner::Small(a), BucketInner::Small(b)) => P::ptr_eq(a, b),
      (BucketInner::Tree(a), BucketInner::Tree(b)) => P::ptr_eq(a.root_ptr(), b.root_ptr()),
      _ => false,
    }
  }

  pub(crate) fn shared_root_child_count(&self, other: &Self) -> usize {
    match (&self.inner, &other.inner) {
      (BucketInner::Tree(a), BucketInner::Tree(b)) => a
        .root_children()
        .iter()
        .zip(b.root_children().iter())
        .filter(|(ca, cb)| P::ptr_eq(ca, cb))
        .count(),
      _ => 0,
    }
  }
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
