macro_rules! define_bucket_core {
  ($ptr:ident) => {
    use core::{alloc::Allocator, cmp::Ordering, iter::FusedIterator, slice};
    use std::vec::Vec;

    use cheap_clone::CheapClone;
    use iradix::RadixKey;

    use self::btree::{BTree, TreeIter};
    #[cfg(test)]
    use crate::bucket::BucketTier;
    use crate::{
      PrimaryKey,
      bucket::{SMALL_PROMOTE_THRESHOLD, TREE_DEMOTE_THRESHOLD},
      key::{cmp_radix_pair, eq_radix_pair},
    };

    enum BucketInner<Row, A: Allocator> {
      /// Tier 1 (high-cardinality fast path): 1 row stored inline with zero extra container
      /// allocation.
      Single(Row, A),
      /// Tier 2 (small multi-row path): 2..=64 rows kept in a cache-local sorted `Vec`, mutated in
      /// place at refcount 1.
      Small($ptr<Vec<Row, A>, A>),
      /// Tier 3 (low-cardinality path): >64 rows (hysteresis down to 16) in a watch-less persistent
      /// COW B-tree for `O(log N)` structural-sharing writes under live snapshots.
      Tree(BTree<Row, A>),
    }

    pub(crate) struct BucketCore<Row, A: Allocator> {
      inner: BucketInner<Row, A>,
    }

    impl<Row, A: Allocator> BucketCore<Row, A> {
      #[inline]
      pub(crate) const fn single_in(row: Row, alloc: A) -> Self {
        Self {
          inner: BucketInner::Single(row, alloc),
        }
      }

      #[inline]
      pub(crate) fn allocator(&self) -> &A {
        match &self.inner {
          BucketInner::Single(_, alloc) => alloc,
          BucketInner::Small(rows) => $ptr::allocator(rows),
          BucketInner::Tree(tree) => tree.allocator(),
        }
      }

      #[inline]
      pub(crate) fn len(&self) -> usize {
        match &self.inner {
          BucketInner::Single(_, _) => 1,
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
          BucketInner::Single(row, _) => Some(row),
          BucketInner::Small(rows) => rows.first(),
          BucketInner::Tree(tree) => tree.first(),
        }
      }

      #[inline]
      pub(crate) fn last(&self) -> Option<&Row> {
        match &self.inner {
          BucketInner::Single(row, _) => Some(row),
          BucketInner::Small(rows) => rows.last(),
          BucketInner::Tree(tree) => tree.last(),
        }
      }

      #[inline]
      pub(crate) fn iter(&self) -> BucketIterCore<'_, Row, A> {
        match &self.inner {
          BucketInner::Single(row, _) => BucketIterCore {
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

      pub(crate) fn get<Pk, K>(&self, pk: &K) -> Option<&Row>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
      {
        match &self.inner {
          BucketInner::Single(existing, _) => {
            let existing_pk = Pk::extract(existing);
            eq_radix_pair(&*existing_pk, pk).then_some(existing)
          }
          BucketInner::Small(rows) => rows
            .binary_search_by(|r| {
              let r_pk = Pk::extract(r);
              cmp_radix_pair(&*r_pk, pk)
            })
            .ok()
            .map(|idx| &rows[idx]),
          BucketInner::Tree(tree) => tree.get::<Pk, K>(pk),
        }
      }
    }

    impl<Row, A: Allocator + Clone> BucketCore<Row, A> {
      pub(crate) fn insert<Pk, K>(self, pk: &K, row: Row) -> Self
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match self.inner {
          BucketInner::Single(existing, alloc) => {
            let ord = {
              let existing_pk = Pk::extract(&existing);
              cmp_radix_pair(&*existing_pk, pk)
            };
            match ord {
              Ordering::Equal => Self::single_in(row, alloc),
              Ordering::Less => {
                let mut rows = Vec::with_capacity_in(2, alloc.clone());
                rows.push(existing);
                rows.push(row);
                Self {
                  inner: BucketInner::Small($ptr::new_in(rows, alloc)),
                }
              }
              Ordering::Greater => {
                let mut rows = Vec::with_capacity_in(2, alloc.clone());
                rows.push(row);
                rows.push(existing);
                Self {
                  inner: BucketInner::Small($ptr::new_in(rows, alloc)),
                }
              }
            }
          }
          BucketInner::Small(mut rows) => {
            match rows.binary_search_by(|r| {
              let r_pk = Pk::extract(r);
              cmp_radix_pair(&*r_pk, pk)
            }) {
              Ok(idx) => {
                let mut row = Some(row);
                let vec = $ptr::make_mut_with(&mut rows, |shared, alloc| {
                  let mut cloned = Vec::with_capacity_in(shared.len(), alloc.clone());
                  cloned.extend(shared[..idx].iter().map(CheapClone::cheap_clone));
                  cloned.push(row.take().expect("row not yet taken"));
                  cloned.extend(shared[idx + 1..].iter().map(CheapClone::cheap_clone));
                  cloned
                });
                if let Some(row) = row {
                  vec[idx] = row;
                }
                Self {
                  inner: BucketInner::Small(rows),
                }
              }
              Err(idx) => {
                if rows.len() < SMALL_PROMOTE_THRESHOLD {
                  let mut row = Some(row);
                  let vec = $ptr::make_mut_with(&mut rows, |shared, alloc| {
                    let mut cloned = Vec::with_capacity_in(shared.len() + 1, alloc.clone());
                    cloned.extend(shared[..idx].iter().map(CheapClone::cheap_clone));
                    cloned.push(row.take().expect("row not yet taken"));
                    cloned.extend(shared[idx..].iter().map(CheapClone::cheap_clone));
                    cloned
                  });
                  if let Some(row) = row {
                    vec.insert(idx, row);
                  }
                  Self {
                    inner: BucketInner::Small(rows),
                  }
                } else {
                  let mut vec = match $ptr::try_unwrap(rows) {
                    Ok(vec) => vec,
                    Err(shared) => {
                      let alloc = $ptr::allocator(&shared).clone();
                      let mut cloned = Vec::with_capacity_in(shared.len() + 1, alloc);
                      cloned.extend(shared.iter().map(CheapClone::cheap_clone));
                      cloned
                    }
                  };
                  vec.insert(idx, row);
                  Self {
                    inner: BucketInner::Tree(BTree::from_sorted_vec(vec)),
                  }
                }
              }
            }
          }
          BucketInner::Tree(tree) => Self {
            inner: BucketInner::Tree(tree.insert::<Pk, K>(pk, row)),
          },
        }
      }

      pub(crate) fn remove<Pk, K>(self, pk: &K) -> Option<Self>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match self.inner {
          BucketInner::Single(existing, alloc) => {
            let matches = {
              let existing_pk = Pk::extract(&existing);
              eq_radix_pair(&*existing_pk, pk)
            };
            if matches {
              None
            } else {
              Some(Self::single_in(existing, alloc))
            }
          }
          BucketInner::Small(mut rows) => {
            let Ok(idx) = rows.binary_search_by(|r| {
              let r_pk = Pk::extract(r);
              cmp_radix_pair(&*r_pk, pk)
            }) else {
              return Some(Self {
                inner: BucketInner::Small(rows),
              });
            };
            if rows.len() <= 2 {
              let remaining = match $ptr::try_unwrap(rows) {
                Ok(mut vec) => {
                  vec.remove(idx);
                  vec.pop().map(|row| (row, vec.allocator().clone()))
                }
                Err(shared) => 1usize
                  .checked_sub(idx)
                  .and_then(|i| shared.get(i))
                  .map(|row| (row.cheap_clone(), $ptr::allocator(&shared).clone())),
              };
              return remaining.map(|(row, alloc)| Self::single_in(row, alloc));
            }
            let mut removed = false;
            let vec = $ptr::make_mut_with(&mut rows, |shared, alloc| {
              let mut cloned = Vec::with_capacity_in(shared.len() - 1, alloc.clone());
              cloned.extend(shared[..idx].iter().map(CheapClone::cheap_clone));
              cloned.extend(shared[idx + 1..].iter().map(CheapClone::cheap_clone));
              removed = true;
              cloned
            });
            if !removed {
              vec.remove(idx);
            }
            Some(Self {
              inner: BucketInner::Small(rows),
            })
          }
          BucketInner::Tree(tree) => {
            let tree = tree.remove::<Pk, K>(pk)?;
            if tree.len() <= TREE_DEMOTE_THRESHOLD {
              let mut vec = tree.into_sorted_vec();
              match vec.len() {
                0 => None,
                1 => vec
                  .pop()
                  .map(|row| Self::single_in(row, vec.allocator().clone())),
                _ => {
                  let alloc = vec.allocator().clone();
                  Some(Self {
                    inner: BucketInner::Small($ptr::new_in(vec, alloc)),
                  })
                }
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

    impl<Row: CheapClone, A: Allocator + Clone> Clone for BucketCore<Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        let inner = match &self.inner {
          BucketInner::Single(row, alloc) => BucketInner::Single(row.cheap_clone(), alloc.clone()),
          BucketInner::Small(rows) => BucketInner::Small($ptr::clone(rows)),
          BucketInner::Tree(tree) => BucketInner::Tree(tree.clone()),
        };
        Self { inner }
      }
    }

    enum BucketIterInner<'a, Row, A: Allocator> {
      Single(Option<&'a Row>),
      Small(slice::Iter<'a, Row>),
      Tree(TreeIter<'a, Row, A>),
    }

    impl<Row, A: Allocator + Clone> Clone for BucketIterInner<'_, Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        match self {
          Self::Single(slot) => Self::Single(*slot),
          Self::Small(iter) => Self::Small(iter.clone()),
          Self::Tree(iter) => Self::Tree(iter.clone()),
        }
      }
    }

    pub(crate) struct BucketIterCore<'a, Row, A: Allocator> {
      inner: BucketIterInner<'a, Row, A>,
    }

    impl<Row, A: Allocator + Clone> Clone for BucketIterCore<'_, Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          inner: self.inner.clone(),
        }
      }
    }

    impl<'a, Row, A: Allocator + Clone> Iterator for BucketIterCore<'a, Row, A> {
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

      #[inline]
      fn count(self) -> usize {
        self.len()
      }

      #[inline]
      fn last(mut self) -> Option<Self::Item> {
        self.next_back()
      }

      #[inline]
      fn fold<B, F>(self, init: B, mut f: F) -> B
      where
        F: FnMut(B, Self::Item) -> B,
      {
        match self.inner {
          BucketIterInner::Single(Some(row)) => f(init, row),
          BucketIterInner::Single(None) => init,
          BucketIterInner::Small(iter) => iter.fold(init, f),
          BucketIterInner::Tree(iter) => iter.fold(init, f),
        }
      }
    }

    impl<Row, A: Allocator + Clone> DoubleEndedIterator for BucketIterCore<'_, Row, A> {
      #[inline]
      fn next_back(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
          BucketIterInner::Single(slot) => slot.take(),
          BucketIterInner::Small(iter) => iter.next_back(),
          BucketIterInner::Tree(iter) => iter.next_back(),
        }
      }

      #[inline]
      fn rfold<B, F>(self, init: B, mut f: F) -> B
      where
        F: FnMut(B, Self::Item) -> B,
      {
        match self.inner {
          BucketIterInner::Single(Some(row)) => f(init, row),
          BucketIterInner::Single(None) => init,
          BucketIterInner::Small(iter) => iter.rfold(init, f),
          BucketIterInner::Tree(iter) => iter.rfold(init, f),
        }
      }
    }

    impl<Row, A: Allocator + Clone> ExactSizeIterator for BucketIterCore<'_, Row, A> {}
    impl<Row, A: Allocator + Clone> FusedIterator for BucketIterCore<'_, Row, A> {}

    #[cfg(test)]
    impl<Row, A: Allocator> BucketCore<Row, A> {
      pub(crate) fn tier(&self) -> BucketTier {
        match &self.inner {
          BucketInner::Single(_, _) => BucketTier::Single,
          BucketInner::Small(_) => BucketTier::Small,
          BucketInner::Tree(_) => BucketTier::Tree,
        }
      }

      pub(crate) fn assert_invariants<Pk>(&self)
      where
        Pk: PrimaryKey<Row>,
      {
        match &self.inner {
          BucketInner::Single(_, _) => {}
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
                cmp_radix_pair(&*a, &*b),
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
          (BucketInner::Small(a), BucketInner::Small(b)) => $ptr::ptr_eq(a, b),
          (BucketInner::Tree(a), BucketInner::Tree(b)) => $ptr::ptr_eq(a.root_ptr(), b.root_ptr()),
          _ => false,
        }
      }

      pub(crate) fn shared_root_child_count(&self, other: &Self) -> usize {
        match (&self.inner, &other.inner) {
          (BucketInner::Tree(a), BucketInner::Tree(b)) => a
            .root_children()
            .iter()
            .zip(b.root_children().iter())
            .filter(|(ca, cb)| $ptr::ptr_eq(ca, cb))
            .count(),
          _ => 0,
        }
      }
    }
  };
}
