macro_rules! define_bucket_core {
  ($ptr:ident) => {
    use core::{cmp::Ordering, iter::FusedIterator, slice};
    use std::{vec, vec::Vec};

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

    enum BucketInner<Row> {
      /// Tier 1 (high-cardinality fast path): 1 row stored inline with zero extra container
      /// allocation.
      Single(Row),
      /// Tier 2 (small multi-row path): 2..=64 rows kept in a cache-local sorted `Vec`, mutated in
      /// place at refcount 1.
      Small($ptr<Vec<Row>>),
      /// Tier 3 (low-cardinality path): >64 rows (hysteresis down to 16) in a watch-less persistent
      /// COW B-tree for `O(log N)` structural-sharing writes under live snapshots.
      Tree(BTree<Row>),
    }

    pub(crate) struct BucketCore<Row> {
      inner: BucketInner<Row>,
    }

    impl<Row> BucketCore<Row> {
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
      pub(crate) fn iter(&self) -> BucketIterCore<'_, Row> {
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

      pub(crate) fn get<Pk, K>(&self, pk: &K) -> Option<&Row>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
      {
        match &self.inner {
          BucketInner::Single(existing) => {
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

      pub(crate) fn insert<Pk, K>(self, pk: &K, row: Row) -> Self
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match self.inner {
          BucketInner::Single(existing) => {
            let ord = {
              let existing_pk = Pk::extract(&existing);
              cmp_radix_pair(&*existing_pk, pk)
            };
            match ord {
              Ordering::Equal => Self::single(row),
              Ordering::Less => Self {
                inner: BucketInner::Small($ptr::new(vec![existing, row])),
              },
              Ordering::Greater => Self {
                inner: BucketInner::Small($ptr::new(vec![row, existing])),
              },
            }
          }
          BucketInner::Small(mut rows) => {
            match rows.binary_search_by(|r| {
              let r_pk = Pk::extract(r);
              cmp_radix_pair(&*r_pk, pk)
            }) {
              Ok(idx) => {
                $ptr::make_mut(&mut rows)[idx] = row;
                Self {
                  inner: BucketInner::Small(rows),
                }
              }
              Err(idx) => {
                if rows.len() < SMALL_PROMOTE_THRESHOLD {
                  $ptr::make_mut(&mut rows).insert(idx, row);
                  Self {
                    inner: BucketInner::Small(rows),
                  }
                } else {
                  let mut vec = $ptr::try_unwrap(rows).unwrap_or_else(|shared| {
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
          BucketInner::Single(existing) => {
            let matches = {
              let existing_pk = Pk::extract(&existing);
              eq_radix_pair(&*existing_pk, pk)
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
                  vec.pop()
                }
                Err(shared) => 1usize
                  .checked_sub(idx)
                  .and_then(|i| shared.get(i))
                  .map(CheapClone::cheap_clone),
              };
              return remaining.map(Self::single);
            }
            let vec = $ptr::make_mut(&mut rows);
            vec.remove(idx);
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
                1 => vec.pop().map(Self::single),
                _ => Some(Self {
                  inner: BucketInner::Small($ptr::new(vec)),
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

    impl<Row: CheapClone> Clone for BucketCore<Row> {
      #[inline]
      fn clone(&self) -> Self {
        let inner = match &self.inner {
          BucketInner::Single(row) => BucketInner::Single(row.cheap_clone()),
          BucketInner::Small(rows) => BucketInner::Small($ptr::clone(rows)),
          BucketInner::Tree(tree) => BucketInner::Tree(tree.clone()),
        };
        Self { inner }
      }
    }

    enum BucketIterInner<'a, Row> {
      Single(Option<&'a Row>),
      Small(slice::Iter<'a, Row>),
      Tree(TreeIter<'a, Row>),
    }

    impl<Row> Clone for BucketIterInner<'_, Row> {
      #[inline]
      fn clone(&self) -> Self {
        match self {
          Self::Single(slot) => Self::Single(*slot),
          Self::Small(iter) => Self::Small(iter.clone()),
          Self::Tree(iter) => Self::Tree(iter.clone()),
        }
      }
    }

    pub(crate) struct BucketIterCore<'a, Row> {
      inner: BucketIterInner<'a, Row>,
    }

    impl<Row> Clone for BucketIterCore<'_, Row> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          inner: self.inner.clone(),
        }
      }
    }

    impl<'a, Row> Iterator for BucketIterCore<'a, Row> {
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

    impl<Row> DoubleEndedIterator for BucketIterCore<'_, Row> {
      #[inline]
      fn next_back(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
          BucketIterInner::Single(slot) => slot.take(),
          BucketIterInner::Small(iter) => iter.next_back(),
          BucketIterInner::Tree(iter) => iter.next_back(),
        }
      }
    }

    impl<Row> ExactSizeIterator for BucketIterCore<'_, Row> {}
    impl<Row> FusedIterator for BucketIterCore<'_, Row> {}

    #[cfg(test)]
    impl<Row> BucketCore<Row> {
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
