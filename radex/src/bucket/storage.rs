macro_rules! define_bucket_core {
  ($ptr:ident) => {
    use core::{cmp::Ordering, iter::FusedIterator, slice};
    use std::{vec, vec::Vec};

    use cheap_clone::CheapClone;
    use iradix::RadixKey;

    use self::btree::{BTree, BTreeScratch, TreeIter};
    #[cfg(test)]
    use crate::bucket::BucketTier;
    use crate::{
      PrimaryKey,
      bucket::{SMALL_PROMOTE_THRESHOLD, TREE_DEMOTE_THRESHOLD},
      key::{cmp_owned_to_key, cmp_radix_pair},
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

      fn get_by<F>(&self, mut cmp_row: F) -> Option<&Row>
      where
        F: FnMut(&Row) -> Ordering,
      {
        match &self.inner {
          BucketInner::Single(existing) => {
            (cmp_row(existing) == Ordering::Equal).then_some(existing)
          }
          BucketInner::Small(rows) => rows
            .binary_search_by(&mut cmp_row)
            .ok()
            .map(|idx| &rows[idx]),
          BucketInner::Tree(tree) => tree.get_by(&mut cmp_row),
        }
      }

      pub(crate) fn get<Pk, K>(&self, pk: &K) -> Option<&Row>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
      {
        self.get_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        })
      }

      #[inline]
      pub(crate) fn contains_pk<Pk>(&self, pk: &[<Pk::Key as RadixKey>::Owned]) -> bool
      where
        Pk: PrimaryKey<Row>,
      {
        self
          .get_by(|r| {
            let r_pk = Pk::extract(r);
            cmp_owned_to_key(pk, &*r_pk).reverse()
          })
          .is_some()
      }

      pub(crate) fn insert<Pk, Q>(self, pk: &Q, row: Row) -> Self
      where
        Pk: PrimaryKey<Row>,
        Q: crate::QueryKey<Pk::Key> + ?Sized,
        Row: CheapClone,
      {
        let mut scratch = BucketScratchCore::new();
        scratch.set_bucket(self);
        scratch.btree.pending_row = Some(row);
        let pk = pk.as_query_key();
        let displaced = scratch.insert_pending_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        });
        drop(displaced);
        scratch
          .take_bucket()
          .expect("insert always leaves a bucket")
      }

      pub(crate) fn remove<Pk, Q>(self, pk: &Q) -> Option<Self>
      where
        Pk: PrimaryKey<Row>,
        Q: crate::QueryKey<Pk::Key> + ?Sized,
        Row: CheapClone,
      {
        let mut scratch = BucketScratchCore::new();
        scratch.set_bucket(self);
        let pk = pk.as_query_key();
        let removed = scratch.remove_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        });
        drop(removed);
        scratch.take_bucket()
      }
    }

    /// Transaction-owned staging storage for in-place bucket mutations so detached buckets,
    /// incoming/displaced rows, and partial COW clones stay owned by the transaction on unwind.
    pub(crate) struct BucketScratchCore<Row> {
      bucket: Option<BucketCore<Row>>,
      _deferred_buckets: Vec<BucketCore<Row>>,
      btree: BTreeScratch<Row>,
    }

    #[cfg(feature = "std")]
    impl<Row> Drop for BucketScratchCore<Row> {
      #[inline]
      fn drop(&mut self) {
        if self.is_empty() || !core::mem::needs_drop::<Row>() {
          return;
        }
        let mut first_panic = None;
        self.drop_isolated(&mut first_panic);
        if let Some(payload) = first_panic {
          crate::finish_drop_panic(payload);
        }
      }
    }

    impl<Row> BucketScratchCore<Row> {
      #[inline]
      pub(crate) const fn new() -> Self {
        Self {
          bucket: None,
          _deferred_buckets: Vec::new(),
          btree: BTreeScratch::new(),
        }
      }

      #[inline]
      pub(crate) fn set_bucket(&mut self, bucket: BucketCore<Row>) {
        self.bucket = Some(bucket);
      }

      #[inline]
      pub(crate) fn take_bucket(&mut self) -> Option<BucketCore<Row>> {
        self.bucket.take()
      }

      #[inline]
      pub(crate) fn push_deferred_bucket(&mut self, bucket: BucketCore<Row>) {
        if core::mem::needs_drop::<Row>() {
          self._deferred_buckets.push(bucket);
        }
      }

      #[cfg(feature = "std")]
      #[inline]
      pub(crate) fn is_empty(&self) -> bool {
        self.bucket.is_none() && self._deferred_buckets.is_empty() && self.btree.is_empty()
      }

      #[cfg(feature = "std")]
      #[cold]
      #[inline(never)]
      pub(crate) fn drop_isolated(&mut self, first_panic: &mut Option<crate::PanicPayload>) {
        self.btree.drop_isolated(first_panic);
        if let Some(bucket) = self.bucket.take() {
          crate::catch_first_panic_leaf(first_panic, || drop(bucket));
        }
        while let Some(bucket) = self._deferred_buckets.pop() {
          crate::catch_first_panic_leaf(first_panic, || drop(bucket));
        }
      }

      pub(crate) fn insert_in_place<Pk>(
        &mut self,
        pk: &[<Pk::Key as RadixKey>::Owned],
        row: &Row,
      ) -> Option<Row>
      where
        Pk: PrimaryKey<Row>,
        Row: CheapClone,
      {
        self.btree.pending_row = Some(row.cheap_clone());
        self.insert_pending_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_owned_to_key(pk, &*r_pk).reverse()
        })
      }

      fn insert_pending_by<F>(&mut self, mut cmp_row: F) -> Option<Row>
      where
        F: FnMut(&Row) -> Ordering,
        Row: CheapClone,
      {
        let bucket = self.bucket.as_mut().expect("staged bucket present");
        match &mut bucket.inner {
          BucketInner::Single(existing) => {
            let ord = cmp_row(existing);
            let new_row = self.btree.pending_row.take().expect("staged incoming row");
            let Some(BucketCore {
              inner: BucketInner::Single(existing),
            }) = self.bucket.take()
            else {
              unreachable!()
            };
            match ord {
              Ordering::Equal => {
                self.bucket = Some(BucketCore::single(new_row));
                Some(existing)
              }
              Ordering::Less => {
                self.bucket = Some(BucketCore {
                  inner: BucketInner::Small($ptr::new(vec![existing, new_row])),
                });
                None
              }
              Ordering::Greater => {
                self.bucket = Some(BucketCore {
                  inner: BucketInner::Small($ptr::new(vec![new_row, existing])),
                });
                None
              }
            }
          }
          BucketInner::Small(rows) => {
            let search = rows.binary_search_by(&mut cmp_row);
            match search {
              Ok(idx) => {
                if let Some(vec) = $ptr::get_mut(rows) {
                  let new_row = self.btree.pending_row.take().expect("staged incoming row");
                  let displaced = core::mem::replace(&mut vec[idx], new_row);
                  return Some(displaced);
                }
                self.btree.scratch_rows.clear();
                self.btree.scratch_rows.reserve(rows.len());
                for r in &rows[..idx] {
                  self.btree.scratch_rows.push(r.cheap_clone());
                }
                self
                  .btree
                  .scratch_rows
                  .push(self.btree.pending_row.take().expect("staged incoming row"));
                for r in &rows[idx + 1..] {
                  self.btree.scratch_rows.push(r.cheap_clone());
                }
                let cloned = core::mem::take(&mut self.btree.scratch_rows);
                *rows = $ptr::new(cloned);
                None
              }
              Err(idx) => {
                if rows.len() < SMALL_PROMOTE_THRESHOLD {
                  if let Some(vec) = $ptr::get_mut(rows) {
                    let new_row = self.btree.pending_row.take().expect("staged incoming row");
                    vec.insert(idx, new_row);
                    return None;
                  }
                  self.btree.scratch_rows.clear();
                  self.btree.scratch_rows.reserve(rows.len() + 1);
                  for r in &rows[..idx] {
                    self.btree.scratch_rows.push(r.cheap_clone());
                  }
                  self
                    .btree
                    .scratch_rows
                    .push(self.btree.pending_row.take().expect("staged incoming row"));
                  for r in &rows[idx..] {
                    self.btree.scratch_rows.push(r.cheap_clone());
                  }
                  let cloned = core::mem::take(&mut self.btree.scratch_rows);
                  *rows = $ptr::new(cloned);
                  None
                } else {
                  let vec = if let Some(existing_vec) = $ptr::get_mut(rows) {
                    let new_row = self.btree.pending_row.take().expect("staged incoming row");
                    let mut vec = core::mem::take(existing_vec);
                    vec.insert(idx, new_row);
                    vec
                  } else {
                    self.btree.scratch_rows.clear();
                    self.btree.scratch_rows.reserve(rows.len() + 1);
                    for r in &rows[..idx] {
                      self.btree.scratch_rows.push(r.cheap_clone());
                    }
                    self
                      .btree
                      .scratch_rows
                      .push(self.btree.pending_row.take().expect("staged incoming row"));
                    for r in &rows[idx..] {
                      self.btree.scratch_rows.push(r.cheap_clone());
                    }
                    core::mem::take(&mut self.btree.scratch_rows)
                  };
                  self.bucket = Some(BucketCore {
                    inner: BucketInner::Tree(BTree::from_sorted_vec(vec)),
                  });
                  None
                }
              }
            }
          }
          BucketInner::Tree(tree) => {
            if let Some((median, right)) = tree.insert_in_place_by(&mut cmp_row, &mut self.btree) {
              let Some(BucketCore {
                inner: BucketInner::Tree(tree),
              }) = self.bucket.take()
              else {
                unreachable!()
              };
              self.bucket = Some(BucketCore {
                inner: BucketInner::Tree(tree.apply_root_split(median, right)),
              });
              None
            } else {
              self.btree.pending_row.take()
            }
          }
        }
      }

      pub(crate) fn remove_in_place<Pk>(
        &mut self,
        pk: &[<Pk::Key as RadixKey>::Owned],
      ) -> Option<Row>
      where
        Pk: PrimaryKey<Row>,
        Row: CheapClone,
      {
        self.remove_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_owned_to_key(pk, &*r_pk).reverse()
        })
      }

      fn remove_by<F>(&mut self, mut cmp_row: F) -> Option<Row>
      where
        F: FnMut(&Row) -> Ordering,
        Row: CheapClone,
      {
        let bucket = self.bucket.as_mut().expect("staged bucket present");
        match &mut bucket.inner {
          BucketInner::Single(existing) => {
            if cmp_row(existing) == Ordering::Equal {
              let Some(BucketCore {
                inner: BucketInner::Single(existing),
              }) = self.bucket.take()
              else {
                unreachable!()
              };
              Some(existing)
            } else {
              None
            }
          }
          BucketInner::Small(rows) => {
            let Ok(idx) = rows.binary_search_by(&mut cmp_row) else {
              return None;
            };
            if rows.len() <= 2 {
              if let Some(vec) = $ptr::get_mut(rows) {
                let removed = vec.remove(idx);
                let remaining = vec.pop();
                self.bucket = remaining.map(BucketCore::single);
                return Some(removed);
              }
              if let Some(other) = 1usize.checked_sub(idx).and_then(|i| rows.get(i)) {
                self.btree.pending_row = Some(other.cheap_clone());
                let remaining = self.btree.pending_row.take().expect("staged remaining row");
                self.bucket = Some(BucketCore::single(remaining));
              } else {
                self.bucket = None;
              }
              return None;
            }
            if let Some(vec) = $ptr::get_mut(rows) {
              return Some(vec.remove(idx));
            }
            self.btree.scratch_rows.clear();
            self.btree.scratch_rows.reserve(rows.len() - 1);
            for r in &rows[..idx] {
              self.btree.scratch_rows.push(r.cheap_clone());
            }
            for r in &rows[idx + 1..] {
              self.btree.scratch_rows.push(r.cheap_clone());
            }
            let cloned = core::mem::take(&mut self.btree.scratch_rows);
            *rows = $ptr::new(cloned);
            None
          }
          BucketInner::Tree(tree) => {
            if !tree.remove_in_place_by(&mut cmp_row, &mut self.btree) {
              return None;
            }
            if tree.len() == 0 {
              self.bucket = None;
              return self.btree.pending_row.take();
            }
            if tree.len() <= TREE_DEMOTE_THRESHOLD {
              tree.drain_into_scratch(&mut self.btree.scratch_rows);
              let mut vec = core::mem::take(&mut self.btree.scratch_rows);
              self.bucket = match vec.len() {
                0 => None,
                1 => vec.pop().map(BucketCore::single),
                _ => Some(BucketCore {
                  inner: BucketInner::Small($ptr::new(vec)),
                }),
              };
            }
            self.btree.pending_row.take()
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
