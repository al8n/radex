macro_rules! define_btree {
  ($ptr:ident) => {
    use core::{iter::FusedIterator, mem};
    use std::{vec, vec::Vec};

    use cheap_clone::CheapClone;
    use iradix::RadixKey;

    use crate::{PrimaryKey, key::cmp_radix_pair};

    /// Minimum degree of the internal COW B-tree.
    ///
    /// Non-root nodes hold between `BTREE_MIN_KEYS` (7) and `BTREE_MAX_KEYS` (15) rows;
    /// internal nodes hold `rows.len() + 1` children (8..=16).
    const BTREE_B: usize = 8;
    const BTREE_MIN_KEYS: usize = BTREE_B - 1;
    const BTREE_MAX_KEYS: usize = 2 * BTREE_B - 1;

    pub(super) struct BTreeNode<Row> {
      rows: Vec<Row>,
      children: Vec<$ptr<Self>>,
    }

    pub(super) struct BTreeScratch<Row> {
      pub(super) pending_row: Option<Row>,
      pub(super) scratch_rows: Vec<Row>,
      pub(super) pending_node: Option<$ptr<BTreeNode<Row>>>,
    }

    impl<Row> BTreeScratch<Row> {
      #[inline]
      pub(super) const fn new() -> Self {
        Self {
          pending_row: None,
          scratch_rows: Vec::new(),
          pending_node: None,
        }
      }

      #[cfg(feature = "std")]
      #[inline]
      pub(super) fn is_empty(&self) -> bool {
        self.pending_row.is_none() && self.scratch_rows.is_empty() && self.pending_node.is_none()
      }

      #[cfg(feature = "std")]
      #[cold]
      #[inline(never)]
      pub(super) fn drop_isolated(&mut self, first_panic: &mut Option<crate::PanicPayload>) {
        if let Some(row) = self.pending_row.take() {
          crate::catch_first_panic(first_panic, || drop(row));
        }
        while let Some(row) = self.scratch_rows.pop() {
          crate::catch_first_panic(first_panic, || drop(row));
        }
        if let Some(node) = self.pending_node.take() {
          crate::catch_first_panic(first_panic, || drop(node));
        }
      }
    }

    fn make_node_mut<'a, Row: CheapClone>(
      node_ptr: &'a mut $ptr<BTreeNode<Row>>,
      scratch_rows: &mut Vec<Row>,
    ) -> &'a mut BTreeNode<Row> {
      if $ptr::get_mut(node_ptr).is_none() {
        scratch_rows.clear();
        scratch_rows.reserve(node_ptr.rows.len());
        for r in &node_ptr.rows {
          scratch_rows.push(r.cheap_clone());
        }
        let rows = mem::take(scratch_rows);
        let children = node_ptr.children.iter().map($ptr::clone).collect();
        *node_ptr = $ptr::new(BTreeNode { rows, children });
      }
      $ptr::get_mut(node_ptr).expect("node is uniquely owned")
    }

    pub(super) enum InsertOutcome<Row> {
      Replaced,
      Inserted,
      Split {
        median: Row,
        right: $ptr<BTreeNode<Row>>,
      },
    }

    /// Watch-less persistent copy-on-write B-tree storing rows sorted by primary key.
    ///
    /// Used as Tier 3 of [`BucketCore`](super::BucketCore) so low-cardinality secondary and multi
    /// indexes maintain `O(log N)` structural-sharing COW writes even under long-lived snapshots.
    pub(super) struct BTree<Row> {
      root: $ptr<BTreeNode<Row>>,
      len: usize,
    }

    impl<Row> Clone for BTree<Row> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          root: $ptr::clone(&self.root),
          len: self.len,
        }
      }
    }

    impl<Row> BTree<Row> {
      #[inline]
      pub(super) const fn len(&self) -> usize {
        self.len
      }

      /// Bulk-loads a non-empty, strictly sorted `Vec<Row>` into a balanced B-tree in `O(N)` time
      /// with zero key comparisons.
      pub(super) fn from_sorted_vec(rows: Vec<Row>) -> Self {
        let total_len = rows.len();
        debug_assert!(total_len > 0);
        if total_len <= BTREE_MAX_KEYS {
          return Self {
            root: $ptr::new(BTreeNode {
              rows,
              children: Vec::new(),
            }),
            len: total_len,
          };
        }

        let (mut separators, mut children) = build_leaf_level::<Row>(rows);
        while separators.len() > BTREE_MAX_KEYS {
          (separators, children) = build_internal_level::<Row>(separators, children);
        }

        Self {
          root: $ptr::new(BTreeNode {
            rows: separators,
            children,
          }),
          len: total_len,
        }
      }

      /// Drains all rows in ascending primary-key order into `out` (used when demoting a small
      /// tree back to `Small`), moving elements without cloning from uniquely owned nodes while
      /// keeping every unconsumed row rooted in `self` across any fallible shared-node clones.
      pub(super) fn drain_into_scratch(&mut self, out: &mut Vec<Row>)
      where
        Row: CheapClone,
      {
        out.clear();
        out.reserve(self.len);
        Self::drain_node_mut(&mut self.root, out);
      }

      fn drain_node_mut(node_ptr: &mut $ptr<BTreeNode<Row>>, out: &mut Vec<Row>)
      where
        Row: CheapClone,
      {
        if let Some(node) = $ptr::get_mut(node_ptr) {
          if node.children.is_empty() {
            out.append(&mut node.rows);
          } else {
            // Reverse `node.rows` so `pop()` yields rows in ascending order while keeping every
            // unconsumed row rooted inside `node.rows` across recursive child calls.
            node.rows.reverse();
            let mut child_idx = 0;
            while !node.rows.is_empty() {
              if child_idx < node.children.len() {
                Self::drain_node_mut(&mut node.children[child_idx], out);
                child_idx += 1;
              }
              if let Some(row) = node.rows.pop() {
                out.push(row);
              }
            }
            if child_idx < node.children.len() {
              Self::drain_node_mut(&mut node.children[child_idx], out);
            }
          }
        } else {
          Self::collect_node_ref(node_ptr, out);
        }
      }

      fn collect_node_ref(node: &BTreeNode<Row>, out: &mut Vec<Row>)
      where
        Row: CheapClone,
      {
        if node.children.is_empty() {
          out.extend(node.rows.iter().map(CheapClone::cheap_clone));
        } else {
          for (idx, row) in node.rows.iter().enumerate() {
            Self::collect_node_ref(&node.children[idx], out);
            out.push(row.cheap_clone());
          }
          if let Some(last_child) = node.children.last() {
            Self::collect_node_ref(last_child, out);
          }
        }
      }

      #[inline]
      pub(super) fn first(&self) -> Option<&Row> {
        let mut node: &BTreeNode<Row> = &self.root;
        while let Some(child) = node.children.first() {
          node = child;
        }
        node.rows.first()
      }

      #[inline]
      pub(super) fn last(&self) -> Option<&Row> {
        let mut node: &BTreeNode<Row> = &self.root;
        while let Some(child) = node.children.last() {
          node = child;
        }
        node.rows.last()
      }

      pub(super) fn get<Pk, K>(&self, pk: &K) -> Option<&Row>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
      {
        let mut node: &BTreeNode<Row> = &self.root;
        loop {
          match node.rows.binary_search_by(|r| {
            let r_pk = Pk::extract(r);
            cmp_radix_pair(&*r_pk, pk)
          }) {
            Ok(idx) => return Some(&node.rows[idx]),
            Err(idx) => {
              if node.children.is_empty() {
                return None;
              }
              node = &node.children[idx];
            }
          }
        }
      }

      pub(super) fn insert_in_place<Pk, K>(
        &mut self,
        pk: &K,
        row: &Row,
        scratch: &mut BTreeScratch<Row>,
      ) -> Option<(Row, $ptr<BTreeNode<Row>>)>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match Self::insert_rec::<Pk, K>(&mut self.root, pk, row, scratch) {
          InsertOutcome::Replaced => None,
          InsertOutcome::Inserted => {
            self.len += 1;
            None
          }
          InsertOutcome::Split { median, right } => Some((median, right)),
        }
      }

      #[inline]
      pub(super) fn apply_root_split(self, median: Row, right: $ptr<BTreeNode<Row>>) -> Self {
        Self {
          root: $ptr::new(BTreeNode {
            rows: vec![median],
            children: vec![self.root, right],
          }),
          len: self.len + 1,
        }
      }

      fn insert_rec<Pk, K>(
        node_ptr: &mut $ptr<BTreeNode<Row>>,
        pk: &K,
        row: &Row,
        scratch: &mut BTreeScratch<Row>,
      ) -> InsertOutcome<Row>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match node_ptr.rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        }) {
          Ok(idx) => {
            scratch.pending_row = Some(row.cheap_clone());
            if let Some(node) = $ptr::get_mut(node_ptr) {
              let new_row = scratch.pending_row.take().expect("staged incoming row");
              let displaced = mem::replace(&mut node.rows[idx], new_row);
              scratch.pending_row = Some(displaced);
              return InsertOutcome::Replaced;
            }
            scratch.scratch_rows.clear();
            scratch.scratch_rows.reserve(node_ptr.rows.len());
            for r in &node_ptr.rows[..idx] {
              scratch.scratch_rows.push(r.cheap_clone());
            }
            scratch
              .scratch_rows
              .push(scratch.pending_row.take().expect("staged incoming row"));
            for r in &node_ptr.rows[idx + 1..] {
              scratch.scratch_rows.push(r.cheap_clone());
            }
            let rows = mem::take(&mut scratch.scratch_rows);
            let children = node_ptr.children.iter().map($ptr::clone).collect();
            *node_ptr = $ptr::new(BTreeNode { rows, children });
            InsertOutcome::Replaced
          }
          Err(idx) => {
            let node = make_node_mut(node_ptr, &mut scratch.scratch_rows);
            if node.children.is_empty() {
              scratch.pending_row = Some(row.cheap_clone());
              let new_row = scratch.pending_row.take().expect("staged incoming row");
              node.rows.insert(idx, new_row);
              if node.rows.len() <= BTREE_MAX_KEYS {
                return InsertOutcome::Inserted;
              }
              let right_rows = node.rows.split_off(BTREE_B);
              let median = node.rows.pop().expect("split node has left half");
              return InsertOutcome::Split {
                median,
                right: $ptr::new(BTreeNode {
                  rows: right_rows,
                  children: Vec::new(),
                }),
              };
            }

            match Self::insert_rec::<Pk, K>(&mut node.children[idx], pk, row, scratch) {
              InsertOutcome::Replaced => InsertOutcome::Replaced,
              InsertOutcome::Inserted => InsertOutcome::Inserted,
              InsertOutcome::Split { median, right } => {
                node.rows.insert(idx, median);
                node.children.insert(idx + 1, right);
                if node.rows.len() <= BTREE_MAX_KEYS {
                  return InsertOutcome::Inserted;
                }
                let right_rows = node.rows.split_off(BTREE_B);
                let promoted = node.rows.pop().expect("split internal node has left half");
                let right_children = node.children.split_off(BTREE_B);
                InsertOutcome::Split {
                  median: promoted,
                  right: $ptr::new(BTreeNode {
                    rows: right_rows,
                    children: right_children,
                  }),
                }
              }
            }
          }
        }
      }

      pub(super) fn remove_in_place<Pk, K>(
        &mut self,
        pk: &K,
        scratch: &mut BTreeScratch<Row>,
      ) -> bool
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        // Avoid any COW path-copying when removing an absent key.
        if self.get::<Pk, K>(pk).is_none() {
          return false;
        }

        if Self::remove_rec::<Pk, K>(&mut self.root, pk, scratch) {
          self.len -= 1;
          if self.len > 0 && self.root.rows.is_empty() && !self.root.children.is_empty() {
            let next_root = if let Some(root) = $ptr::get_mut(&mut self.root) {
              root.children.pop().expect("collapsed root has one child")
            } else {
              $ptr::clone(&self.root.children[0])
            };
            self.root = next_root;
          }
          return true;
        }
        false
      }

      fn remove_rec<Pk, K>(
        node_ptr: &mut $ptr<BTreeNode<Row>>,
        pk: &K,
        scratch: &mut BTreeScratch<Row>,
      ) -> bool
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match node_ptr.rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        }) {
          Ok(idx) => {
            if node_ptr.children.is_empty() {
              if let Some(node) = $ptr::get_mut(node_ptr) {
                scratch.pending_row = Some(node.rows.remove(idx));
                return true;
              }
              scratch.scratch_rows.clear();
              scratch.scratch_rows.reserve(node_ptr.rows.len() - 1);
              for r in &node_ptr.rows[..idx] {
                scratch.scratch_rows.push(r.cheap_clone());
              }
              for r in &node_ptr.rows[idx + 1..] {
                scratch.scratch_rows.push(r.cheap_clone());
              }
              let rows = mem::take(&mut scratch.scratch_rows);
              *node_ptr = $ptr::new(BTreeNode {
                rows,
                children: Vec::new(),
              });
              return true;
            }
            if let Some(node) = $ptr::get_mut(node_ptr) {
              Self::remove_max(
                &mut node.children[idx],
                &mut scratch.pending_row,
                &mut scratch.scratch_rows,
              );
              let pred = scratch.pending_row.take().expect("staged predecessor row");
              let removed = mem::replace(&mut node.rows[idx], pred);
              scratch.pending_row = Some(removed);
              if node.children[idx].rows.len() < BTREE_MIN_KEYS {
                Self::rebalance_child(node, idx, &mut scratch.scratch_rows);
              }
              return true;
            }
            scratch.pending_node = Some($ptr::clone(&node_ptr.children[idx]));
            Self::remove_max(
              scratch.pending_node.as_mut().expect("staged child node"),
              &mut scratch.pending_row,
              &mut scratch.scratch_rows,
            );
            scratch.scratch_rows.clear();
            scratch.scratch_rows.reserve(node_ptr.rows.len());
            for r in &node_ptr.rows[..idx] {
              scratch.scratch_rows.push(r.cheap_clone());
            }
            scratch
              .scratch_rows
              .push(scratch.pending_row.take().expect("staged predecessor row"));
            for r in &node_ptr.rows[idx + 1..] {
              scratch.scratch_rows.push(r.cheap_clone());
            }
            let rows = mem::take(&mut scratch.scratch_rows);
            let mut children = Vec::with_capacity(node_ptr.children.len());
            children.extend(node_ptr.children[..idx].iter().map($ptr::clone));
            children.push(scratch.pending_node.take().expect("staged child node"));
            children.extend(node_ptr.children[idx + 1..].iter().map($ptr::clone));
            *node_ptr = $ptr::new(BTreeNode { rows, children });
            let node = $ptr::get_mut(node_ptr).expect("freshly allocated internal node is unique");
            if node.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(node, idx, &mut scratch.scratch_rows);
            }
            true
          }
          Err(idx) => {
            if node_ptr.children.is_empty() {
              return false;
            }
            let node = make_node_mut(node_ptr, &mut scratch.scratch_rows);
            let removed = Self::remove_rec::<Pk, K>(&mut node.children[idx], pk, scratch);
            if removed && node.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(node, idx, &mut scratch.scratch_rows);
            }
            removed
          }
        }
      }

      fn remove_max(
        node_ptr: &mut $ptr<BTreeNode<Row>>,
        pending_row: &mut Option<Row>,
        scratch_rows: &mut Vec<Row>,
      ) where
        Row: CheapClone,
      {
        let node = make_node_mut(node_ptr, scratch_rows);
        if node.children.is_empty() {
          *pending_row = Some(node.rows.pop().expect("non-empty leaf"));
          return;
        }
        let last_idx = node.children.len() - 1;
        Self::remove_max(&mut node.children[last_idx], pending_row, scratch_rows);
        if node.children[last_idx].rows.len() < BTREE_MIN_KEYS {
          Self::rebalance_child(node, last_idx, scratch_rows);
        }
      }

      /// Repairs an underfull child (`rows.len() == BTREE_MIN_KEYS - 1`) by borrowing from an
      /// immediate sibling with surplus rows, or merging two adjacent siblings with their
      /// separator.
      fn rebalance_child(parent: &mut BTreeNode<Row>, child_idx: usize, scratch_rows: &mut Vec<Row>)
      where
        Row: CheapClone,
      {
        // Case 1: borrow from left sibling.
        if child_idx > 0 && parent.children[child_idx - 1].rows.len() > BTREE_MIN_KEYS {
          let _ = make_node_mut(&mut parent.children[child_idx - 1], scratch_rows);
          let _ = make_node_mut(&mut parent.children[child_idx], scratch_rows);
          let (borrowed_row, borrowed_child) = {
            let left = $ptr::get_mut(&mut parent.children[child_idx - 1])
              .expect("left sibling is uniquely owned");
            let row = left.rows.pop().expect("left sibling has surplus rows");
            let child = left.children.pop();
            (row, child)
          };
          let sep = mem::replace(&mut parent.rows[child_idx - 1], borrowed_row);
          let child =
            $ptr::get_mut(&mut parent.children[child_idx]).expect("child is uniquely owned");
          child.rows.insert(0, sep);
          if let Some(c) = borrowed_child {
            child.children.insert(0, c);
          }
          return;
        }

        // Case 2: borrow from right sibling.
        if child_idx + 1 < parent.children.len()
          && parent.children[child_idx + 1].rows.len() > BTREE_MIN_KEYS
        {
          let _ = make_node_mut(&mut parent.children[child_idx + 1], scratch_rows);
          let _ = make_node_mut(&mut parent.children[child_idx], scratch_rows);
          let (borrowed_row, borrowed_child) = {
            let right = $ptr::get_mut(&mut parent.children[child_idx + 1])
              .expect("right sibling is uniquely owned");
            let row = right.rows.remove(0);
            let child = if right.children.is_empty() {
              None
            } else {
              Some(right.children.remove(0))
            };
            (row, child)
          };
          let sep = mem::replace(&mut parent.rows[child_idx], borrowed_row);
          let child =
            $ptr::get_mut(&mut parent.children[child_idx]).expect("child is uniquely owned");
          child.rows.push(sep);
          if let Some(c) = borrowed_child {
            child.children.push(c);
          }
          return;
        }

        // Case 3: merge with an adjacent sibling.
        let (left_idx, right_idx) = if child_idx > 0 {
          (child_idx - 1, child_idx)
        } else {
          (0, 1)
        };
        let _ = make_node_mut(&mut parent.children[left_idx], scratch_rows);
        if $ptr::get_mut(&mut parent.children[right_idx]).is_some() {
          let sep = parent.rows.remove(left_idx);
          let mut right_ptr = parent.children.remove(right_idx);
          let right = $ptr::get_mut(&mut right_ptr).expect("right sibling is uniquely owned");
          let right_rows = mem::take(&mut right.rows);
          let right_children = mem::take(&mut right.children);
          let left =
            $ptr::get_mut(&mut parent.children[left_idx]).expect("left sibling is uniquely owned");
          left.rows.push(sep);
          left.rows.extend(right_rows);
          left.children.extend(right_children);
        } else {
          scratch_rows.clear();
          scratch_rows.reserve(parent.children[right_idx].rows.len());
          for r in &parent.children[right_idx].rows {
            scratch_rows.push(r.cheap_clone());
          }
          let right_rows = mem::take(scratch_rows);
          let right_children: Vec<_> = parent.children[right_idx]
            .children
            .iter()
            .map($ptr::clone)
            .collect();
          let sep = parent.rows.remove(left_idx);
          let _shared_right = parent.children.remove(right_idx);
          let left =
            $ptr::get_mut(&mut parent.children[left_idx]).expect("left sibling is uniquely owned");
          left.rows.push(sep);
          left.rows.extend(right_rows);
          left.children.extend(right_children);
        }
      }

      #[inline]
      pub(super) fn iter(&self) -> TreeIter<'_, Row> {
        TreeIter {
          root: &self.root,
          remaining: self.len,
          front: Vec::new(),
          front_init: false,
          back: Vec::new(),
          back_init: false,
        }
      }
    }

    /// Chooses the number of child nodes `k` when bulk-loading `n > BTREE_MAX_KEYS` sorted entries
    /// so every resulting node has size in `[BTREE_MIN_KEYS, BTREE_MAX_KEYS]`.
    fn choose_chunk_count(n: usize) -> usize {
      let m = n + 1;
      let min_k = m.div_ceil(BTREE_MAX_KEYS + 1);
      let max_k = m / (BTREE_MIN_KEYS + 1);
      debug_assert!(min_k >= 2 && min_k <= max_k);
      (m / (BTREE_MIN_KEYS + 4)).clamp(min_k, max_k)
    }

    type LevelOutput<Row> = (Vec<Row>, Vec<$ptr<BTreeNode<Row>>>);

    fn build_leaf_level<Row>(rows: Vec<Row>) -> LevelOutput<Row> {
      let n = rows.len();
      let k = choose_chunk_count(n);
      let leaf_total = n - (k - 1);
      let base = leaf_total / k;
      let rem = leaf_total % k;

      let mut iter = rows.into_iter();
      let mut separators = Vec::with_capacity(k - 1);
      let mut nodes = Vec::with_capacity(k);

      for i in 0..k {
        let sz = base + usize::from(i < rem);
        let mut leaf_rows = Vec::with_capacity(sz);
        leaf_rows.extend(iter.by_ref().take(sz));
        nodes.push($ptr::new(BTreeNode {
          rows: leaf_rows,
          children: Vec::new(),
        }));
        if i + 1 < k {
          separators.push(iter.next().expect("bulk-load separator"));
        }
      }
      debug_assert!(iter.next().is_none());
      (separators, nodes)
    }

    fn build_internal_level<Row>(
      rows: Vec<Row>,
      children: Vec<$ptr<BTreeNode<Row>>>,
    ) -> LevelOutput<Row> {
      let n = rows.len();
      debug_assert_eq!(children.len(), n + 1);
      let k = choose_chunk_count(n);
      let node_total = n - (k - 1);
      let base = node_total / k;
      let rem = node_total % k;

      let mut row_iter = rows.into_iter();
      let mut child_iter = children.into_iter();
      let mut next_separators = Vec::with_capacity(k - 1);
      let mut next_nodes = Vec::with_capacity(k);

      for i in 0..k {
        let sz = base + usize::from(i < rem);
        let mut node_rows = Vec::with_capacity(sz);
        node_rows.extend(row_iter.by_ref().take(sz));
        let mut node_children = Vec::with_capacity(sz + 1);
        node_children.extend(child_iter.by_ref().take(sz + 1));
        next_nodes.push($ptr::new(BTreeNode {
          rows: node_rows,
          children: node_children,
        }));
        if i + 1 < k {
          next_separators.push(row_iter.next().expect("bulk-load internal separator"));
        }
      }
      debug_assert!(row_iter.next().is_none());
      debug_assert!(child_iter.next().is_none());
      (next_separators, next_nodes)
    }

    pub(super) struct TreeIter<'a, Row> {
      root: &'a BTreeNode<Row>,
      remaining: usize,
      front: Vec<(&'a BTreeNode<Row>, usize)>,
      front_init: bool,
      back: Vec<(&'a BTreeNode<Row>, usize)>,
      back_init: bool,
    }

    impl<Row> Clone for TreeIter<'_, Row> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          root: self.root,
          remaining: self.remaining,
          front: self.front.clone(),
          front_init: self.front_init,
          back: self.back.clone(),
          back_init: self.back_init,
        }
      }
    }

    impl<'a, Row> TreeIter<'a, Row> {
      fn push_left_edge(
        stack: &mut Vec<(&'a BTreeNode<Row>, usize)>,
        mut node: &'a BTreeNode<Row>,
      ) {
        loop {
          stack.push((node, 0));
          match node.children.first() {
            Some(child) => node = child,
            None => break,
          }
        }
      }

      fn push_right_edge(
        stack: &mut Vec<(&'a BTreeNode<Row>, usize)>,
        mut node: &'a BTreeNode<Row>,
      ) {
        loop {
          stack.push((node, node.rows.len()));
          match node.children.last() {
            Some(child) => node = child,
            None => break,
          }
        }
      }
    }

    impl<'a, Row> Iterator for TreeIter<'a, Row> {
      type Item = &'a Row;

      fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
          return None;
        }
        if !self.front_init {
          Self::push_left_edge(&mut self.front, self.root);
          self.front_init = true;
        }
        loop {
          let (node, row_idx) = match self.front.last_mut() {
            Some((node, idx)) if *idx < node.rows.len() => {
              let cur = *idx;
              *idx += 1;
              (*node, cur)
            }
            Some(_) => {
              self.front.pop();
              continue;
            }
            None => return None,
          };
          let row = &node.rows[row_idx];
          if !node.children.is_empty() {
            Self::push_left_edge(&mut self.front, &node.children[row_idx + 1]);
          }
          self.remaining -= 1;
          return Some(row);
        }
      }

      #[inline]
      fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
      }
    }

    impl<Row> DoubleEndedIterator for TreeIter<'_, Row> {
      fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
          return None;
        }
        if !self.back_init {
          Self::push_right_edge(&mut self.back, self.root);
          self.back_init = true;
        }
        loop {
          let (node, row_idx) = match self.back.last_mut() {
            Some((node, idx)) if *idx > 0 => {
              *idx -= 1;
              (*node, *idx)
            }
            Some(_) => {
              self.back.pop();
              continue;
            }
            None => return None,
          };
          let row = &node.rows[row_idx];
          if !node.children.is_empty() {
            Self::push_right_edge(&mut self.back, &node.children[row_idx]);
          }
          self.remaining -= 1;
          return Some(row);
        }
      }
    }

    impl<Row> ExactSizeIterator for TreeIter<'_, Row> {}
    impl<Row> FusedIterator for TreeIter<'_, Row> {}

    #[cfg(test)]
    impl<Row> BTree<Row> {
      pub(super) fn root_ptr(&self) -> &$ptr<BTreeNode<Row>> {
        &self.root
      }

      pub(super) fn root_children(&self) -> &[$ptr<BTreeNode<Row>>] {
        &self.root.children
      }

      pub(super) fn height(&self) -> usize {
        let mut h = 1;
        let mut node: &BTreeNode<Row> = &self.root;
        while let Some(child) = node.children.first() {
          h += 1;
          node = child;
        }
        h
      }

      pub(super) fn assert_invariants<Pk>(&self)
      where
        Pk: PrimaryKey<Row>,
      {
        fn check<Row, Pk: PrimaryKey<Row>>(
          node: &BTreeNode<Row>,
          is_root: bool,
          depth: usize,
          leaf_depth: &mut Option<usize>,
          count: &mut usize,
        ) {
          if is_root {
            assert!(!node.rows.is_empty(), "root must be non-empty");
          } else {
            assert!(
              node.rows.len() >= BTREE_MIN_KEYS,
              "non-root underflow: {} < {BTREE_MIN_KEYS}",
              node.rows.len()
            );
          }
          assert!(
            node.rows.len() <= BTREE_MAX_KEYS,
            "node overflow: {} > {BTREE_MAX_KEYS}",
            node.rows.len()
          );
          for pair in node.rows.windows(2) {
            let a = Pk::extract(&pair[0]);
            let b = Pk::extract(&pair[1]);
            assert_eq!(
              cmp_radix_pair(&*a, &*b),
              core::cmp::Ordering::Less,
              "rows inside node must be strictly sorted"
            );
          }
          *count += node.rows.len();

          if node.children.is_empty() {
            match *leaf_depth {
              None => *leaf_depth = Some(depth),
              Some(d) => assert_eq!(d, depth, "all leaves must share the same depth"),
            }
          } else {
            assert_eq!(
              node.children.len(),
              node.rows.len() + 1,
              "internal node must have rows.len() + 1 children"
            );
            for (idx, child) in node.children.iter().enumerate() {
              check::<Row, Pk>(child, false, depth + 1, leaf_depth, count);
              if idx < node.rows.len() {
                let mut right_most: &BTreeNode<Row> = child;
                while let Some(c) = right_most.children.last() {
                  right_most = c;
                }
                let max_left = Pk::extract(right_most.rows.last().expect("non-empty leaf"));
                let sep = Pk::extract(&node.rows[idx]);
                assert_eq!(
                  cmp_radix_pair(&*max_left, &*sep),
                  core::cmp::Ordering::Less,
                  "left subtree max must be < separator"
                );
              }
              if idx > 0 {
                let mut left_most: &BTreeNode<Row> = child;
                while let Some(c) = left_most.children.first() {
                  left_most = c;
                }
                let min_right = Pk::extract(left_most.rows.first().expect("non-empty leaf"));
                let sep = Pk::extract(&node.rows[idx - 1]);
                assert_eq!(
                  cmp_radix_pair(&*sep, &*min_right),
                  core::cmp::Ordering::Less,
                  "separator must be < right subtree min"
                );
              }
            }
          }
        }

        let mut leaf_depth = None;
        let mut count = 0;
        check::<Row, Pk>(&self.root, true, 0, &mut leaf_depth, &mut count);
        assert_eq!(count, self.len, "cached len must match node count");
      }
    }
  };
}
