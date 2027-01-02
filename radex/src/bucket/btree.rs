macro_rules! define_btree {
  ($ptr:ident) => {
    use core::{alloc::Allocator, iter::FusedIterator, mem, slice};
    use std::{boxed::Box, vec::Vec};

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

    pub(super) struct BTreeNode<Row, A: Allocator> {
      rows: Vec<Row, A>,
      children: Vec<$ptr<Self, A>, A>,
    }

    impl<Row: CheapClone, A: Allocator + Clone> BTreeNode<Row, A> {
      fn clone_in(&self, alloc: &A) -> Self {
        let mut rows = Vec::with_capacity_in(self.rows.len(), alloc.clone());
        rows.extend(self.rows.iter().map(CheapClone::cheap_clone));
        let mut children = Vec::with_capacity_in(self.children.len(), alloc.clone());
        children.extend(self.children.iter().map($ptr::clone));
        Self { rows, children }
      }
    }

    enum InsertOutcome<Row, A: Allocator> {
      Replaced,
      Inserted,
      Split {
        median: Row,
        right: $ptr<BTreeNode<Row, A>, A>,
      },
    }

    /// Watch-less persistent copy-on-write B-tree storing rows sorted by primary key.
    ///
    /// Used as Tier 3 of [`BucketCore`](super::BucketCore) so low-cardinality secondary and multi
    /// indexes maintain `O(log N)` structural-sharing writes under live snapshots.
    pub(super) struct BTree<Row, A: Allocator> {
      root: $ptr<BTreeNode<Row, A>, A>,
      len: usize,
    }

    impl<Row, A: Allocator> Clone for BTree<Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          root: $ptr::clone(&self.root),
          len: self.len,
        }
      }
    }

    impl<Row, A: Allocator> BTree<Row, A> {
      #[inline]
      pub(super) fn allocator(&self) -> &A {
        $ptr::allocator(&self.root)
      }

      #[inline]
      pub(super) const fn len(&self) -> usize {
        self.len
      }

      #[inline]
      pub(super) fn first(&self) -> Option<&Row> {
        let mut node: &BTreeNode<Row, A> = &self.root;
        while let Some(child) = node.children.first() {
          node = child;
        }
        node.rows.first()
      }

      #[inline]
      pub(super) fn last(&self) -> Option<&Row> {
        let mut node: &BTreeNode<Row, A> = &self.root;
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
        let mut node: &BTreeNode<Row, A> = &self.root;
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

      #[inline]
      pub(super) fn iter(&self) -> TreeIter<'_, Row, A> {
        TreeIter::new(&self.root, self.len, self.allocator())
      }
    }

    impl<Row, A: Allocator + Clone> BTree<Row, A> {
      /// Bulk-loads a non-empty, strictly sorted `Vec<Row, A>` into a balanced B-tree in `O(N)`
      /// time with zero key comparisons.
      pub(super) fn from_sorted_vec(rows: Vec<Row, A>) -> Self {
        let total_len = rows.len();
        debug_assert!(total_len > 0);
        let alloc = rows.allocator().clone();
        if total_len <= BTREE_MAX_KEYS {
          return Self {
            root: $ptr::new_in(
              BTreeNode {
                rows,
                children: Vec::new_in(alloc.clone()),
              },
              alloc,
            ),
            len: total_len,
          };
        }

        let (mut separators, mut children) = build_leaf_level::<Row, A>(rows, &alloc);
        while separators.len() > BTREE_MAX_KEYS {
          (separators, children) = build_internal_level::<Row, A>(separators, children, &alloc);
        }

        Self {
          root: $ptr::new_in(
            BTreeNode {
              rows: separators,
              children,
            },
            alloc,
          ),
          len: total_len,
        }
      }

      /// Drains all rows in ascending primary-key order into a flat `Vec<Row, A>` (used when
      /// demoting a small tree back to `Small`). Moves elements without cloning when nodes are
      /// uniquely owned.
      pub(super) fn into_sorted_vec(self) -> Vec<Row, A>
      where
        Row: CheapClone,
      {
        let mut out = Vec::with_capacity_in(self.len, self.allocator().clone());
        Self::drain_node(self.root, &mut out);
        out
      }

      fn drain_node(node_ptr: $ptr<BTreeNode<Row, A>, A>, out: &mut Vec<Row, A>)
      where
        Row: CheapClone,
      {
        match $ptr::try_unwrap(node_ptr) {
          Ok(node) => {
            if node.children.is_empty() {
              out.extend(node.rows);
            } else {
              let mut child_iter = node.children.into_iter();
              for row in node.rows {
                if let Some(child) = child_iter.next() {
                  Self::drain_node(child, out);
                }
                out.push(row);
              }
              if let Some(last_child) = child_iter.next() {
                Self::drain_node(last_child, out);
              }
            }
          }
          Err(shared) => Self::collect_node_ref(&shared, out),
        }
      }

      fn collect_node_ref(node: &BTreeNode<Row, A>, out: &mut Vec<Row, A>)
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

      pub(super) fn insert<Pk, K>(mut self, pk: &K, row: Row) -> Self
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match Self::insert_rec::<Pk, K>(&mut self.root, pk, row) {
          InsertOutcome::Replaced => self,
          InsertOutcome::Inserted => {
            self.len += 1;
            self
          }
          InsertOutcome::Split { median, right } => {
            let alloc = self.allocator().clone();
            let mut rows = Vec::with_capacity_in(1, alloc.clone());
            rows.push(median);
            let mut children = Vec::with_capacity_in(2, alloc.clone());
            children.push(self.root);
            children.push(right);
            Self {
              root: $ptr::new_in(BTreeNode { rows, children }, alloc),
              len: self.len + 1,
            }
          }
        }
      }

      fn insert_rec<Pk, K>(
        node_ptr: &mut $ptr<BTreeNode<Row, A>, A>,
        pk: &K,
        row: Row,
      ) -> InsertOutcome<Row, A>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        let node = $ptr::make_mut_with(node_ptr, BTreeNode::clone_in);
        match node.rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        }) {
          Ok(idx) => {
            node.rows[idx] = row;
            InsertOutcome::Replaced
          }
          Err(idx) => {
            if node.children.is_empty() {
              node.rows.insert(idx, row);
              if node.rows.len() <= BTREE_MAX_KEYS {
                return InsertOutcome::Inserted;
              }
              let right_rows = node.rows.split_off(BTREE_B);
              let median = node.rows.pop().expect("split node has left half");
              let alloc = node.rows.allocator().clone();
              return InsertOutcome::Split {
                median,
                right: $ptr::new_in(
                  BTreeNode {
                    rows: right_rows,
                    children: Vec::new_in(alloc.clone()),
                  },
                  alloc,
                ),
              };
            }

            match Self::insert_rec::<Pk, K>(&mut node.children[idx], pk, row) {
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
                let alloc = node.rows.allocator().clone();
                InsertOutcome::Split {
                  median: promoted,
                  right: $ptr::new_in(
                    BTreeNode {
                      rows: right_rows,
                      children: right_children,
                    },
                    alloc,
                  ),
                }
              }
            }
          }
        }
      }

      pub(super) fn remove<Pk, K>(mut self, pk: &K) -> Option<Self>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        if Self::remove_rec::<Pk, K>(&mut self.root, pk) {
          self.len -= 1;
          if self.len == 0 {
            return None;
          }
          if self.root.rows.is_empty() && !self.root.children.is_empty() {
            self.root = match $ptr::try_unwrap(self.root) {
              Ok(mut root) => root.children.pop().expect("collapsed root has one child"),
              Err(shared) => $ptr::clone(&shared.children[0]),
            };
          }
        }
        Some(self)
      }

      fn remove_rec<Pk, K>(node_ptr: &mut $ptr<BTreeNode<Row, A>, A>, pk: &K) -> bool
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        if !$ptr::is_unique(node_ptr) {
          let alloc = $ptr::allocator(node_ptr);
          let Some(replacement) = Self::remove_shared::<Pk, K>(node_ptr, alloc, pk) else {
            return false;
          };
          *node_ptr = replacement;
          return true;
        }
        let node = $ptr::make_mut_with(node_ptr, BTreeNode::clone_in);
        match node.rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        }) {
          Ok(idx) => {
            if node.children.is_empty() {
              node.rows.remove(idx);
              return true;
            }
            let pred = Self::remove_max(&mut node.children[idx]);
            node.rows[idx] = pred;
            if node.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(node, idx);
            }
            true
          }
          Err(idx) => {
            if node.children.is_empty() {
              return false;
            }
            let removed = Self::remove_rec::<Pk, K>(&mut node.children[idx], pk);
            if removed && node.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(node, idx);
            }
            removed
          }
        }
      }

      fn remove_shared<Pk, K>(
        node: &BTreeNode<Row, A>,
        alloc: &A,
        pk: &K,
      ) -> Option<$ptr<BTreeNode<Row, A>, A>>
      where
        Pk: PrimaryKey<Row>,
        K: RadixKey<Owned = <Pk::Key as RadixKey>::Owned> + ?Sized,
        Row: CheapClone,
      {
        match node.rows.binary_search_by(|r| {
          let r_pk = Pk::extract(r);
          cmp_radix_pair(&*r_pk, pk)
        }) {
          Ok(idx) => {
            if node.children.is_empty() {
              // One place more than rows are left: a leaf below the minimum gets the separator.
              let mut rows = Vec::with_capacity_in(node.rows.len(), alloc.clone());
              rows.extend(node.rows[..idx].iter().map(CheapClone::cheap_clone));
              rows.extend(node.rows[idx + 1..].iter().map(CheapClone::cheap_clone));
              return Some($ptr::new_in(
                BTreeNode {
                  rows,
                  children: Vec::new_in(alloc.clone()),
                },
                alloc.clone(),
              ));
            }
            let mut cloned = node.clone_in(alloc);
            let pred = Self::remove_max(&mut cloned.children[idx]);
            cloned.rows[idx] = pred;
            if cloned.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(&mut cloned, idx);
            }
            Some($ptr::new_in(cloned, alloc.clone()))
          }
          Err(idx) => {
            if node.children.is_empty() {
              return None;
            }
            let new_child = Self::remove_shared::<Pk, K>(&node.children[idx], alloc, pk)?;
            let mut rows = Vec::with_capacity_in(node.rows.len(), alloc.clone());
            rows.extend(node.rows.iter().map(CheapClone::cheap_clone));
            let mut children = Vec::with_capacity_in(node.children.len(), alloc.clone());
            children.extend(node.children[..idx].iter().map($ptr::clone));
            children.push(new_child);
            children.extend(node.children[idx + 1..].iter().map($ptr::clone));
            let mut cloned = BTreeNode { rows, children };
            if cloned.children[idx].rows.len() < BTREE_MIN_KEYS {
              Self::rebalance_child(&mut cloned, idx);
            }
            Some($ptr::new_in(cloned, alloc.clone()))
          }
        }
      }

      fn remove_max(node_ptr: &mut $ptr<BTreeNode<Row, A>, A>) -> Row
      where
        Row: CheapClone,
      {
        let node = $ptr::make_mut_with(node_ptr, BTreeNode::clone_in);
        if node.children.is_empty() {
          return node.rows.pop().expect("non-empty leaf");
        }
        let last_idx = node.children.len() - 1;
        let max_row = Self::remove_max(&mut node.children[last_idx]);
        if node.children[last_idx].rows.len() < BTREE_MIN_KEYS {
          Self::rebalance_child(node, last_idx);
        }
        max_row
      }

      /// Repairs an underfull child (`rows.len() == BTREE_MIN_KEYS - 1`) by borrowing from an
      /// immediate sibling with surplus rows, or merging two adjacent siblings with their
      /// separator.
      fn rebalance_child(parent: &mut BTreeNode<Row, A>, child_idx: usize)
      where
        Row: CheapClone,
      {
        if child_idx > 0 && parent.children[child_idx - 1].rows.len() > BTREE_MIN_KEYS {
          let (borrowed_row, borrowed_child) = {
            let left =
              $ptr::make_mut_with(&mut parent.children[child_idx - 1], BTreeNode::clone_in);
            let row = left.rows.pop().expect("left sibling has surplus rows");
            let child = left.children.pop();
            (row, child)
          };
          let sep = mem::replace(&mut parent.rows[child_idx - 1], borrowed_row);
          let child = $ptr::make_mut_with(&mut parent.children[child_idx], BTreeNode::clone_in);
          child.rows.insert(0, sep);
          if let Some(c) = borrowed_child {
            child.children.insert(0, c);
          }
          return;
        }

        if child_idx + 1 < parent.children.len()
          && parent.children[child_idx + 1].rows.len() > BTREE_MIN_KEYS
        {
          let (borrowed_row, borrowed_child) = {
            let right =
              $ptr::make_mut_with(&mut parent.children[child_idx + 1], BTreeNode::clone_in);
            let row = right.rows.remove(0);
            let child = if right.children.is_empty() {
              None
            } else {
              Some(right.children.remove(0))
            };
            (row, child)
          };
          let sep = mem::replace(&mut parent.rows[child_idx], borrowed_row);
          let child = $ptr::make_mut_with(&mut parent.children[child_idx], BTreeNode::clone_in);
          child.rows.push(sep);
          if let Some(c) = borrowed_child {
            child.children.push(c);
          }
          return;
        }

        let (left_idx, right_idx) = if child_idx > 0 {
          (child_idx - 1, child_idx)
        } else {
          (0, 1)
        };
        let sep = parent.rows.remove(left_idx);
        let right_ptr = parent.children.remove(right_idx);
        let left = $ptr::make_mut_with(&mut parent.children[left_idx], BTreeNode::clone_in);
        left.rows.push(sep);
        match $ptr::try_unwrap(right_ptr) {
          Ok(right) => {
            left.rows.extend(right.rows);
            left.children.extend(right.children);
          }
          Err(shared) => {
            left
              .rows
              .extend(shared.rows.iter().map(CheapClone::cheap_clone));
            left
              .children
              .extend(shared.children.iter().map($ptr::clone));
          }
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

    type LevelOutput<Row, A> = (Vec<Row, A>, Vec<$ptr<BTreeNode<Row, A>, A>, A>);

    fn build_leaf_level<Row, A: Allocator + Clone>(
      rows: Vec<Row, A>,
      alloc: &A,
    ) -> LevelOutput<Row, A> {
      let n = rows.len();
      let k = choose_chunk_count(n);
      let leaf_total = n - (k - 1);
      let base = leaf_total / k;
      let rem = leaf_total % k;

      let mut iter = rows.into_iter();
      let mut separators = Vec::with_capacity_in(k - 1, alloc.clone());
      let mut nodes = Vec::with_capacity_in(k, alloc.clone());

      for i in 0..k {
        let sz = base + usize::from(i < rem);
        let mut leaf_rows = Vec::with_capacity_in(sz, alloc.clone());
        leaf_rows.extend(iter.by_ref().take(sz));
        nodes.push($ptr::new_in(
          BTreeNode {
            rows: leaf_rows,
            children: Vec::new_in(alloc.clone()),
          },
          alloc.clone(),
        ));
        if i + 1 < k {
          separators.push(iter.next().expect("bulk-load separator"));
        }
      }
      debug_assert!(iter.next().is_none());
      (separators, nodes)
    }

    fn build_internal_level<Row, A: Allocator + Clone>(
      rows: Vec<Row, A>,
      children: Vec<$ptr<BTreeNode<Row, A>, A>, A>,
      alloc: &A,
    ) -> LevelOutput<Row, A> {
      let n = rows.len();
      debug_assert_eq!(children.len(), n + 1);
      let k = choose_chunk_count(n);
      let node_total = n - (k - 1);
      let base = node_total / k;
      let rem = node_total % k;

      let mut row_iter = rows.into_iter();
      let mut child_iter = children.into_iter();
      let mut next_separators = Vec::with_capacity_in(k - 1, alloc.clone());
      let mut next_nodes = Vec::with_capacity_in(k, alloc.clone());

      for i in 0..k {
        let sz = base + usize::from(i < rem);
        let mut node_rows = Vec::with_capacity_in(sz, alloc.clone());
        node_rows.extend(row_iter.by_ref().take(sz));
        let mut node_children = Vec::with_capacity_in(sz + 1, alloc.clone());
        node_children.extend(child_iter.by_ref().take(sz + 1));
        next_nodes.push($ptr::new_in(
          BTreeNode {
            rows: node_rows,
            children: node_children,
          },
          alloc.clone(),
        ));
        if i + 1 < k {
          next_separators.push(row_iter.next().expect("bulk-load internal separator"));
        }
      }
      debug_assert!(row_iter.next().is_none());
      debug_assert!(child_iter.next().is_none());
      (next_separators, next_nodes)
    }

    /// Inline stack capacity for `TreeCursor` (covers trees up to height 6, i.e. >260k rows per
    /// bucket with `BTREE_B = 8`, without heap allocation; taller trees spill to `overflow`).
    const TREE_ITER_INLINE_CAP: usize = 6;

    type OverflowStack<'a, Row, A> = Vec<(&'a BTreeNode<Row, A>, usize), A>;

    struct TreeCursor<'a, Row, A: Allocator> {
      nodes: [&'a BTreeNode<Row, A>; TREE_ITER_INLINE_CAP],
      indices: [u8; TREE_ITER_INLINE_CAP],
      len: u8,
      init: bool,
      alloc: &'a A,
      overflow: Option<Box<OverflowStack<'a, Row, A>, A>>,
    }

    impl<Row, A: Allocator + Clone> Clone for TreeCursor<'_, Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          nodes: self.nodes,
          indices: self.indices,
          len: self.len,
          init: self.init,
          alloc: self.alloc,
          overflow: self.overflow.clone(),
        }
      }
    }

    impl<'a, Row, A: Allocator> TreeCursor<'a, Row, A> {
      #[inline]
      const fn new(root: &'a BTreeNode<Row, A>, alloc: &'a A) -> Self {
        const { assert!(BTREE_MAX_KEYS <= u8::MAX as usize) };
        Self {
          nodes: [root; TREE_ITER_INLINE_CAP],
          indices: [0; TREE_ITER_INLINE_CAP],
          len: 0,
          init: false,
          alloc,
          overflow: None,
        }
      }

      #[inline]
      fn next_forward(&mut self) -> Option<(&'a BTreeNode<Row, A>, usize)> {
        loop {
          if let Some(overflow) = self.overflow.as_mut()
            && let Some((node, idx)) = overflow.last_mut()
          {
            if *idx < node.rows.len() {
              let cur = *idx;
              *idx += 1;
              return Some((*node, cur));
            }
            overflow.pop();
            continue;
          }
          if self.len == 0 {
            return None;
          }
          let top = usize::from(self.len - 1);
          let node = self.nodes[top];
          let idx = usize::from(self.indices[top]);
          if idx < node.rows.len() {
            self.indices[top] = (idx + 1) as u8;
            return Some((node, idx));
          }
          self.len -= 1;
        }
      }

      #[inline]
      fn next_backward(&mut self) -> Option<(&'a BTreeNode<Row, A>, usize)> {
        loop {
          if let Some(overflow) = self.overflow.as_mut()
            && let Some((node, idx)) = overflow.last_mut()
          {
            if *idx > 0 {
              *idx -= 1;
              return Some((*node, *idx));
            }
            overflow.pop();
            continue;
          }
          if self.len == 0 {
            return None;
          }
          let top = usize::from(self.len - 1);
          let node = self.nodes[top];
          let idx = usize::from(self.indices[top]);
          if idx > 0 {
            let next_idx = idx - 1;
            self.indices[top] = next_idx as u8;
            return Some((node, next_idx));
          }
          self.len -= 1;
        }
      }
    }

    impl<'a, Row, A: Allocator + Clone> TreeCursor<'a, Row, A> {
      #[inline]
      fn push(&mut self, node: &'a BTreeNode<Row, A>, idx: usize) {
        let len = usize::from(self.len);
        if len < TREE_ITER_INLINE_CAP {
          self.nodes[len] = node;
          self.indices[len] = idx as u8;
          self.len += 1;
        } else {
          self
            .overflow
            .get_or_insert_with(|| Box::new_in(Vec::new_in(self.alloc.clone()), self.alloc.clone()))
            .push((node, idx));
        }
      }
    }

    pub(super) struct TreeIter<'a, Row, A: Allocator> {
      root: &'a BTreeNode<Row, A>,
      remaining: usize,
      front_leaf: slice::Iter<'a, Row>,
      back_leaf: slice::Iter<'a, Row>,
      front: TreeCursor<'a, Row, A>,
      back: TreeCursor<'a, Row, A>,
    }

    impl<Row, A: Allocator + Clone> Clone for TreeIter<'_, Row, A> {
      #[inline]
      fn clone(&self) -> Self {
        Self {
          root: self.root,
          remaining: self.remaining,
          front_leaf: self.front_leaf.clone(),
          back_leaf: self.back_leaf.clone(),
          front: self.front.clone(),
          back: self.back.clone(),
        }
      }
    }

    impl<'a, Row, A: Allocator> TreeIter<'a, Row, A> {
      #[inline]
      fn new(root: &'a BTreeNode<Row, A>, len: usize, alloc: &'a A) -> Self {
        Self {
          root,
          remaining: len,
          front_leaf: [].iter(),
          back_leaf: [].iter(),
          front: TreeCursor::new(root, alloc),
          back: TreeCursor::new(root, alloc),
        }
      }
    }

    impl<'a, Row, A: Allocator + Clone> TreeIter<'a, Row, A> {
      #[inline]
      fn descend_left(&mut self, mut node: &'a BTreeNode<Row, A>) {
        while !node.children.is_empty() {
          self.front.push(node, 0);
          node = &node.children[0];
        }
        self.front_leaf = node.rows.iter();
      }

      #[inline]
      fn descend_right(&mut self, mut node: &'a BTreeNode<Row, A>) {
        while !node.children.is_empty() {
          self.back.push(node, node.rows.len());
          node = node.children.last().expect("internal node has children");
        }
        self.back_leaf = node.rows.iter();
      }

      #[cold]
      #[inline(never)]
      fn next_slow(&mut self) -> Option<&'a Row> {
        if !self.front.init {
          self.front.init = true;
          self.descend_left(self.root);
          if let Some(row) = self.front_leaf.next() {
            self.remaining -= 1;
            return Some(row);
          }
        }
        let (node, row_idx) = self.front.next_forward()?;
        let row = &node.rows[row_idx];
        self.descend_left(&node.children[row_idx + 1]);
        self.remaining -= 1;
        Some(row)
      }

      #[cold]
      #[inline(never)]
      fn next_back_slow(&mut self) -> Option<&'a Row> {
        if !self.back.init {
          self.back.init = true;
          self.descend_right(self.root);
          if let Some(row) = self.back_leaf.next_back() {
            self.remaining -= 1;
            return Some(row);
          }
        }
        let (node, row_idx) = self.back.next_backward()?;
        let row = &node.rows[row_idx];
        self.descend_right(&node.children[row_idx]);
        self.remaining -= 1;
        Some(row)
      }
    }

    impl<'a, Row, A: Allocator + Clone> Iterator for TreeIter<'a, Row, A> {
      type Item = &'a Row;

      #[inline]
      fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
          return None;
        }
        if let Some(row) = self.front_leaf.next() {
          self.remaining -= 1;
          return Some(row);
        }
        self.next_slow()
      }

      #[inline]
      fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
      }
    }

    impl<Row, A: Allocator + Clone> DoubleEndedIterator for TreeIter<'_, Row, A> {
      #[inline]
      fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
          return None;
        }
        if let Some(row) = self.back_leaf.next_back() {
          self.remaining -= 1;
          return Some(row);
        }
        self.next_back_slow()
      }
    }

    impl<Row, A: Allocator + Clone> ExactSizeIterator for TreeIter<'_, Row, A> {}
    impl<Row, A: Allocator + Clone> FusedIterator for TreeIter<'_, Row, A> {}

    #[cfg(test)]
    impl<Row, A: Allocator> BTree<Row, A> {
      pub(super) fn root_ptr(&self) -> &$ptr<BTreeNode<Row, A>, A> {
        &self.root
      }

      pub(super) fn root_children(&self) -> &[$ptr<BTreeNode<Row, A>, A>] {
        &self.root.children
      }

      pub(super) fn height(&self) -> usize {
        let mut h = 1;
        let mut node: &BTreeNode<Row, A> = &self.root;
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
        fn check<Row, Pk: PrimaryKey<Row>, A: Allocator>(
          node: &BTreeNode<Row, A>,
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
              check::<Row, Pk, A>(child, false, depth + 1, leaf_depth, count);
              if idx < node.rows.len() {
                let mut right_most: &BTreeNode<Row, A> = child;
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
                let mut left_most: &BTreeNode<Row, A> = child;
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
        check::<Row, Pk, A>(&self.root, true, 0, &mut leaf_depth, &mut count);
        assert_eq!(count, self.len, "cached len must match node count");
      }
    }
  };
}
