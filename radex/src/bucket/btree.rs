use core::{iter::FusedIterator, mem};
use std::{vec, vec::Vec};

use cheap_clone::CheapClone;

use super::PtrKind;
use crate::{PrimaryKey, QueryKey, key::cmp_radix_keys};

/// Minimum degree of the internal COW B-tree.
///
/// Non-root nodes hold between `BTREE_MIN_KEYS` (7) and `BTREE_MAX_KEYS` (15) rows;
/// internal nodes hold `rows.len() + 1` children (8..=16).
pub(super) const BTREE_B: usize = 8;
pub(super) const BTREE_MIN_KEYS: usize = BTREE_B - 1;
pub(super) const BTREE_MAX_KEYS: usize = 2 * BTREE_B - 1;

pub(super) struct BTreeNode<P: PtrKind, Row> {
  rows: Vec<Row>,
  children: Vec<P::Ptr<Self>>,
}

impl<P: PtrKind, Row: CheapClone> Clone for BTreeNode<P, Row> {
  fn clone(&self) -> Self {
    Self {
      rows: self.rows.iter().map(CheapClone::cheap_clone).collect(),
      children: self.children.iter().map(P::clone_ptr).collect(),
    }
  }
}

enum InsertOutcome<P: PtrKind, Row> {
  Replaced,
  Inserted,
  Split {
    median: Row,
    right: P::Ptr<BTreeNode<P, Row>>,
  },
}

/// Watch-less persistent copy-on-write B-tree storing rows sorted by primary key.
///
/// Used as Tier 3 of [`BucketCore`](super::BucketCore) so low-cardinality secondary and multi
/// indexes maintain `O(log N)` structural-sharing COW writes even under long-lived snapshots.
pub(super) struct BTree<P: PtrKind, Row> {
  root: P::Ptr<BTreeNode<P, Row>>,
  len: usize,
}

impl<P: PtrKind, Row> Clone for BTree<P, Row> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      root: P::clone_ptr(&self.root),
      len: self.len,
    }
  }
}

impl<P: PtrKind, Row> BTree<P, Row> {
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
        root: P::new(BTreeNode {
          rows,
          children: Vec::new(),
        }),
        len: total_len,
      };
    }

    let (mut separators, mut children) = build_leaf_level::<P, Row>(rows);
    while separators.len() > BTREE_MAX_KEYS {
      (separators, children) = build_internal_level::<P, Row>(separators, children);
    }

    Self {
      root: P::new(BTreeNode {
        rows: separators,
        children,
      }),
      len: total_len,
    }
  }

  /// Drains all rows in ascending primary-key order into a flat `Vec<Row>` (used when demoting
  /// a small tree back to `Small`). Moves elements without cloning when nodes are uniquely owned.
  pub(super) fn into_sorted_vec(self) -> Vec<Row>
  where
    Row: CheapClone,
  {
    let mut out = Vec::with_capacity(self.len);
    Self::drain_node(self.root, &mut out);
    out
  }

  fn drain_node(node_ptr: P::Ptr<BTreeNode<P, Row>>, out: &mut Vec<Row>)
  where
    Row: CheapClone,
  {
    match P::try_unwrap(node_ptr) {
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

  fn collect_node_ref(node: &BTreeNode<P, Row>, out: &mut Vec<Row>)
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
    let mut node: &BTreeNode<P, Row> = &self.root;
    while let Some(child) = node.children.first() {
      node = child;
    }
    node.rows.first()
  }

  #[inline]
  pub(super) fn last(&self) -> Option<&Row> {
    let mut node: &BTreeNode<P, Row> = &self.root;
    while let Some(child) = node.children.last() {
      node = child;
    }
    node.rows.last()
  }

  pub(super) fn get<Pk, Q>(&self, pk: &Q) -> Option<&Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let mut node: &BTreeNode<P, Row> = &self.root;
    loop {
      match node.rows.binary_search_by(|r| {
        let r_pk = Pk::extract(r);
        cmp_radix_keys(&*r_pk, pk)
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

  pub(super) fn insert<Pk, Q>(mut self, pk: &Q, row: Row) -> Self
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    match Self::insert_rec::<Pk, Q>(&mut self.root, pk, row) {
      InsertOutcome::Replaced => self,
      InsertOutcome::Inserted => {
        self.len += 1;
        self
      }
      InsertOutcome::Split { median, right } => Self {
        root: P::new(BTreeNode {
          rows: vec![median],
          children: vec![self.root, right],
        }),
        len: self.len + 1,
      },
    }
  }

  fn insert_rec<Pk, Q>(
    node_ptr: &mut P::Ptr<BTreeNode<P, Row>>,
    pk: &Q,
    row: Row,
  ) -> InsertOutcome<P, Row>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    let node = P::make_mut(node_ptr);
    match node.rows.binary_search_by(|r| {
      let r_pk = Pk::extract(r);
      cmp_radix_keys(&*r_pk, pk)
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
          return InsertOutcome::Split {
            median,
            right: P::new(BTreeNode {
              rows: right_rows,
              children: Vec::new(),
            }),
          };
        }

        match Self::insert_rec::<Pk, Q>(&mut node.children[idx], pk, row) {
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
              right: P::new(BTreeNode {
                rows: right_rows,
                children: right_children,
              }),
            }
          }
        }
      }
    }
  }

  pub(super) fn remove<Pk, Q>(mut self, pk: &Q) -> Option<Self>
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    // Avoid any COW path-copying when removing an absent key.
    if self.get::<Pk, Q>(pk).is_none() {
      return Some(self);
    }

    if Self::remove_rec::<Pk, Q>(&mut self.root, pk) {
      self.len -= 1;
      if self.len == 0 {
        return None;
      }
      if self.root.rows.is_empty() && !self.root.children.is_empty() {
        self.root = match P::try_unwrap(self.root) {
          Ok(mut root) => root.children.pop().expect("collapsed root has one child"),
          Err(shared) => P::clone_ptr(&shared.children[0]),
        };
      }
    }
    Some(self)
  }

  fn remove_rec<Pk, Q>(node_ptr: &mut P::Ptr<BTreeNode<P, Row>>, pk: &Q) -> bool
  where
    Pk: PrimaryKey<Row>,
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    let node = P::make_mut(node_ptr);
    match node.rows.binary_search_by(|r| {
      let r_pk = Pk::extract(r);
      cmp_radix_keys(&*r_pk, pk)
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
        let removed = Self::remove_rec::<Pk, Q>(&mut node.children[idx], pk);
        if removed && node.children[idx].rows.len() < BTREE_MIN_KEYS {
          Self::rebalance_child(node, idx);
        }
        removed
      }
    }
  }

  fn remove_max(node_ptr: &mut P::Ptr<BTreeNode<P, Row>>) -> Row
  where
    Row: CheapClone,
  {
    let node = P::make_mut(node_ptr);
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
  /// immediate sibling with surplus rows, or merging two adjacent siblings with their separator.
  fn rebalance_child(parent: &mut BTreeNode<P, Row>, child_idx: usize)
  where
    Row: CheapClone,
  {
    // Case 1: borrow from left sibling.
    if child_idx > 0 && parent.children[child_idx - 1].rows.len() > BTREE_MIN_KEYS {
      let (borrowed_row, borrowed_child) = {
        let left = P::make_mut(&mut parent.children[child_idx - 1]);
        let row = left.rows.pop().expect("left sibling has surplus rows");
        let child = left.children.pop();
        (row, child)
      };
      let sep = mem::replace(&mut parent.rows[child_idx - 1], borrowed_row);
      let child = P::make_mut(&mut parent.children[child_idx]);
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
      let (borrowed_row, borrowed_child) = {
        let right = P::make_mut(&mut parent.children[child_idx + 1]);
        let row = right.rows.remove(0);
        let child = if right.children.is_empty() {
          None
        } else {
          Some(right.children.remove(0))
        };
        (row, child)
      };
      let sep = mem::replace(&mut parent.rows[child_idx], borrowed_row);
      let child = P::make_mut(&mut parent.children[child_idx]);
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
    let sep = parent.rows.remove(left_idx);
    let right_ptr = parent.children.remove(right_idx);
    let left = P::make_mut(&mut parent.children[left_idx]);
    left.rows.push(sep);
    match P::try_unwrap(right_ptr) {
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
          .extend(shared.children.iter().map(P::clone_ptr));
      }
    }
  }

  #[inline]
  pub(super) fn iter(&self) -> TreeIter<'_, P, Row> {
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

/// Chooses the number of child nodes `k` when bulk-loading `n > BTREE_MAX_KEYS` sorted entries so
/// every resulting node has size in `[BTREE_MIN_KEYS, BTREE_MAX_KEYS]`.
fn choose_chunk_count(n: usize) -> usize {
  let m = n + 1;
  let min_k = m.div_ceil(BTREE_MAX_KEYS + 1);
  let max_k = m / (BTREE_MIN_KEYS + 1);
  debug_assert!(min_k >= 2 && min_k <= max_k);
  (m / (BTREE_MIN_KEYS + 4)).clamp(min_k, max_k)
}

type LevelOutput<P, Row> = (Vec<Row>, Vec<<P as PtrKind>::Ptr<BTreeNode<P, Row>>>);

fn build_leaf_level<P: PtrKind, Row>(rows: Vec<Row>) -> LevelOutput<P, Row> {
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
    nodes.push(P::new(BTreeNode {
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

fn build_internal_level<P: PtrKind, Row>(
  rows: Vec<Row>,
  children: Vec<P::Ptr<BTreeNode<P, Row>>>,
) -> LevelOutput<P, Row> {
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
    next_nodes.push(P::new(BTreeNode {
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

pub(super) struct TreeIter<'a, P: PtrKind, Row> {
  root: &'a BTreeNode<P, Row>,
  remaining: usize,
  front: Vec<(&'a BTreeNode<P, Row>, usize)>,
  front_init: bool,
  back: Vec<(&'a BTreeNode<P, Row>, usize)>,
  back_init: bool,
}

impl<'a, P: PtrKind, Row> TreeIter<'a, P, Row> {
  fn push_left_edge(
    stack: &mut Vec<(&'a BTreeNode<P, Row>, usize)>,
    mut node: &'a BTreeNode<P, Row>,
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
    stack: &mut Vec<(&'a BTreeNode<P, Row>, usize)>,
    mut node: &'a BTreeNode<P, Row>,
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

impl<'a, P: PtrKind, Row> Iterator for TreeIter<'a, P, Row> {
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

impl<P: PtrKind, Row> DoubleEndedIterator for TreeIter<'_, P, Row> {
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

impl<P: PtrKind, Row> ExactSizeIterator for TreeIter<'_, P, Row> {}
impl<P: PtrKind, Row> FusedIterator for TreeIter<'_, P, Row> {}

#[cfg(test)]
impl<P: PtrKind, Row> BTree<P, Row> {
  pub(super) fn root_ptr(&self) -> &P::Ptr<BTreeNode<P, Row>> {
    &self.root
  }

  pub(super) fn root_children(&self) -> &[P::Ptr<BTreeNode<P, Row>>] {
    &self.root.children
  }

  pub(super) fn height(&self) -> usize {
    let mut h = 1;
    let mut node: &BTreeNode<P, Row> = &self.root;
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
    fn check<P: PtrKind, Row, Pk: PrimaryKey<Row>>(
      node: &BTreeNode<P, Row>,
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
          cmp_radix_keys(&*a, &*b),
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
          check::<P, Row, Pk>(child, false, depth + 1, leaf_depth, count);
          if idx < node.rows.len() {
            let mut right_most: &BTreeNode<P, Row> = child;
            while let Some(c) = right_most.children.last() {
              right_most = c;
            }
            let max_left = Pk::extract(right_most.rows.last().expect("non-empty leaf"));
            let sep = Pk::extract(&node.rows[idx]);
            assert_eq!(
              cmp_radix_keys(&*max_left, &*sep),
              core::cmp::Ordering::Less,
              "left subtree max must be < separator"
            );
          }
          if idx > 0 {
            let mut left_most: &BTreeNode<P, Row> = child;
            while let Some(c) = left_most.children.first() {
              left_most = c;
            }
            let min_right = Pk::extract(left_most.rows.first().expect("non-empty leaf"));
            let sep = Pk::extract(&node.rows[idx - 1]);
            assert_eq!(
              cmp_radix_keys(&*sep, &*min_right),
              core::cmp::Ordering::Less,
              "separator must be < right subtree min"
            );
          }
        }
      }
    }

    let mut leaf_depth = None;
    let mut count = 0;
    check::<P, Row, Pk>(&self.root, true, 0, &mut leaf_depth, &mut count);
    assert_eq!(count, self.len, "cached len must match node count");
  }
}
