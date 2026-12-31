use std::{collections::BTreeMap, format, string::String, vec::Vec};

use cheap_clone::CheapClone;

use super::{Bucket, BucketIter, BucketTier, SMALL_PROMOTE_THRESHOLD, TREE_DEMOTE_THRESHOLD};
use crate::PrimaryKey;

struct SelfId;

impl PrimaryKey<u64> for SelfId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &u64) -> Self::Ref<'_> {
    row
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KeyedRow {
  id: u64,
  ver: u32,
}

impl CheapClone for KeyedRow {}

struct KeyedRowId;

impl PrimaryKey<KeyedRow> for KeyedRowId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &KeyedRow) -> Self::Ref<'_> {
    &row.id
  }
}

#[test]
fn bucket_is_send_and_sync() {
  fn assert_send_sync<T: Send + Sync>() {}
  assert_send_sync::<Bucket<u64>>();
  assert_send_sync::<Bucket<KeyedRow>>();
}

#[test]
fn bucket_single_promote_replace_demote_prune() {
  let b = Bucket::single(20u64);
  assert_eq!(b.tier(), BucketTier::Single);
  assert_eq!(b.len(), 1);
  assert!(!b.is_empty());
  assert_eq!(b.first(), Some(&20));
  assert_eq!(b.last(), Some(&20));
  assert_eq!(b.get::<SelfId, _>(&20u64), Some(&20));
  assert_eq!(b.get::<SelfId, _>(&99u64), None);
  b.assert_invariants::<SelfId>();

  // Promote Single -> Small in sorted order.
  let b = b
    .insert::<SelfId, _>(&10u64, 10)
    .insert::<SelfId, _>(&30u64, 30);
  assert_eq!(b.tier(), BucketTier::Small);
  assert_eq!(b.len(), 3);
  assert_eq!(b.first(), Some(&10));
  assert_eq!(b.last(), Some(&30));
  assert_eq!(b.get::<SelfId, _>(&10u64), Some(&10));
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), std::vec![10, 20, 30]);
  b.assert_invariants::<SelfId>();

  // Snapshot isolation on COW insert.
  let snap = b.cheap_clone();
  let b = b
    .insert::<SelfId, _>(&20u64, 20)
    .insert::<SelfId, _>(&15u64, 15);
  assert_eq!(
    snap.iter().copied().collect::<Vec<_>>(),
    std::vec![10, 20, 30]
  );
  assert_eq!(
    b.iter().copied().collect::<Vec<_>>(),
    std::vec![10, 15, 20, 30]
  );

  // Remove absent key is a no-op and preserves root pointer.
  let snap_b = b.cheap_clone();
  let b = b.remove::<SelfId, _>(&999u64).unwrap();
  assert!(b.shares_root_with(&snap_b));
  assert_eq!(b.len(), 4);

  // Removing down to 1 under a shared snapshot demotes to Single without corrupting snapshot.
  let b = b
    .remove::<SelfId, _>(&15u64)
    .unwrap()
    .remove::<SelfId, _>(&30u64)
    .unwrap();
  assert_eq!(b.len(), 2);
  let snap_two = b.cheap_clone();
  let b = b.remove::<SelfId, _>(&10u64).unwrap();
  assert_eq!(b.tier(), BucketTier::Single);
  assert_eq!(b.len(), 1);
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), std::vec![20]);
  assert_eq!(
    snap_two.iter().copied().collect::<Vec<_>>(),
    std::vec![10, 20]
  );
  let b = b.remove::<SelfId, _>(&999u64).unwrap();
  assert!(b.remove::<SelfId, _>(&20u64).is_none());
}

#[test]
fn bucket_three_tier_promotion_and_hysteresis_demotion() {
  let mut b = Bucket::single(KeyedRow { id: 0, ver: 1 });
  assert_eq!(b.tier(), BucketTier::Single);

  // Grow through Small up to exact promotion boundary (64 rows).
  for i in 1..SMALL_PROMOTE_THRESHOLD as u64 {
    b = b.insert::<KeyedRowId, _>(&i, KeyedRow { id: i, ver: 1 });
    assert_eq!(b.tier(), BucketTier::Small);
    assert_eq!(b.len(), (i + 1) as usize);
  }
  b.assert_invariants::<KeyedRowId>();

  // Replacing an existing key at capacity 64 must NOT promote to Tree.
  b = b.insert::<KeyedRowId, _>(&32u64, KeyedRow { id: 32, ver: 2 });
  assert_eq!(b.tier(), BucketTier::Small);
  assert_eq!(b.len(), SMALL_PROMOTE_THRESHOLD);
  assert_eq!(b.get::<KeyedRowId, _>(&32u64).unwrap().ver, 2);

  // Inserting the 65th distinct row promotes Small -> Tree while isolating a snapshot.
  let snap_small = b.cheap_clone();
  let promote_id = SMALL_PROMOTE_THRESHOLD as u64;
  b = b.insert::<KeyedRowId, _>(
    &promote_id,
    KeyedRow {
      id: promote_id,
      ver: 1,
    },
  );
  assert_eq!(b.tier(), BucketTier::Tree);
  assert_eq!(b.len(), SMALL_PROMOTE_THRESHOLD + 1);
  assert_eq!(snap_small.tier(), BucketTier::Small);
  assert_eq!(snap_small.len(), SMALL_PROMOTE_THRESHOLD);
  b.assert_invariants::<KeyedRowId>();

  // Replacing inside Tree keeps length unchanged and updates the value.
  b = b.insert::<KeyedRowId, _>(&10u64, KeyedRow { id: 10, ver: 9 });
  assert_eq!(b.tier(), BucketTier::Tree);
  assert_eq!(b.len(), SMALL_PROMOTE_THRESHOLD + 1);
  assert_eq!(b.get::<KeyedRowId, _>(&10u64).unwrap().ver, 9);
  b.assert_invariants::<KeyedRowId>();

  // Hysteresis: removing down to TREE_DEMOTE_THRESHOLD + 1 (17) stays in Tree.
  for i in (TREE_DEMOTE_THRESHOLD as u64 + 1)..=(SMALL_PROMOTE_THRESHOLD as u64) {
    b = b.remove::<KeyedRowId, _>(&i).unwrap();
    assert_eq!(b.tier(), BucketTier::Tree);
    b.assert_invariants::<KeyedRowId>();
  }
  assert_eq!(b.len(), TREE_DEMOTE_THRESHOLD + 1);

  // One more removal hits TREE_DEMOTE_THRESHOLD (16) and demotes Tree -> Small.
  let snap_tree = b.cheap_clone();
  b = b
    .remove::<KeyedRowId, _>(&(TREE_DEMOTE_THRESHOLD as u64))
    .unwrap();
  assert_eq!(b.tier(), BucketTier::Small);
  assert_eq!(b.len(), TREE_DEMOTE_THRESHOLD);
  assert_eq!(snap_tree.tier(), BucketTier::Tree);
  assert_eq!(snap_tree.len(), TREE_DEMOTE_THRESHOLD + 1);
  b.assert_invariants::<KeyedRowId>();

  // Re-growing from 16 -> 64 stays Small (no thrashing), and 65 promotes again.
  for i in (TREE_DEMOTE_THRESHOLD as u64)..(SMALL_PROMOTE_THRESHOLD as u64) {
    b = b.insert::<KeyedRowId, _>(&i, KeyedRow { id: i, ver: 3 });
    assert_eq!(b.tier(), BucketTier::Small);
  }
  b = b.insert::<KeyedRowId, _>(
    &promote_id,
    KeyedRow {
      id: promote_id,
      ver: 3,
    },
  );
  assert_eq!(b.tier(), BucketTier::Tree);
  b.assert_invariants::<KeyedRowId>();
}

#[test]
fn bucket_tree_structural_sharing_and_absent_remove_no_cow() {
  // Build a multi-level Tree bucket (260 rows -> height >= 3).
  let mut b = Bucket::single(0u64);
  for i in 1..260u64 {
    b = b.insert::<SelfId, _>(&i, i);
  }
  assert_eq!(b.tier(), BucketTier::Tree);
  assert!(
    b.tree_height().unwrap() >= 2,
    "expected multi-level B-tree, got height {:?}",
    b.tree_height()
  );
  b.assert_invariants::<SelfId>();

  // Absent key removal must perform zero COW copies (exact same root pointer).
  let snap = b.cheap_clone();
  let b_after_absent = b.remove::<SelfId, _>(&999_999u64).unwrap();
  assert!(b_after_absent.shares_root_with(&snap));

  // Mutating one key must share untouched root subtrees with the prior snapshot.
  let b_mutated = b_after_absent.insert::<SelfId, _>(&1_000u64, 1_000);
  assert!(!b_mutated.shares_root_with(&snap));
  assert!(
    b_mutated.shared_root_child_count(&snap) >= 1,
    "expected structural sharing of untouched B-tree subtrees across COW snapshots"
  );
  assert_eq!(snap.len(), 260);
  assert_eq!(snap.get::<SelfId, _>(&1_000u64), None);
  assert_eq!(b_mutated.len(), 261);
  assert_eq!(b_mutated.get::<SelfId, _>(&1_000u64), Some(&1_000));
  snap.assert_invariants::<SelfId>();
  b_mutated.assert_invariants::<SelfId>();
}

#[test]
fn bucket_tree_oracle_stress_splits_borrows_merges_and_iterators() {
  // Deterministic xorshift64 sequence to stress arbitrary insert/replace/delete paths
  // (leaf splits, internal splits, predecessor swaps, left/right borrows, merges, root collapse).
  let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
  let mut next_rand = || {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    seed
  };

  let mut oracle: BTreeMap<u64, u32> = BTreeMap::new();
  let mut bucket: Option<Bucket<KeyedRow>> = None;

  // Phase 1: insert 280 pseudo-random keys (pushes into height-3 B-tree).
  for step in 0..280u32 {
    let id = (next_rand() % 10_000) + 1;
    let row = KeyedRow { id, ver: step };
    oracle.insert(id, step);
    bucket = Some(match bucket {
      None => Bucket::single(row),
      Some(b) => b.insert::<KeyedRowId, _>(&id, row),
    });
    bucket.as_ref().unwrap().assert_invariants::<KeyedRowId>();
  }

  let b = bucket.as_ref().unwrap();
  assert_eq!(b.tier(), BucketTier::Tree);
  assert!(b.tree_height().unwrap() >= 3);
  assert_eq!(b.len(), oracle.len());

  // Verify forward, reverse, interleaved double-ended iteration, ExactSizeIterator, and Fused.
  let expected: Vec<KeyedRow> = oracle
    .iter()
    .map(|(&id, &ver)| KeyedRow { id, ver })
    .collect();
  assert_eq!(b.first(), expected.first());
  assert_eq!(b.last(), expected.last());
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), expected);

  let mut rev_expected = expected.clone();
  rev_expected.reverse();
  assert_eq!(b.iter().rev().copied().collect::<Vec<_>>(), rev_expected);

  // Interleaved next() and next_back().
  let mut it = b.iter();
  let mut front_collected = Vec::new();
  let mut back_collected = Vec::new();
  let mut take_front = true;
  let mut expected_rem = expected.len();
  while expected_rem > 0 {
    assert_eq!(it.len(), expected_rem);
    assert_eq!(it.size_hint(), (expected_rem, Some(expected_rem)));
    if take_front {
      front_collected.push(*it.next().unwrap());
    } else {
      back_collected.push(*it.next_back().unwrap());
    }
    take_front = !take_front;
    expected_rem -= 1;
  }
  assert_eq!(it.len(), 0);
  assert!(it.next().is_none());
  assert!(it.next_back().is_none());
  assert!(it.next().is_none());
  back_collected.reverse();
  front_collected.extend(back_collected);
  assert_eq!(front_collected, expected);

  // Phase 2: delete every key in pseudo-random order while holding periodic snapshots.
  let mut keys_to_delete: Vec<u64> = oracle.keys().copied().collect();
  for i in (1..keys_to_delete.len()).rev() {
    let j = (next_rand() as usize) % (i + 1);
    keys_to_delete.swap(i, j);
  }

  let mut snapshots: Vec<(Bucket<KeyedRow>, Vec<KeyedRow>)> = Vec::new();
  for (idx, id) in keys_to_delete.into_iter().enumerate() {
    if idx % 40 == 0
      && let Some(ref b) = bucket
    {
      let snap_expected: Vec<KeyedRow> = oracle
        .iter()
        .map(|(&k, &v)| KeyedRow { id: k, ver: v })
        .collect();
      snapshots.push((b.cheap_clone(), snap_expected));
    }

    oracle.remove(&id);
    bucket = bucket.unwrap().remove::<KeyedRowId, _>(&id);
    match &bucket {
      Some(b) => {
        b.assert_invariants::<KeyedRowId>();
        assert_eq!(b.len(), oracle.len());
        assert_eq!(b.get::<KeyedRowId, _>(&id), None);
        if let Some((&min_k, &min_v)) = oracle.first_key_value() {
          assert_eq!(
            b.first(),
            Some(&KeyedRow {
              id: min_k,
              ver: min_v
            })
          );
        }
        if let Some((&max_k, &max_v)) = oracle.last_key_value() {
          assert_eq!(
            b.last(),
            Some(&KeyedRow {
              id: max_k,
              ver: max_v
            })
          );
        }
      }
      None => assert!(oracle.is_empty()),
    }
  }
  assert!(bucket.is_none());

  // Every historical snapshot must remain completely intact.
  for (snap, snap_expected) in snapshots {
    snap.assert_invariants::<KeyedRowId>();
    assert_eq!(snap.iter().copied().collect::<Vec<_>>(), snap_expected);
  }
}

#[test]
fn bucket_query_key_flexibility_across_all_tiers() {
  use std::{borrow::Cow, sync::Arc};

  struct StrId;

  impl PrimaryKey<Arc<str>> for StrId {
    type Key = str;
    type Ref<'a> = &'a str;

    fn extract(row: &Arc<str>) -> Self::Ref<'_> {
      row.as_ref()
    }
  }

  // Test across Single, Small, and Tree (> 64 rows).
  let mut b = Bucket::single(Arc::<str>::from("k-000"));
  assert_eq!(b.get::<StrId, _>("k-000").map(Arc::as_ref), Some("k-000"));
  assert_eq!(
    b.get::<StrId, _>(&Cow::Borrowed("k-000")).map(Arc::as_ref),
    Some("k-000")
  );

  for i in 1..80u32 {
    let key = format!("k-{i:03}");
    b = b.insert::<StrId, _>(key.as_str(), Arc::<str>::from(key.as_str()));
  }
  assert_eq!(b.tier(), BucketTier::Tree);
  b.assert_invariants::<StrId>();

  assert_eq!(b.get::<StrId, _>("k-042").map(Arc::as_ref), Some("k-042"));
  assert_eq!(
    b.get::<StrId, _>(&String::from("k-079")).map(Arc::as_ref),
    Some("k-079")
  );
  assert_eq!(
    b.get::<StrId, _>(&Cow::Borrowed("k-001")).map(Arc::as_ref),
    Some("k-001")
  );
  assert_eq!(b.get::<StrId, _>("k-999"), None);

  // Remove using borrowed &str, String, and Cow across Tree -> Small -> Single -> None.
  for i in 0..80u32 {
    let key = format!("k-{i:03}");
    let next = match i % 3 {
      0 => b.remove::<StrId, _>(key.as_str()),
      1 => b.remove::<StrId, _>(&key),
      _ => b.remove::<StrId, _>(&Cow::Borrowed(key.as_str())),
    };
    if i == 79 {
      assert!(next.is_none());
      return;
    }
    b = next.unwrap();
    b.assert_invariants::<StrId>();
  }
}

#[test]
fn unsync_bucket_three_tier_lifecycle_and_structural_sharing() {
  use crate::unsync::Bucket as UnsyncBucket;

  let mut b = UnsyncBucket::single(0u64);
  assert_eq!(b.tier(), BucketTier::Single);
  assert_eq!(b.first(), Some(&0));
  assert_eq!(b.last(), Some(&0));

  for i in 1..260u64 {
    b = b.insert::<SelfId, _>(&i, i);
  }
  assert_eq!(b.tier(), BucketTier::Tree);
  assert!(b.tree_height().unwrap() >= 2);
  assert_eq!(b.len(), 260);
  b.assert_invariants::<SelfId>();

  // Absent remove does not copy root.
  let snap = b.cheap_clone();
  let b = b.remove::<SelfId, _>(&999u64).unwrap();
  assert!(b.shares_root_with(&snap));

  // Mutating shares untouched subtrees via Rc::ptr_eq.
  let b = b.insert::<SelfId, _>(&500u64, 500);
  assert!(!b.shares_root_with(&snap));
  assert!(b.shared_root_child_count(&snap) >= 1);
  assert_eq!(snap.len(), 260);
  assert_eq!(b.len(), 261);

  // Reverse iteration and demotion back to Small -> Single -> None.
  assert_eq!(b.iter().next_back(), Some(&500));
  let mut b = b.remove::<SelfId, _>(&500u64).unwrap();
  for i in (TREE_DEMOTE_THRESHOLD as u64)..260u64 {
    b = b.remove::<SelfId, _>(&i).unwrap();
  }
  assert_eq!(b.tier(), BucketTier::Small);
  assert_eq!(b.len(), TREE_DEMOTE_THRESHOLD);
  b.assert_invariants::<SelfId>();

  for i in 1..(TREE_DEMOTE_THRESHOLD as u64) {
    b = b.remove::<SelfId, _>(&i).unwrap();
  }
  assert_eq!(b.tier(), BucketTier::Single);
  assert!(b.remove::<SelfId, _>(&0u64).is_none());
}

#[test]
fn bucket_and_iter_are_covariant_in_row() {
  fn shorten_sync<'a>(b: Bucket<&'static str>) -> Bucket<&'a str> {
    b
  }
  fn shorten_unsync<'a>(b: crate::unsync::Bucket<&'static str>) -> crate::unsync::Bucket<&'a str> {
    b
  }
  fn shorten_sync_iter<'i, 'a>(it: BucketIter<'i, &'static str>) -> BucketIter<'i, &'a str> {
    it
  }
  fn shorten_unsync_iter<'i, 'a>(
    it: crate::unsync::BucketIter<'i, &'static str>,
  ) -> crate::unsync::BucketIter<'i, &'a str> {
    it
  }

  let sb = shorten_sync(Bucket::single("ok"));
  assert_eq!(shorten_sync_iter(sb.iter()).next(), Some(&"ok"));
  let ub = shorten_unsync(crate::unsync::Bucket::single("ok"));
  assert_eq!(shorten_unsync_iter(ub.iter()).next(), Some(&"ok"));
}

#[test]
fn public_bucket_insert_moves_owned_row_without_cloning() {
  use core::cell::Cell;
  use std::rc::Rc;

  struct CountedRow {
    id: u64,
    clones: Rc<Cell<usize>>,
  }

  impl Clone for CountedRow {
    fn clone(&self) -> Self {
      self.clones.set(self.clones.get() + 1);
      Self {
        id: self.id,
        clones: Rc::clone(&self.clones),
      }
    }
  }

  impl CheapClone for CountedRow {}

  struct CountedPk;
  impl PrimaryKey<CountedRow> for CountedPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &CountedRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  // Sync Bucket: Single -> replace -> Small -> Tree -> replace, all unique -> 0 clones.
  let sync_clones = Rc::new(Cell::new(0usize));
  let mk_sync = |id: u64, counter: &Rc<Cell<usize>>| CountedRow {
    id,
    clones: Rc::clone(counter),
  };
  let mut sb = Bucket::single(mk_sync(1, &sync_clones));
  sb = sb.insert::<CountedPk, _>(&1u64, mk_sync(1, &sync_clones));
  assert_eq!(sync_clones.get(), 0);
  for id in 2..=64u64 {
    sb = sb.insert::<CountedPk, _>(&id, mk_sync(id, &sync_clones));
  }
  assert_eq!(sb.tier(), BucketTier::Small);
  assert_eq!(sync_clones.get(), 0);
  // Shared Small: existing rows clone for COW, incoming owned row does not clone.
  let sb_shared_small = sb.clone();
  let incoming_small_clones = Rc::new(Cell::new(0usize));
  let _ = sb_shared_small.insert::<CountedPk, _>(&1000u64, mk_sync(1000, &incoming_small_clones));
  assert_eq!(incoming_small_clones.get(), 0);
  // Reset counter and promote unique Small -> Tree and insert/replace in unique Tree.
  sync_clones.set(0);
  for id in 65..=96u64 {
    sb = sb.insert::<CountedPk, _>(&id, mk_sync(id, &sync_clones));
  }
  assert_eq!(sb.tier(), BucketTier::Tree);
  sb = sb.insert::<CountedPk, _>(&50u64, mk_sync(50, &sync_clones));
  assert_eq!(sync_clones.get(), 0);
  // Shared Tree: existing path nodes clone for COW, incoming owned row does not clone.
  let sb_shared_tree = sb.clone();
  let incoming_tree_clones = Rc::new(Cell::new(0usize));
  let _ = sb_shared_tree.insert::<CountedPk, _>(&2000u64, mk_sync(2000, &incoming_tree_clones));
  assert_eq!(incoming_tree_clones.get(), 0);

  // Unsync Bucket: same zero-clone invariant for owned inputs across all tiers.
  let unsync_clones = Rc::new(Cell::new(0usize));
  let mut ub = crate::unsync::Bucket::single(mk_sync(1, &unsync_clones));
  ub = ub.insert::<CountedPk, _>(&1u64, mk_sync(1, &unsync_clones));
  for id in 2..=96u64 {
    ub = ub.insert::<CountedPk, _>(&id, mk_sync(id, &unsync_clones));
  }
  ub = ub.insert::<CountedPk, _>(&50u64, mk_sync(50, &unsync_clones));
  assert_eq!(unsync_clones.get(), 0);
  let ub_shared = ub.clone();
  let incoming_unsync_clones = Rc::new(Cell::new(0usize));
  let _ = ub_shared.insert::<CountedPk, _>(&2000u64, mk_sync(2000, &incoming_unsync_clones));
  assert_eq!(incoming_unsync_clones.get(), 0);
}

#[test]
fn unsync_bucket_tree_oracle_stress_splits_borrows_merges_and_iterators() {
  use crate::unsync::Bucket as UnsyncBucket;

  let mut seed: u64 = 0xd1b5_4a32_d192_ed03;
  let mut next_rand = || {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    seed
  };

  let mut oracle: BTreeMap<u64, u32> = BTreeMap::new();
  let mut bucket: Option<UnsyncBucket<KeyedRow>> = None;

  let insert_steps: u32 = if cfg!(miri) { 140 } else { 280 };
  for step in 0..insert_steps {
    let id = (next_rand() % 10_000) + 1;
    let row = KeyedRow { id, ver: step };
    oracle.insert(id, step);
    bucket = Some(match bucket {
      None => UnsyncBucket::single(row),
      Some(b) => b.insert::<KeyedRowId, _>(&id, row),
    });
    bucket.as_ref().unwrap().assert_invariants::<KeyedRowId>();
  }

  let b = bucket.as_ref().unwrap();
  assert_eq!(b.tier(), BucketTier::Tree);
  if !cfg!(miri) {
    assert!(b.tree_height().unwrap() >= 3);
  }
  assert_eq!(b.len(), oracle.len());

  let expected: Vec<KeyedRow> = oracle
    .iter()
    .map(|(&id, &ver)| KeyedRow { id, ver })
    .collect();
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), expected);

  // Interleaved next() and next_back() on unsync TreeIter.
  let mut it = b.iter();
  let mut front = Vec::new();
  let mut back = Vec::new();
  let mut take_front = true;
  let mut rem = expected.len();
  while rem > 0 {
    assert_eq!(it.len(), rem);
    assert_eq!(it.size_hint(), (rem, Some(rem)));
    if take_front {
      front.push(*it.next().unwrap());
    } else {
      back.push(*it.next_back().unwrap());
    }
    take_front = !take_front;
    rem -= 1;
  }
  assert_eq!(it.len(), 0);
  assert!(it.next().is_none());
  assert!(it.next_back().is_none());
  back.reverse();
  front.extend(back);
  assert_eq!(front, expected);

  let mut keys_to_delete: Vec<u64> = oracle.keys().copied().collect();
  for i in (1..keys_to_delete.len()).rev() {
    let j = (next_rand() as usize) % (i + 1);
    keys_to_delete.swap(i, j);
  }

  let mut snapshots: Vec<(UnsyncBucket<KeyedRow>, Vec<KeyedRow>)> = Vec::new();
  for (idx, id) in keys_to_delete.into_iter().enumerate() {
    if idx % 32 == 0
      && let Some(ref b) = bucket
    {
      let snap_expected: Vec<KeyedRow> = oracle
        .iter()
        .map(|(&k, &v)| KeyedRow { id: k, ver: v })
        .collect();
      snapshots.push((b.cheap_clone(), snap_expected));
    }
    oracle.remove(&id);
    bucket = bucket.unwrap().remove::<KeyedRowId, _>(&id);
    match &bucket {
      Some(b) => {
        b.assert_invariants::<KeyedRowId>();
        assert_eq!(b.len(), oracle.len());
      }
      None => assert!(oracle.is_empty()),
    }
  }
  assert!(bucket.is_none());

  for (snap, snap_expected) in snapshots {
    snap.assert_invariants::<KeyedRowId>();
    assert_eq!(snap.iter().copied().collect::<Vec<_>>(), snap_expected);
  }
}

#[test]
fn bucket_tree_shared_rebalance_demotion_and_zero_clone_unique_drain() {
  use core::cell::Cell;
  use std::rc::Rc;

  #[derive(Debug)]
  struct CloneTracked {
    id: u64,
    clones: Rc<Cell<usize>>,
  }

  impl Clone for CloneTracked {
    fn clone(&self) -> Self {
      self.clones.set(self.clones.get() + 1);
      Self {
        id: self.id,
        clones: Rc::clone(&self.clones),
      }
    }
  }
  impl CheapClone for CloneTracked {}

  struct TrackedPk;
  impl PrimaryKey<CloneTracked> for TrackedPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &CloneTracked) -> Self::Ref<'_> {
      &row.id
    }
  }

  macro_rules! check_rebalance_and_demotion {
    ($bucket_ty:ty) => {{
      let clones = Rc::new(Cell::new(0usize));
      let mk = |id: u64| CloneTracked {
        id,
        clones: Rc::clone(&clones),
      };

      // 1. Unique Tree -> Small demotion (`drain_node`) and unique Small(2) -> Single demotion
      //    must move rows without cloning.
      let mut b = <$bucket_ty>::single(mk(1));
      for id in 2..=72u64 {
        b = b.insert::<TrackedPk, _>(&id, mk(id));
      }
      assert_eq!(b.tier(), BucketTier::Tree);
      clones.set(0);
      for id in 17..=72u64 {
        b = b.remove::<TrackedPk, _>(&id).unwrap();
      }
      assert_eq!(b.tier(), BucketTier::Small);
      assert_eq!(b.len(), TREE_DEMOTE_THRESHOLD);
      assert_eq!(
        clones.get(),
        0,
        "unique Tree -> Small demotion must not clone"
      );
      b.assert_invariants::<TrackedPk>();

      for id in 2..=16u64 {
        b = b.remove::<TrackedPk, _>(&id).unwrap();
      }
      assert_eq!(b.tier(), BucketTier::Single);
      assert_eq!(b.len(), 1);
      assert_eq!(
        clones.get(),
        0,
        "unique Small(2) -> Single demotion must not clone"
      );
      assert!(b.remove::<TrackedPk, _>(&1u64).is_none());

      // 2. Partially-shared Tree -> Small demotion: hold snapshot at 80 rows, edit one leaf so
      //    root becomes unique while untouched siblings stay shared, then demote to 16 rows.
      let mut p = <$bucket_ty>::single(mk(1));
      for id in 2..=80u64 {
        p = p.insert::<TrackedPk, _>(&id, mk(id));
      }
      let snap80 = p.clone();
      p = p.insert::<TrackedPk, _>(&81u64, mk(81));
      for id in 17..=81u64 {
        p = p.remove::<TrackedPk, _>(&id).unwrap();
      }
      assert_eq!(p.tier(), BucketTier::Small);
      assert_eq!(
        p.iter().map(|r| r.id).collect::<Vec<_>>(),
        (1..=16u64).collect::<Vec<_>>()
      );
      assert_eq!(snap80.tier(), BucketTier::Tree);
      assert_eq!(
        snap80.iter().map(|r| r.id).collect::<Vec<_>>(),
        (1..=80u64).collect::<Vec<_>>()
      );
      snap80.assert_invariants::<TrackedPk>();
      p.assert_invariants::<TrackedPk>();

      // 3. Shared-sibling rebalance sweep (front deletes -> right borrow/merge; back deletes ->
      //    left borrow/merge; middle deletes -> predecessor swap + root collapse), holding live
      //    snapshots at every step so every COW sibling path runs under shared refcounts.
      let total: u64 = if cfg!(miri) { 120 } else { 240 };
      let mut cur = <$bucket_ty>::single(mk(1));
      for id in 2..=total {
        cur = cur.insert::<TrackedPk, _>(&id, mk(id));
      }
      let mut expected: Vec<u64> = (1..=total).collect();
      let mut snaps: Vec<($bucket_ty, Vec<u64>)> = Vec::new();

      // Phase A: delete from front (exercises right-sibling borrow and right-sibling merge).
      for step in 0..(total / 3) {
        let id = expected.remove(0);
        if step % 8 == 0 {
          snaps.push((
            cur.clone(),
            core::iter::once(id)
              .chain(expected.iter().copied())
              .collect(),
          ));
        }
        cur = cur.remove::<TrackedPk, _>(&id).unwrap();
        cur.assert_invariants::<TrackedPk>();
      }

      // Phase B: delete from back (exercises left-sibling borrow and left-sibling merge).
      for step in 0..(total / 3) {
        let id = expected.pop().unwrap();
        if step % 8 == 0 {
          let mut snap_exp = expected.clone();
          snap_exp.push(id);
          snaps.push((cur.clone(), snap_exp));
        }
        cur = cur.remove::<TrackedPk, _>(&id).unwrap();
        cur.assert_invariants::<TrackedPk>();
      }

      // Phase C: delete from middle down to Single (predecessor swaps, root collapse, demotion).
      while expected.len() > 1 {
        let mid = expected.len() / 2;
        snaps.push((cur.clone(), expected.clone()));
        let id = expected.remove(mid);
        cur = cur.remove::<TrackedPk, _>(&id).unwrap();
        cur.assert_invariants::<TrackedPk>();
      }
      assert_eq!(cur.tier(), BucketTier::Single);
      assert_eq!(cur.iter().map(|r| r.id).collect::<Vec<_>>(), expected);

      for (snap, exp) in snaps {
        snap.assert_invariants::<TrackedPk>();
        assert_eq!(snap.iter().map(|r| r.id).collect::<Vec<_>>(), exp);
      }
    }};
  }

  check_rebalance_and_demotion!(Bucket<CloneTracked>);
  check_rebalance_and_demotion!(crate::unsync::Bucket<CloneTracked>);
}
