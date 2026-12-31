extern crate alloc;

use alloc::{collections::BTreeMap, format, rc::Rc, string::String, sync::Arc, vec::Vec};
use core::{
  cell::{Cell, RefCell},
  hash::{Hash, Hasher},
};

use radex::{
  Bucket, CheapClone, Error, KeyExtractor, MultiIndex, MultiKeyExtractor, OwnedKey, PrimaryKey,
  Schema, SecondaryIndex, Table, TableIndex, UniqueIndex, unsync,
};

macro_rules! assert_not_impl {
  ($ty:ty: $trait:path) => {{
    trait AmbiguousIfImpl<A> {
      fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
    impl<T: ?Sized + $trait> AmbiguousIfImpl<u8> for T {}
    <$ty as AmbiguousIfImpl<_>>::check();
  }};
}

#[derive(Debug, PartialEq, Eq)]
struct GapRow {
  id: String,
  code: Option<String>,
  group: String,
  tags: Vec<String>,
  rev: u32,
}

type GapRowArc = Arc<GapRow>;

struct GapPk;
impl PrimaryKey<GapRowArc> for GapPk {
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &GapRowArc) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct GapCode;
impl KeyExtractor<GapRowArc> for GapCode {
  const NAME: &'static str = "gap.code";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &GapRowArc) -> Option<Self::Ref<'_>> {
    row.code.as_deref()
  }
}

struct GapGroup;
impl KeyExtractor<GapRowArc> for GapGroup {
  const NAME: &'static str = "gap.group";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &GapRowArc) -> Option<Self::Ref<'_>> {
    (!row.group.is_empty()).then_some(row.group.as_str())
  }
}

struct GapTags;
impl MultiKeyExtractor<GapRowArc> for GapTags {
  const NAME: &'static str = "gap.tags";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
  fn extract(row: &GapRowArc) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type SyncGapIndexes = (
  UniqueIndex<GapRowArc, GapCode>,
  SecondaryIndex<GapRowArc, GapGroup>,
  MultiIndex<GapRowArc, GapTags>,
);

type UnsyncGapIndexes = (
  unsync::UniqueIndex<GapRowArc, GapCode>,
  unsync::SecondaryIndex<GapRowArc, GapGroup>,
  unsync::MultiIndex<GapRowArc, GapTags>,
);

fn mk_row(id: &str, code: Option<&str>, group: &str, tags: &[&str], rev: u32) -> GapRowArc {
  Arc::new(GapRow {
    id: String::from(id),
    code: code.map(String::from),
    group: String::from(group),
    tags: tags.iter().map(|t| String::from(*t)).collect(),
    rev,
  })
}

struct SnapshotViews<'a> {
  primary_len: usize,
  primary_asc: Vec<(&'a str, u32)>,
  primary_desc: Vec<(&'a str, u32)>,
  uniq_asc: Vec<(&'a str, u32)>,
  sec_asc: Vec<(&'a str, u32)>,
  sec_desc: Vec<(&'a str, u32)>,
  multi_asc: Vec<(&'a str, u32)>,
  multi_desc: Vec<(&'a str, u32)>,
}

fn oracle_verify_snapshot(oracle: &BTreeMap<String, GapRowArc>, views: SnapshotViews<'_>) {
  assert_eq!(views.primary_len, oracle.len());

  let exp_primary: Vec<(&str, u32)> = oracle.values().map(|r| (r.id.as_str(), r.rev)).collect();
  assert_eq!(views.primary_asc, exp_primary);
  let mut exp_primary_rev = exp_primary;
  exp_primary_rev.reverse();
  assert_eq!(views.primary_desc, exp_primary_rev);

  let mut uniq_map: BTreeMap<&str, (&str, u32)> = BTreeMap::new();
  for r in oracle.values() {
    if let Some(c) = r.code.as_deref() {
      uniq_map.insert(c, (r.id.as_str(), r.rev));
    }
  }
  let exp_uniq: Vec<(&str, u32)> = uniq_map.into_values().collect();
  assert_eq!(views.uniq_asc, exp_uniq);

  let mut sec_map: BTreeMap<(&str, &str), u32> = BTreeMap::new();
  for r in oracle.values() {
    sec_map.insert((r.group.as_str(), r.id.as_str()), r.rev);
  }
  let exp_sec: Vec<(&str, u32)> = sec_map
    .into_iter()
    .map(|((_, id), rev)| (id, rev))
    .collect();
  assert_eq!(views.sec_asc, exp_sec);
  let mut exp_sec_rev = exp_sec;
  exp_sec_rev.reverse();
  assert_eq!(views.sec_desc, exp_sec_rev);

  let mut multi_map: BTreeMap<(&str, &str), u32> = BTreeMap::new();
  for r in oracle.values() {
    for tag in &r.tags {
      multi_map.insert((tag.as_str(), r.id.as_str()), r.rev);
    }
  }
  let exp_multi: Vec<(&str, u32)> = multi_map
    .into_iter()
    .map(|((_, id), rev)| (id, rev))
    .collect();
  assert_eq!(views.multi_asc, exp_multi);
  let mut exp_multi_rev = exp_multi;
  exp_multi_rev.reverse();
  assert_eq!(views.multi_desc, exp_multi_rev);
}

#[test]
fn sync_and_unsync_table_all_indexes_snapshot_isolation_across_tiers_and_mutators() {
  macro_rules! check_isolation {
    ($table_ty:ty) => {{
      let mut oracle: BTreeMap<String, GapRowArc> = BTreeMap::new();
      let mut snapshots: Vec<($table_ty, BTreeMap<String, GapRowArc>)> = Vec::new();

      let snap_empty = <$table_ty>::new();
      snapshots.push((snap_empty.clone(), oracle.clone()));

      // 1. Single-row bucket (`Single` tier).
      let mut tx = snap_empty.txn();
      let r0 = mk_row("hot-000", Some("c-000"), "hot", &["t-a", "t-hot"], 1);
      tx.insert(Arc::clone(&r0)).unwrap();
      oracle.insert(r0.id.clone(), r0);
      let snap_single = tx.commit();
      snapshots.push((snap_single.clone(), oracle.clone()));

      // 2. Grow into `Small` tier (16 rows sharing `group == "hot"`).
      let mut tx = snap_single.txn();
      for i in 1..16u32 {
        let id = format!("hot-{i:03}");
        let code = format!("c-{i:03}");
        let row = mk_row(&id, Some(&code), "hot", &["t-a", "t-small"], 1);
        tx.insert(Arc::clone(&row)).unwrap();
        oracle.insert(row.id.clone(), row);
      }
      let snap_small = tx.commit();
      snapshots.push((snap_small.clone(), oracle.clone()));

      // 3. Promote secondary & multi buckets into `Tree` tier (> 64 rows sharing `"hot"` & `"t-a"`).
      let mut tx = snap_small.txn();
      for i in 16..72u32 {
        let id = format!("hot-{i:03}");
        let code = (i % 5 != 0).then(|| format!("c-{i:03}"));
        let row = mk_row(&id, code.as_deref(), "hot", &["t-a", "t-tree"], 1);
        tx.insert(Arc::clone(&row)).unwrap();
        oracle.insert(row.id.clone(), row);
      }
      for i in 0..8u32 {
        let id = format!("pfx-{i:02}");
        let code = format!("p-{i:02}");
        let row = mk_row(&id, Some(&code), "cold", &["t-cold"], 1);
        tx.insert(Arc::clone(&row)).unwrap();
        oracle.insert(row.id.clone(), row);
      }
      let snap_tree = tx.commit();
      snapshots.push((snap_tree.clone(), oracle.clone()));

      // 4. Aborted transaction mutating across all indexes must not affect `snap_tree`.
      {
        let mut aborted = snap_tree.txn();
        aborted.insert(mk_row("hot-000", Some("c-000"), "other", &["t-z"], 99)).unwrap();
        assert_eq!(aborted.remove_prefix("pfx-"), 8);
        assert_eq!(aborted.clear(), 72);
        drop(aborted);
      }

      // 5. Update rows: transition unique keys (Some->Some, Some->None, None->Some), move 60 rows
      //    out of `"hot"` (demoting `"hot"` from Tree -> Small at <= 16), and diff >16 tags.
      let mut tx = snap_tree.txn();
      let many_tags: Vec<String> = (0..20).map(|k| format!("bulk-{k:02}")).collect();
      let many_refs: Vec<&str> = many_tags.iter().map(String::as_str).collect();
      let updated_0 = mk_row("hot-000", None, "warm", &many_refs, 2);
      tx.insert(Arc::clone(&updated_0)).unwrap();
      oracle.insert(updated_0.id.clone(), updated_0);

      for i in 12..72u32 {
        let id = format!("hot-{i:03}");
        let code = format!("u-{i:03}");
        let row = mk_row(&id, Some(&code), "moved", &["t-moved"], 2);
        tx.insert(Arc::clone(&row)).unwrap();
        oracle.insert(row.id.clone(), row);
      }
      let snap_updated = tx.commit();
      snapshots.push((snap_updated.clone(), oracle.clone()));

      // 6. `remove_prefix` on `"pfx-"` and single `remove` on `"hot-001"`.
      let mut tx = snap_updated.txn();
      assert_eq!(tx.remove_prefix("pfx-"), 8);
      oracle.retain(|k, _| !k.starts_with("pfx-"));
      assert!(tx.remove("hot-001").is_some());
      oracle.remove("hot-001");
      let snap_removed = tx.commit();
      snapshots.push((snap_removed.clone(), oracle.clone()));

      // 7. `remove_where` removing half of `"moved"` rows.
      let mut tx = snap_removed.txn();
      let removed = tx.remove_where(|r| r.group == "moved" && r.id.ends_with('0'));
      assert!(removed > 0);
      oracle.retain(|_, r| !(r.group == "moved" && r.id.ends_with('0')));
      let snap_where = tx.commit();
      snapshots.push((snap_where.clone(), oracle.clone()));

      // 8. `clear` to empty.
      let mut tx = snap_where.txn();
      assert_eq!(tx.clear(), oracle.len());
      oracle.clear();
      let snap_cleared = tx.commit();
      snapshots.push((snap_cleared, oracle));

      // Verify EVERY historical snapshot remained 100% intact across primary and all 3 indexes!
      for (snap, exp) in &snapshots {
        oracle_verify_snapshot(
          exp,
          SnapshotViews {
            primary_len: snap.len(),
            primary_asc: snap.iter().map(|r| (r.id.as_str(), r.rev)).collect(),
            primary_desc: snap.iter_rev().map(|r| (r.id.as_str(), r.rev)).collect(),
            uniq_asc: snap
              .indexes()
              .0
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            sec_asc: snap
              .indexes()
              .1
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            sec_desc: snap
              .indexes()
              .1
              .iter_rev()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            multi_asc: snap
              .indexes()
              .2
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            multi_desc: snap
              .indexes()
              .2
              .iter_rev()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
          },
        );
        // Also spot-check `count_exact` and `iter_exact` / `iter_exact_rev` on `"hot"`.
        let exp_hot: Vec<&str> = exp
          .values()
          .filter(|r| r.group == "hot")
          .map(|r| r.id.as_str())
          .collect();
        assert_eq!(snap.indexes().1.count_exact("hot"), exp_hot.len());
        assert_eq!(
          snap
            .indexes()
            .1
            .iter_exact("hot")
            .map(|r| r.id.as_str())
            .collect::<Vec<_>>(),
          exp_hot
        );
        let mut exp_hot_rev = exp_hot;
        exp_hot_rev.reverse();
        assert_eq!(
          snap
            .indexes()
            .1
            .iter_exact_rev("hot")
            .map(|r| r.id.as_str())
            .collect::<Vec<_>>(),
          exp_hot_rev
        );
      }
    }};
  }

  check_isolation!(Table<GapRowArc, GapPk, SyncGapIndexes>);
  check_isolation!(unsync::Table<GapRowArc, GapPk, UnsyncGapIndexes>);
}

#[test]
fn table_model_with_snapshots_matches_reference() {
  macro_rules! run_model {
    ($table_ty:ty, $seed:expr, $label:literal) => {{
      let mut state: u64 = $seed;
      let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
      };

      let keys = [
        "", "a", "a/1", "a/10", "a/2", "ab", "b", "b/1", "b/2", "c", "c/1", "c/2", "d", "d/1",
      ];
      let codes = [
        None,
        Some("u0"),
        Some("u1"),
        Some("u2"),
        Some("u3"),
        Some("u4"),
        Some("u5"),
      ];
      let groups = ["", "g0", "g1", "g2"];
      let tag_pool = ["t0", "t1", "t2", "t3", "t4"];

      let mut tbl = <$table_ty>::new();
      let mut oracle: BTreeMap<String, GapRowArc> = BTreeMap::new();
      let mut saved: Vec<($table_ty, BTreeMap<String, GapRowArc>)> = Vec::new();

      let steps: u32 = if cfg!(miri) { 45 } else { 180 };
      for step in 0..steps {
        if step % 15 == 0 {
          saved.push((tbl.clone(), oracle.clone()));
        }

        let mut tx = tbl.txn();
        let ops_in_txn = (next_u64() % 3) + 1;
        let mut staged_oracle = oracle.clone();
        let abort_this = next_u64() % 9 == 0;

        for sub in 0..ops_in_txn {
          match next_u64() % 6 {
            0..=2 => {
              let id = keys[(next_u64() as usize) % keys.len()];
              let code = codes[(next_u64() as usize) % codes.len()];
              let group = groups[(next_u64() as usize) % groups.len()];
              let tag_mask = (next_u64() as usize) % 32;
              let mut tags = Vec::new();
              for (bit, &t) in tag_pool.iter().enumerate() {
                if (tag_mask & (1 << bit)) != 0 {
                  tags.push(t);
                }
              }
              let rev = step * 10 + sub as u32 + 1;
              let row = mk_row(id, code, group, &tags, rev);

              // Predict Phase 1 validation against `staged_oracle`.
              let expected_err = if let Some(c) = code
                && staged_oracle
                  .values()
                  .any(|r| r.id != id && r.code.as_deref() == Some(c))
              {
                Some(Error::unique_violation("gap.code"))
              } else if group.is_empty() {
                Some(Error::missing_key("gap.group"))
              } else {
                None
              };

              match (tx.insert(Arc::clone(&row)), expected_err) {
                (Ok(prev), None) => {
                  let exp_prev = staged_oracle.insert(row.id.clone(), row);
                  assert_eq!(prev.map(|r| r.rev), exp_prev.map(|r| r.rev));
                }
                (Err(err), Some(exp)) => {
                  assert_eq!(err.kind(), exp);
                  assert_eq!(err.into_row().rev, rev);
                }
                (res, exp) => panic!("{} step {step}: got {res:?}, expected {exp:?}", $label),
              }
            }
            3 => {
              let id = keys[(next_u64() as usize) % keys.len()];
              let got = tx.remove(id).map(|r| r.rev);
              let exp = staged_oracle.remove(id).map(|r| r.rev);
              assert_eq!(got, exp);
            }
            4 => {
              let prefixes = ["a/", "b/", "c/", "z/"];
              let pfx = prefixes[(next_u64() as usize) % prefixes.len()];
              let got = tx.remove_prefix(pfx);
              let before = staged_oracle.len();
              staged_oracle.retain(|k, _| !k.starts_with(pfx));
              assert_eq!(got, before - staged_oracle.len());
            }
            _ => {
              if next_u64() % 4 == 0 {
                let got = tx.clear();
                assert_eq!(got, staged_oracle.len());
                staged_oracle.clear();
              } else {
                let target_group = groups[1 + ((next_u64() as usize) % 3)];
                let got = tx.remove_where(|r| r.group == target_group);
                let before = staged_oracle.len();
                staged_oracle.retain(|_, r| r.group != target_group);
                assert_eq!(got, before - staged_oracle.len());
              }
            }
          }
        }

        if abort_this {
          drop(tx);
        } else {
          tbl = tx.commit();
          oracle = staged_oracle;
        }
      }
      saved.push((tbl, oracle));

      for (snap, exp) in &saved {
        oracle_verify_snapshot(
          exp,
          SnapshotViews {
            primary_len: snap.len(),
            primary_asc: snap.iter().map(|r| (r.id.as_str(), r.rev)).collect(),
            primary_desc: snap.iter_rev().map(|r| (r.id.as_str(), r.rev)).collect(),
            uniq_asc: snap
              .indexes()
              .0
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            sec_asc: snap
              .indexes()
              .1
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            sec_desc: snap
              .indexes()
              .1
              .iter_rev()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            multi_asc: snap
              .indexes()
              .2
              .iter()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
            multi_desc: snap
              .indexes()
              .2
              .iter_rev()
              .map(|r| (r.id.as_str(), r.rev))
              .collect(),
          },
        );
      }
    }};
  }

  run_model!(Table<GapRowArc, GapPk, SyncGapIndexes>, 0x1234_5678_9abc_def0, "sync");
  run_model!(
    unsync::Table<GapRowArc, GapPk, UnsyncGapIndexes>,
    0x0fed_cba9_8765_4321,
    "unsync"
  );
}

#[cfg(feature = "std")]
#[test]
fn sync_radex_concurrent_readers_writers_ebr_and_bucket_cow_under_sanitizers() {
  use std::{
    sync::{
      Barrier,
      atomic::{AtomicBool, Ordering},
    },
    thread,
  };

  #[derive(Clone, Default)]
  struct ConcSchema {
    items: Table<GapRowArc, GapPk, SyncGapIndexes>,
    epoch: u32,
  }

  struct ConcSchemaTxn {
    items: radex::TableTxn<GapRowArc, GapPk, SyncGapIndexes>,
    epoch: u32,
  }

  impl Schema for ConcSchema {
    type Txn = ConcSchemaTxn;

    fn begin(&self) -> Self::Txn {
      ConcSchemaTxn {
        items: self.items.txn(),
        epoch: self.epoch,
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        items: txn.items.commit(),
        epoch: txn.epoch,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.items.notify_changes_since(&old.items);
    }
  }

  let db = Arc::new(radex::sync::Radex::<ConcSchema>::default());
  let initial_rows: u32 = 70; // > 64 -> promotes secondary & multi buckets to `Tree`.
  {
    let mut tx = db.write();
    for i in 0..initial_rows {
      let id = format!("row-{i:03}");
      let code = format!("code-{i:03}");
      tx.items
        .insert(mk_row(&id, Some(&code), "shared", &["all", "v0"], 0))
        .unwrap();
    }
    tx.epoch = 0;
    tx.commit();
  }

  // Pin an initial `ReadGuard` AND capture an owned `Snapshot` before any concurrent writes start;
  // both must observe the unmodified epoch-0 state throughout all publications and reclaims.
  let pinned_guard = db.read();
  let pinned_snap = db.snapshot();
  assert_eq!(pinned_guard.epoch, 0);
  assert_eq!(pinned_guard.items.len(), initial_rows as usize);

  let reader_count = if cfg!(miri) { 2 } else { 4 };
  let rounds: u32 = if cfg!(miri) { 6 } else { 32 };
  let start = Arc::new(Barrier::new(reader_count + 1));
  let done = Arc::new(AtomicBool::new(false));

  let mut readers = Vec::with_capacity(reader_count);
  for tid in 0..reader_count {
    let rdb = Arc::clone(&db);
    let b = Arc::clone(&start);
    let flag = Arc::clone(&done);
    readers.push(thread::spawn(move || {
      b.wait();
      let mut last_epoch = 0u32;
      loop {
        let finished = flag.load(Ordering::Acquire);
        let check = |s: &ConcSchema| {
          assert!(s.epoch >= last_epoch);
          // Every row visible in secondary & multi indexes must agree with the primary table.
          let mut sec_count = 0usize;
          for row in s.items.indexes().1.iter() {
            let p = s
              .items
              .get(row.id.as_str())
              .expect("primary matches secondary");
            assert_eq!(p.rev, row.rev);
            assert_eq!(p.group, row.group);
            sec_count += 1;
          }
          assert_eq!(sec_count, s.items.len());
          assert_eq!(s.items.indexes().0.len(), s.items.len());
          for row in s.items.indexes().2.iter_exact("all") {
            let p = s.items.get(row.id.as_str()).expect("primary matches multi");
            assert_eq!(p.rev, row.rev);
          }
          s.epoch
        };

        last_epoch = if tid % 2 == 0 {
          let guard = rdb.read();
          check(&guard)
        } else {
          let snap = rdb.snapshot();
          check(&snap)
        };
        if finished {
          break;
        }
      }
      last_epoch
    }));
  }

  start.wait();
  for round in 1..=rounds {
    let mut tx = db.write();
    match round % 4 {
      1 => {
        // Update subset of rows inside the `Tree` bucket.
        for i in (0..initial_rows).step_by(7) {
          let id = format!("row-{i:03}");
          let code = format!("code-{i:03}");
          tx.items
            .insert(mk_row(&id, Some(&code), "shared", &["all", "v1"], round))
            .unwrap();
        }
      }
      2 => {
        // Demote `"shared"` from Tree (>64) to Small (<=16).
        let _ = tx.items.remove_where(|r| {
          let n: u32 = r.id[4..].parse().unwrap();
          n >= 14
        });
      }
      3 => {
        // Re-promote `"shared"` back to Tree (>64).
        for i in 14..initial_rows {
          let id = format!("row-{i:03}");
          let code = format!("code-{i:03}");
          tx.items
            .insert(mk_row(&id, Some(&code), "shared", &["all", "v3"], round))
            .unwrap();
        }
      }
      _ => {
        // Clear and repopulate in a single atomic commit.
        let _ = tx.items.clear();
        for i in 0..initial_rows {
          let id = format!("row-{i:03}");
          let code = format!("code-{i:03}");
          tx.items
            .insert(mk_row(&id, Some(&code), "shared", &["all", "v4"], round))
            .unwrap();
        }
      }
    }
    tx.epoch = round;
    tx.commit();
  }
  done.store(true, Ordering::Release);

  for h in readers {
    assert_eq!(h.join().unwrap(), rounds);
  }

  // Verify pinned `ReadGuard` and `Snapshot` remained completely unchanged through all publishes.
  assert_eq!(pinned_guard.epoch, 0);
  assert_eq!(pinned_guard.items.len(), initial_rows as usize);
  assert_eq!(
    pinned_guard.items.indexes().1.count_exact("shared"),
    initial_rows as usize
  );
  assert!(pinned_guard.items.iter().all(|r| r.rev == 0));
  assert_eq!(pinned_snap.epoch, 0);
  assert_eq!(
    pinned_snap.items.indexes().2.count_exact("v0"),
    initial_rows as usize
  );
  drop(pinned_guard);
  drop(pinned_snap);
  assert_eq!(db.read().epoch, rounds);
}

#[cfg(feature = "std")]
#[test]
fn bucket_arc_concurrent_reader_drop_to_writer_in_place_mutation() {
  use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
  };

  struct U64Pk;
  impl PrimaryKey<u64> for U64Pk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &u64) -> Self::Ref<'_> {
      row
    }
  }

  let rounds: u64 = if cfg!(miri) { 6 } else { 64 };
  for (tier_size, target_key) in [(12u64, 6u64), (72u64, 36u64)] {
    for round in 0..rounds {
      let mut bucket = Bucket::single(1u64);
      for k in 2..=tier_size {
        bucket = bucket.insert::<U64Pk, _>(&k, k);
      }

      let reader_snap = bucket.clone();
      // `Relaxed` signal intentionally carries NO happens-before edge of its own, so TSan and Miri
      // verify that `BucketArc::drop` (`Release`) synchronizes with `BucketArc::is_unique`
      // (`Acquire`) before the writer mutates the sole-owner storage in place.
      let dropped = Arc::new(AtomicBool::new(false));
      let dropped_tx = Arc::clone(&dropped);
      let reader = thread::spawn(move || {
        assert_eq!(reader_snap.len(), tier_size as usize);
        assert_eq!(reader_snap.first(), Some(&1));
        assert_eq!(reader_snap.last(), Some(&tier_size));
        assert_eq!(reader_snap.get::<U64Pk, _>(&target_key), Some(&target_key));
        let sum: u64 = reader_snap.iter().copied().sum();
        assert_eq!(sum, tier_size * (tier_size + 1) / 2);
        drop(reader_snap);
        dropped_tx.store(true, Ordering::Relaxed);
      });

      while !dropped.load(Ordering::Relaxed) {
        thread::yield_now();
      }

      if round % 2 == 0 {
        let extra = tier_size + 10 + round;
        bucket = bucket.insert::<U64Pk, _>(&extra, extra);
        assert_eq!(bucket.len(), tier_size as usize + 1);
        assert_eq!(bucket.get::<U64Pk, _>(&extra), Some(&extra));
      } else {
        bucket = bucket.remove::<U64Pk, _>(&target_key).unwrap();
        assert_eq!(bucket.len(), tier_size as usize - 1);
        assert_eq!(bucket.get::<U64Pk, _>(&target_key), None);
      }

      reader.join().unwrap();
    }
  }
}

#[test]
fn send_sync_bounds_for_public_types() {
  fn assert_send_sync<T: Send + Sync>() {}

  assert_send_sync::<Table<GapRowArc, GapPk, SyncGapIndexes>>();
  assert_send_sync::<UniqueIndex<GapRowArc, GapCode>>();
  assert_send_sync::<SecondaryIndex<GapRowArc, GapGroup>>();
  assert_send_sync::<MultiIndex<GapRowArc, GapTags>>();
  assert_send_sync::<Bucket<GapRowArc>>();

  // `unsync` types are unconditionally `!Send` and `!Sync`, even for `Send + Sync` rows.
  assert_not_impl!(unsync::Radex<u64>: Send);
  assert_not_impl!(unsync::Radex<u64>: Sync);
  assert_not_impl!(unsync::Table<GapRowArc, GapPk, UnsyncGapIndexes>: Send);
  assert_not_impl!(unsync::Table<GapRowArc, GapPk, UnsyncGapIndexes>: Sync);
  assert_not_impl!(unsync::UniqueIndex<GapRowArc, GapCode>: Send);
  assert_not_impl!(unsync::UniqueIndex<GapRowArc, GapCode>: Sync);
  assert_not_impl!(unsync::SecondaryIndex<GapRowArc, GapGroup>: Send);
  assert_not_impl!(unsync::SecondaryIndex<GapRowArc, GapGroup>: Sync);
  assert_not_impl!(unsync::MultiIndex<GapRowArc, GapTags>: Send);
  assert_not_impl!(unsync::MultiIndex<GapRowArc, GapTags>: Sync);
  assert_not_impl!(unsync::Bucket<GapRowArc>: Send);
  assert_not_impl!(unsync::Bucket<GapRowArc>: Sync);

  // Sync containers propagate `!Send`/`!Sync` from `Row`.
  struct RcPk;
  impl PrimaryKey<Rc<u64>> for RcPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &Rc<u64>) -> Self::Ref<'_> {
      row
    }
  }
  assert_not_impl!(Table<Rc<u64>, RcPk>: Send);
  assert_not_impl!(Table<Rc<u64>, RcPk>: Sync);
  assert_not_impl!(Bucket<Rc<u64>>: Send);
  assert_not_impl!(Bucket<Rc<u64>>: Sync);

  #[cfg(feature = "std")]
  {
    assert_send_sync::<radex::sync::Radex<u64>>();
    assert_send_sync::<radex::sync::Snapshot<u64>>();
    assert_not_impl!(radex::sync::ReadGuard<'static, u64>: Send);
    assert_not_impl!(radex::sync::ReadGuard<'static, u64>: Sync);
    assert_not_impl!(radex::sync::Snapshot<Rc<u64>>: Send);
    assert_not_impl!(radex::sync::Snapshot<Rc<u64>>: Sync);
    assert_not_impl!(radex::sync::Snapshot<Cell<u64>>: Send);
    assert_not_impl!(radex::sync::Snapshot<Cell<u64>>: Sync);
  }
}

#[test]
fn invalidated_table_and_index_txn_reject_every_method_and_predicate_panic_keeps_clean() {
  #[derive(Debug, Clone)]
  struct PanicRow {
    id: u64,
    key: u64,
    boom: bool,
  }
  impl CheapClone for PanicRow {}

  struct PanicPk;
  impl PrimaryKey<PanicRow> for PanicPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &PanicRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct PanicSingle;
  impl KeyExtractor<PanicRow> for PanicSingle {
    const NAME: &'static str = "panic.single";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &PanicRow) -> Option<Self::Ref<'_>> {
      if row.boom {
        panic!("extract-boom");
      }
      Some(&row.key)
    }
  }

  struct PanicMulti;
  impl MultiKeyExtractor<PanicRow> for PanicMulti {
    const NAME: &'static str = "panic.multi";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    type Iter<'a> = core::option::IntoIter<&'a u64>;
    fn extract(row: &PanicRow) -> Self::Iter<'_> {
      if row.boom {
        panic!("multi-boom");
      }
      Some(&row.key).into_iter()
    }
  }

  let ok = PanicRow {
    id: 1,
    key: 10,
    boom: false,
  };
  let bad = PanicRow {
    id: 2,
    key: 20,
    boom: true,
  };

  // 1. Panicking predicate in `remove_where` on a clean table keeps the txn clean & usable.
  macro_rules! check_table_txn_all_methods {
    ($table_ty:ty) => {{
      let base = {
        let tbl = <$table_ty>::new();
        let mut tx = tbl.txn();
        tx.insert(ok.clone()).unwrap();
        tx.commit()
      };

      let mut clean_tx = base.txn();
      assert!(!clean_tx.is_dirty());
      let pred_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clean_tx.remove_where(|_| panic!("predicate-boom"))
      }));
      assert!(pred_res.is_err());
      assert!(!clean_tx.is_dirty());
      assert_eq!(clean_tx.len(), 1);
      assert_eq!(clean_tx.get(&1u64).unwrap().key, 10);
      assert_eq!(clean_tx.commit().len(), 1);

      // Trigger Phase 2 panic to invalidate `tx`, then verify EVERY method rejects use.
      let mut tx = base.txn();
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.insert(bad.clone());
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.allocator();
        }))
        .is_err()
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.is_dirty())).is_err());
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.len())).is_err());
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.is_empty())).is_err());
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.get(&1u64);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.longest_prefix(&1u64);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.first();
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.last();
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.iter().count())).is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          tx.iter_prefix(&1u64).count()
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.insert(ok.clone());
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.remove(&1u64);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.remove_prefix(&1u64))).is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.remove_where(|_| true)))
          .is_err()
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.clear())).is_err());
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.commit();
        }))
        .is_err()
      );
    }};
  }

  check_table_txn_all_methods!(Table<PanicRow, PanicPk, SecondaryIndex<PanicRow, PanicSingle>>);
  check_table_txn_all_methods!(
    unsync::Table<PanicRow, PanicPk, unsync::SecondaryIndex<PanicRow, PanicSingle>>
  );

  // 2. Built-in `*IndexTxn` invalidation checks on `allocator`, `apply_insert`, `apply_update`,
  //    `remove`, and `commit` across all 6 index types.
  let pk1 = 1u64.to_be_bytes();
  let pk2 = 2u64.to_be_bytes();
  macro_rules! check_index_txn_extra_methods {
    ($ty:ty, $idx:expr) => {{
      let idx: $ty = $idx;
      let mut txn = <$ty as TableIndex<PanicRow, PanicPk>>::begin(&idx);
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$ty as TableIndex<PanicRow, PanicPk>>::apply_insert(&mut txn, &pk2, &bad);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = txn.allocator();
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$ty as TableIndex<PanicRow, PanicPk>>::apply_insert(&mut txn, &pk1, &ok);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$ty as TableIndex<PanicRow, PanicPk>>::apply_update(&mut txn, &pk1, &ok, &ok);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$ty as TableIndex<PanicRow, PanicPk>>::commit(txn);
        }))
        .is_err()
      );
    }};
  }

  check_index_txn_extra_methods!(UniqueIndex<PanicRow, PanicSingle>, UniqueIndex::new());
  check_index_txn_extra_methods!(SecondaryIndex<PanicRow, PanicSingle>, SecondaryIndex::new());
  check_index_txn_extra_methods!(MultiIndex<PanicRow, PanicMulti>, MultiIndex::new());
  check_index_txn_extra_methods!(
    unsync::UniqueIndex<PanicRow, PanicSingle>,
    unsync::UniqueIndex::new()
  );
  check_index_txn_extra_methods!(
    unsync::SecondaryIndex<PanicRow, PanicSingle>,
    unsync::SecondaryIndex::new()
  );
  check_index_txn_extra_methods!(
    unsync::MultiIndex<PanicRow, PanicMulti>,
    unsync::MultiIndex::new()
  );
}

#[test]
fn indexed_remove_where_mixed_exact_and_subtree_ops_sync_and_unsync() {
  macro_rules! check_indexed_remove_where {
    ($table_ty:ty) => {{
      let tbl = <$table_ty>::new();
      let mut tx = tbl.txn();
      let rows = [
        mk_row("", Some("c-empty"), "del", &["t-empty", "t-all"], 1),
        mk_row("a", Some("c-a"), "del", &["t-a", "t-all"], 1),
        mk_row("a1", Some("c-a1"), "del", &["t-a1", "t-all"], 1),
        mk_row("a11", Some("c-a11"), "del", &["t-a11", "t-all"], 1),
        mk_row("a2", Some("c-a2"), "keep", &["t-a2", "t-all"], 1),
        mk_row("b", Some("c-b"), "del", &["t-b", "t-all"], 1),
      ];
      for r in &rows {
        tx.insert(Arc::clone(r)).unwrap();
      }
      let snap = tx.commit();

      // Mixed selection: `""` and `"a"` have surviving descendant `"a2"` (`exact == true`), while
      // `"a1"`/`"a11"` and `"b"` form wholly-selected subtrees (`exact == false`).
      let mut tx = snap.txn();
      assert_eq!(tx.remove_where(|r| r.group == "none"), 0);
      assert!(!tx.is_dirty());
      assert_eq!(tx.remove_where(|r| r.group == "del"), 5);
      let after = tx.commit();

      assert_eq!(after.len(), 1);
      assert_eq!(after.get("a2").unwrap().code.as_deref(), Some("c-a2"));
      assert_eq!(after.indexes().0.len(), 1);
      assert_eq!(after.indexes().0.get("c-a2").unwrap().id, "a2");
      assert!(after.indexes().0.get("c-a").is_none());
      assert!(after.indexes().0.get("c-a1").is_none());
      assert!(after.indexes().0.get("c-a11").is_none());
      assert_eq!(after.indexes().1.count_exact("del"), 0);
      assert_eq!(after.indexes().1.count_exact("keep"), 1);
      assert_eq!(after.indexes().2.count_exact("t-all"), 1);
      assert_eq!(after.indexes().2.count_exact("t-a11"), 0);

      // Older snapshot must still hold all 6 rows across all indexes.
      assert_eq!(snap.len(), 6);
      assert_eq!(snap.indexes().0.len(), 6);
      assert_eq!(snap.indexes().1.count_exact("del"), 5);
      assert_eq!(snap.indexes().2.count_exact("t-all"), 6);

      // `RemovalPlan::RemoveAll` on an indexed table clears primary and every index.
      let mut tx_all = snap.txn();
      assert_eq!(tx_all.remove_where(|_| true), 6);
      let empty = tx_all.commit();
      assert!(empty.is_empty());
      assert!(empty.indexes().0.is_empty());
      assert!(empty.indexes().1.is_empty());
      assert!(empty.indexes().2.is_empty());
    }};
  }

  check_indexed_remove_where!(Table<GapRowArc, GapPk, SyncGapIndexes>);
  check_indexed_remove_where!(unsync::Table<GapRowArc, GapPk, UnsyncGapIndexes>);
}

#[test]
fn txn_commit_schema_drop_and_unsync_commit_panics_preserve_lock_and_lifo_defer() {
  struct DropBoomSchema {
    version: u32,
    panic_on_commit: Rc<Cell<bool>>,
    panic_drop_version: Rc<Cell<Option<u32>>>,
    log: Rc<RefCell<Vec<&'static str>>>,
  }

  impl Clone for DropBoomSchema {
    fn clone(&self) -> Self {
      Self {
        version: self.version,
        panic_on_commit: Rc::clone(&self.panic_on_commit),
        panic_drop_version: Rc::clone(&self.panic_drop_version),
        log: Rc::clone(&self.log),
      }
    }
  }

  impl Drop for DropBoomSchema {
    fn drop(&mut self) {
      if self.panic_drop_version.get() == Some(self.version) {
        self.panic_drop_version.set(None);
        self.log.borrow_mut().push("prev-drop-boom");
        panic!("prev-schema-drop-boom");
      }
    }
  }

  struct DropBoomTxn {
    next_version: u32,
    panic_on_commit: Rc<Cell<bool>>,
    panic_drop_version: Rc<Cell<Option<u32>>>,
    log: Rc<RefCell<Vec<&'static str>>>,
  }

  impl Schema for DropBoomSchema {
    type Txn = DropBoomTxn;

    fn begin(&self) -> Self::Txn {
      DropBoomTxn {
        next_version: self.version + 1,
        panic_on_commit: Rc::clone(&self.panic_on_commit),
        panic_drop_version: Rc::clone(&self.panic_drop_version),
        log: Rc::clone(&self.log),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      if txn.panic_on_commit.replace(false) {
        panic!("unsync-commit-boom");
      }
      Self {
        version: txn.next_version,
        panic_on_commit: txn.panic_on_commit,
        panic_drop_version: txn.panic_drop_version,
        log: txn.log,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  let panic_on_commit = Rc::new(Cell::new(false));
  let panic_drop_version = Rc::new(Cell::new(None));
  let log = Rc::new(RefCell::new(Vec::new()));
  let db = unsync::Radex::new(DropBoomSchema {
    version: 0,
    panic_on_commit: Rc::clone(&panic_on_commit),
    panic_drop_version: Rc::clone(&panic_drop_version),
    log: Rc::clone(&log),
  });

  // 1. Pre-publish panic in `S::commit` leaves db untouched and discards deferred callbacks.
  panic_on_commit.set(true);
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    let log_cb = Rc::clone(&log);
    tx.defer(move || log_cb.borrow_mut().push("should-not-run"));
    tx.commit();
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-commit-boom")
  );
  assert_eq!(db.snapshot().version, 0);
  assert!(log.borrow().is_empty());

  // 2. Post-publish panic while dropping `prev` still runs deferred callbacks in LIFO order
  //    (exercises both `std` catch_first_panic and `no_std + alloc` `DeferredLifoGuard`) and
  //    propagates the first panic.
  panic_drop_version.set(Some(0));
  let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    let log_c = Rc::clone(&log);
    let log_b = Rc::clone(&log);
    let log_a = Rc::clone(&log);
    tx.defer(move || log_c.borrow_mut().push("defer-c"));
    tx.defer(move || log_b.borrow_mut().push("defer-b"));
    tx.defer(move || log_a.borrow_mut().push("defer-a"));
    tx.commit();
  }));
  assert_eq!(
    res2.unwrap_err().downcast_ref::<&str>(),
    Some(&"prev-schema-drop-boom")
  );
  assert_eq!(db.snapshot().version, 1);
  assert_eq!(
    &*log.borrow(),
    &["prev-drop-boom", "defer-a", "defer-b", "defer-c"]
  );

  // Follow-up commit succeeds cleanly.
  assert_eq!(db.write().commit().version, 2);

  // 3. `sync::Txn::commit`: writer lock is released before deferred callbacks run, even if an
  //    earlier deferred callback panics, so later deferred callbacks can re-acquire `db.write()`.
  #[cfg(feature = "std")]
  {
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct CounterSchema(u32);

    impl Schema for CounterSchema {
      type Txn = u32;
      fn begin(&self) -> Self::Txn {
        self.0 + 1
      }
      fn commit(txn: Self::Txn) -> Self {
        Self(txn)
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let sdb = radex::sync::Radex::<CounterSchema>::default();
    let slog = Mutex::new(Vec::new());
    let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = sdb.write();
      tx.defer(|| {
        // Re-acquiring write lock inside deferred callback proves `_guard` was already dropped.
        let mut inner = sdb.write();
        *inner = 10;
        inner.commit();
        slog.lock().unwrap().push("outer-follow-up");
      });
      tx.defer(|| {
        slog.lock().unwrap().push("first-boom");
        panic!("defer-first-boom");
      });
      tx.commit();
    }));
    assert_eq!(
      sres.unwrap_err().downcast_ref::<&str>(),
      Some(&"defer-first-boom")
    );
    assert_eq!(*slog.lock().unwrap(), ["first-boom", "outer-follow-up"]);
    assert_eq!(sdb.read().0, 10);
  }
}

#[test]
fn unsync_full_query_parity_tuple_arity_8_owned_key_and_prefix_ordering() {
  // 1. `OwnedKey` traits (`Debug`, `Clone`, `Copy`, `Eq`, `Ord`, `Hash`).
  struct SimpleHasher(u64);
  impl Hasher for SimpleHasher {
    fn finish(&self) -> u64 {
      self.0
    }
    fn write(&mut self, bytes: &[u8]) {
      for &b in bytes {
        self.0 = self.0.wrapping_mul(31).wrapping_add(u64::from(b));
      }
    }
  }
  let ok1 = OwnedKey(10u64);
  let ok2 = ok1;
  let ok3 = OwnedKey(20u64);
  assert_eq!(ok1, ok2);
  assert!(ok1 < ok3);
  assert_eq!(format!("{ok1:?}"), "OwnedKey(10)");
  let os1 = OwnedKey(String::from("k"));
  let os2 = os1.clone();
  assert_eq!(os1, os2);
  let mut h1 = SimpleHasher(0);
  let mut h2 = SimpleHasher(0);
  ok1.hash(&mut h1);
  ok2.hash(&mut h2);
  assert_eq!(h1.finish(), h2.finish());

  // 2. Full `unsync::{Table, TableTxn, UniqueIndex, SecondaryIndex, MultiIndex}` query parity
  //    plus prefix-key ordering (`"" < "a" < "ab" < "abc" < "b"`).
  let utbl = unsync::Table::<GapRowArc, GapPk, UnsyncGapIndexes>::default();
  let mut utx = utbl.txn();
  let _ = utx.allocator();
  assert!(utx.is_empty());
  assert!(utx.first().is_none());
  assert!(utx.longest_prefix("abc").is_none());

  for (id, code, grp, tags) in [
    ("", "c", "g", &["t"][..]),
    ("a", "ca", "g", &["t", "ta"][..]),
    ("ab", "cab", "ga", &["ta", "tab"][..]),
    ("abc", "cabc", "ga", &["tab"][..]),
    ("b", "cb", "gb", &["tb"][..]),
  ] {
    utx.insert(mk_row(id, Some(code), grp, tags, 1)).unwrap();
  }
  assert!(!utx.is_empty());
  assert_eq!(utx.first().unwrap().id, "");
  assert_eq!(utx.last().unwrap().id, "b");
  assert_eq!(utx.longest_prefix("abcd").unwrap().id, "abc");
  assert_eq!(utx.iter_prefix("a").count(), 3);
  let usnap = utx.commit();

  // Clean TableTxn query parity.
  let clean_utx = usnap.txn();
  assert!(!clean_utx.is_dirty());
  assert!(!clean_utx.is_empty());
  assert_eq!(clean_utx.first().unwrap().id, "");
  assert_eq!(clean_utx.longest_prefix("abz").unwrap().id, "ab");
  assert_eq!(clean_utx.iter_prefix("ab").count(), 2);

  // `unsync::Table` queries.
  assert_eq!(usnap.longest_prefix("abz").unwrap().id, "ab");
  assert_eq!(
    usnap.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["", "a", "ab", "abc", "b"]
  );
  assert_eq!(
    usnap.iter_rev().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["b", "abc", "ab", "a", ""]
  );
  assert_eq!(
    usnap
      .iter_prefix_rev("a")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["abc", "ab", "a"]
  );
  assert_eq!(
    usnap
      .iter_lower_bound("ab")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["ab", "abc", "b"]
  );
  assert_eq!(
    usnap
      .iter_reverse_lower_bound("ab")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["ab", "a", ""]
  );

  let (uu, us, um) = usnap.indexes();
  assert_eq!(uu.longest_prefix("cabz").unwrap().id, "ab");
  assert_eq!(
    uu.iter_rev().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["b", "abc", "ab", "a", ""]
  );
  assert_eq!(uu.iter_prefix("ca").count(), 3);
  assert_eq!(
    uu.iter_prefix_rev("ca")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["abc", "ab", "a"]
  );
  assert_eq!(uu.iter_lower_bound("cab").count(), 3);
  assert_eq!(uu.iter_reverse_lower_bound("cab").count(), 3);

  assert_eq!(
    us.iter_rev().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["b", "abc", "ab", "a", ""]
  );
  assert_eq!(
    us.iter_exact_rev("g")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["a", ""]
  );
  assert_eq!(us.iter_prefix("ga").count(), 2);
  assert_eq!(
    us.iter_prefix_rev("ga")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["abc", "ab"]
  );
  assert_eq!(us.iter_lower_bound("ga").count(), 3);
  assert_eq!(us.iter_reverse_lower_bound("ga").count(), 4);

  assert_eq!(um.iter_rev().count(), 7);
  assert_eq!(
    um.iter_exact_rev("ta")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["ab", "a"]
  );
  assert_eq!(um.iter_prefix("ta").count(), 4);
  assert_eq!(um.iter_prefix_rev("ta").count(), 4);
  assert_eq!(um.iter_lower_bound("tab").count(), 3);
  assert_eq!(um.iter_reverse_lower_bound("ta").count(), 4);

  // Prefix key ordering inside `Bucket` across Single/Small/Tree tiers.
  struct StrPk;
  impl PrimaryKey<&'static str> for StrPk {
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &&'static str) -> Self::Ref<'_> {
      row
    }
  }
  let mut pb = Bucket::single("ab");
  for k in ["", "abc", "a", "b"] {
    pb = pb.insert::<StrPk, _>(k, k);
  }
  assert_eq!(
    pb.iter().copied().collect::<Vec<_>>(),
    alloc::vec!["", "a", "ab", "abc", "b"]
  );
  assert_eq!(pb.get::<StrPk, _>("a"), Some(&"a"));
  assert_eq!(pb.get::<StrPk, _>("ab"), Some(&"ab"));

  // UniqueIndex validate_update with prefix keys ("a" <-> "ab").
  let mut utx2 = usnap.txn();
  let err = utx2
    .insert(mk_row("a", Some("cab"), "g", &[], 2))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("gap.code"));
  utx2
    .insert(mk_row("a", Some("ca_new"), "g", &[], 2))
    .unwrap();
  let usnap2 = utx2.commit();
  assert!(usnap2.indexes().0.get("ca").is_none());
  assert_eq!(usnap2.indexes().0.get("ca_new").unwrap().id, "a");

  // 3. `TableIndex` 8-tuple arity (`(I0, I1, I2, I3, I4, I5, I6, I7)`).
  #[derive(Clone, Copy, Debug)]
  struct EightRow {
    id: u64,
    cols: [u64; 8],
  }
  impl CheapClone for EightRow {}

  struct EightPk;
  impl PrimaryKey<EightRow> for EightPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &EightRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct ColKey<const IDX: usize>;
  impl<const IDX: usize> KeyExtractor<EightRow> for ColKey<IDX> {
    const NAME: &'static str = "eight.col";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &EightRow) -> Option<Self::Ref<'_>> {
      Some(&row.cols[IDX])
    }
  }

  type EightTuple = (
    UniqueIndex<EightRow, ColKey<0>>,
    UniqueIndex<EightRow, ColKey<1>>,
    SecondaryIndex<EightRow, ColKey<2>>,
    SecondaryIndex<EightRow, ColKey<3>>,
    SecondaryIndex<EightRow, ColKey<4>>,
    SecondaryIndex<EightRow, ColKey<5>>,
    SecondaryIndex<EightRow, ColKey<6>>,
    UniqueIndex<EightRow, ColKey<7>>,
  );

  const {
    assert!(<EightTuple as TableIndex<EightRow, EightPk>>::SUPPORTS_CLEAN_VALIDATION);
    assert!(<EightTuple as TableIndex<EightRow, EightPk>>::NEEDS_PER_ROW_REMOVE);
  }

  let t8 = Table::<EightRow, EightPk, EightTuple>::default();
  #[cfg(feature = "watch")]
  let w7 = t8.indexes().7.watch(&17u64);

  let mut tx8 = t8.txn();
  tx8
    .insert(EightRow {
      id: 1,
      cols: [10, 11, 12, 13, 14, 15, 16, 17],
    })
    .unwrap();
  // Collide on slot 7 (the 8th tuple element) to verify clean/dirty validation reaches I7.
  let err7 = tx8
    .insert(EightRow {
      id: 2,
      cols: [20, 21, 22, 23, 24, 25, 26, 17],
    })
    .unwrap_err();
  assert_eq!(err7.kind(), Error::unique_violation("eight.col"));
  let s8 = tx8.commit();
  #[cfg(feature = "watch")]
  {
    s8.notify_changes_since(&t8);
    let mut fut = w7.changed();
    let waker = core::task::Waker::noop();
    let mut cx = core::task::Context::from_waker(waker);
    assert!(core::future::Future::poll(core::pin::Pin::new(&mut fut), &mut cx).is_ready());
  }
  assert_eq!(s8.indexes().7.get(&17u64).unwrap().id, 1);
  assert_eq!(s8.indexes().5.count_exact(&15u64), 1);

  let mut tx8_clear = s8.txn();
  assert_eq!(tx8_clear.clear(), 1);
  let s8_empty = tx8_clear.commit();
  assert!(s8_empty.is_empty());
  assert!(s8_empty.indexes().0.is_empty());
  assert!(s8_empty.indexes().7.is_empty());
}
