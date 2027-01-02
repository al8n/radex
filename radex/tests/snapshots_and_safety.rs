extern crate alloc;

use alloc::{collections::BTreeMap, string::String, sync::Arc, vec::Vec};
use core::{
  panic::{RefUnwindSafe, UnwindSafe},
  sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

use radex::{
  Bucket, BucketedIter, CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey,
  RowIter, SecondaryIndex, Table, UniqueIndex, unsync,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
  id: Vec<u8>,
  code: Vec<u8>,
  group: Vec<u8>,
  tags: Vec<Vec<u8>>,
  val: u64,
}

type EntryRow = Arc<Entry>;

struct EntryId;
impl PrimaryKey<EntryRow> for EntryId {
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &EntryRow) -> Self::Ref<'_> {
    row.id.as_slice()
  }
}

struct EntryCode;
impl KeyExtractor<EntryRow> for EntryCode {
  const NAME: &'static str = "snap.code";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &EntryRow) -> Option<Self::Ref<'_>> {
    Some(row.code.as_slice())
  }
}

struct EntryGroup;
impl KeyExtractor<EntryRow> for EntryGroup {
  const NAME: &'static str = "snap.group";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &EntryRow) -> Option<Self::Ref<'_>> {
    Some(row.group.as_slice())
  }
}

struct EntryTags;
impl MultiKeyExtractor<EntryRow> for EntryTags {
  const NAME: &'static str = "snap.tags";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, Vec<u8>>, fn(&'a Vec<u8>) -> &'a [u8]>;

  fn extract(row: &EntryRow) -> Self::Iter<'_> {
    row.tags.iter().map(Vec::as_slice as fn(&Vec<u8>) -> &[u8])
  }
}

type SyncEntryIndexes = (
  UniqueIndex<EntryRow, EntryCode>,
  SecondaryIndex<EntryRow, EntryGroup>,
  MultiIndex<EntryRow, EntryTags>,
);
type SyncEntryTable = Table<EntryRow, EntryId, SyncEntryIndexes>;

type UnsyncEntryIndexes = (
  unsync::UniqueIndex<EntryRow, EntryCode>,
  unsync::SecondaryIndex<EntryRow, EntryGroup>,
  unsync::MultiIndex<EntryRow, EntryTags>,
);
type UnsyncEntryTable = unsync::Table<EntryRow, EntryId, UnsyncEntryIndexes>;

fn entry_row(id: &[u8], group: &[u8], val: u64) -> EntryRow {
  Arc::new(Entry {
    id: id.to_vec(),
    code: id.to_vec(),
    group: group.to_vec(),
    tags: alloc::vec![id.to_vec(), group.to_vec()],
    val,
  })
}

struct Rng(u64);

impl Rng {
  fn new(seed: u64) -> Self {
    Self(seed)
  }

  fn next_u64(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
  }

  fn gen_range(&mut self, upper: usize) -> usize {
    (self.next_u64() as usize) % upper
  }
}

#[derive(Debug)]
struct TrackedRow {
  id: u64,
  group: u64,
  created: Arc<AtomicUsize>,
  dropped: Arc<AtomicUsize>,
  panic_drop_id: Option<u64>,
  panic_drop_armed: Arc<AtomicBool>,
  fail_clone_countdown: Arc<AtomicUsize>,
}

impl TrackedRow {
  fn new(
    id: u64,
    group: u64,
    created: &Arc<AtomicUsize>,
    dropped: &Arc<AtomicUsize>,
    panic_drop_id: Option<u64>,
    panic_drop_armed: &Arc<AtomicBool>,
    fail_clone_countdown: &Arc<AtomicUsize>,
  ) -> Self {
    created.fetch_add(1, Ordering::SeqCst);
    Self {
      id,
      group,
      created: Arc::clone(created),
      dropped: Arc::clone(dropped),
      panic_drop_id,
      panic_drop_armed: Arc::clone(panic_drop_armed),
      fail_clone_countdown: Arc::clone(fail_clone_countdown),
    }
  }
}

impl Clone for TrackedRow {
  fn clone(&self) -> Self {
    let prev = self.fail_clone_countdown.load(Ordering::SeqCst);
    if prev > 0
      && self
        .fail_clone_countdown
        .compare_exchange(prev, prev - 1, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
      && prev == 1
    {
      panic!("tracked-row-clone-boom");
    }
    self.created.fetch_add(1, Ordering::SeqCst);
    Self {
      id: self.id,
      group: self.group,
      created: Arc::clone(&self.created),
      dropped: Arc::clone(&self.dropped),
      panic_drop_id: self.panic_drop_id,
      panic_drop_armed: Arc::clone(&self.panic_drop_armed),
      fail_clone_countdown: Arc::clone(&self.fail_clone_countdown),
    }
  }
}

impl CheapClone for TrackedRow {}

impl Drop for TrackedRow {
  fn drop(&mut self) {
    self.dropped.fetch_add(1, Ordering::SeqCst);
    if self.panic_drop_id == Some(self.id)
      && !std::thread::panicking()
      && self.panic_drop_armed.swap(false, Ordering::SeqCst)
    {
      panic!("tracked-row-drop-boom");
    }
  }
}

struct TrackedId;
impl PrimaryKey<TrackedRow> for TrackedId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &TrackedRow) -> Self::Ref<'_> {
    &row.id
  }
}

struct TrackedCode;
impl KeyExtractor<TrackedRow> for TrackedCode {
  const NAME: &'static str = "tracked.code";
  const ALLOW_MISSING: bool = false;
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &TrackedRow) -> Option<Self::Ref<'_>> {
    Some(&row.id)
  }
}

struct TrackedGroup;
impl KeyExtractor<TrackedRow> for TrackedGroup {
  const NAME: &'static str = "tracked.group";
  const ALLOW_MISSING: bool = false;
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &TrackedRow) -> Option<Self::Ref<'_>> {
    Some(&row.group)
  }
}

struct TrackedTags;
impl MultiKeyExtractor<TrackedRow> for TrackedTags {
  const NAME: &'static str = "tracked.tags";
  const ALLOW_MISSING: bool = false;
  type Key = u64;
  type Ref<'a> = &'a u64;
  type Iter<'a> = core::iter::Once<&'a u64>;

  fn extract(row: &TrackedRow) -> Self::Iter<'_> {
    core::iter::once(&row.group)
  }
}

type SyncTrackedIndexes = (
  UniqueIndex<TrackedRow, TrackedCode>,
  SecondaryIndex<TrackedRow, TrackedGroup>,
  MultiIndex<TrackedRow, TrackedTags>,
);
type SyncTrackedTable = Table<TrackedRow, TrackedId, SyncTrackedIndexes>;

type UnsyncTrackedIndexes = (
  unsync::UniqueIndex<TrackedRow, TrackedCode>,
  unsync::SecondaryIndex<TrackedRow, TrackedGroup>,
  unsync::MultiIndex<TrackedRow, TrackedTags>,
);
type UnsyncTrackedTable = unsync::Table<TrackedRow, TrackedId, UnsyncTrackedIndexes>;

#[test]
fn iterators_and_collections_implement_send_sync_and_unwind_safety() {
  fn assert_send_sync<T: Send + Sync>() {}
  fn assert_send_sync_val<T: Send + Sync>(_val: T) {}
  fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}

  // Static auto-trait probes for borrowed iterators.
  assert_send_sync::<RowIter<'_, u8, u64>>();
  assert_send_sync::<RowIter<'_, char, Arc<String>>>();
  assert_send_sync::<BucketedIter<'_, u8, u64>>();
  assert_send_sync::<BucketedIter<'_, char, Arc<String>>>();

  // Static auto-trait probes for Table and all three index types.
  assert_send_sync::<SyncEntryTable>();
  assert_send_sync::<UniqueIndex<EntryRow, EntryCode>>();
  assert_send_sync::<SecondaryIndex<EntryRow, EntryGroup>>();
  assert_send_sync::<MultiIndex<EntryRow, EntryTags>>();

  assert_unwind_safe::<SyncEntryTable>();
  assert_unwind_safe::<UniqueIndex<EntryRow, EntryCode>>();
  assert_unwind_safe::<SecondaryIndex<EntryRow, EntryGroup>>();
  assert_unwind_safe::<MultiIndex<EntryRow, EntryTags>>();

  // Value-level iterator probes across forward, reverse, prefix, and range modes.
  let mut tx = SyncEntryTable::new().txn();
  tx.insert(entry_row(b"a", b"g", 1)).unwrap();
  tx.insert(entry_row(b"b", b"g", 2)).unwrap();
  let snap = tx.commit();

  assert_send_sync_val(snap.iter());
  assert_send_sync_val(snap.iter_rev());
  assert_send_sync_val(snap.iter_prefix(b"a".as_slice()));
  assert_send_sync_val(snap.iter_prefix_rev(b"a".as_slice()));
  assert_send_sync_val(snap.iter_lower_bound(b"a".as_slice()));
  assert_send_sync_val(snap.iter_reverse_lower_bound(b"b".as_slice()));

  assert_send_sync_val(snap.indexes().0.iter());
  assert_send_sync_val(snap.indexes().0.iter_rev());
  assert_send_sync_val(snap.indexes().1.iter());
  assert_send_sync_val(snap.indexes().1.iter_rev());
  assert_send_sync_val(snap.indexes().1.iter_prefix(b"g".as_slice()));
  assert_send_sync_val(snap.indexes().1.iter_lower_bound(b"g".as_slice()));
  assert_send_sync_val(snap.indexes().2.iter());
  assert_send_sync_val(snap.indexes().2.iter_reverse_lower_bound(b"z".as_slice()));
}

#[test]
fn cow_snapshot_isolation_across_merges_wide_fanout_forks_and_drops() {
  macro_rules! check {
    ($table_ty:ty) => {{
      // 1. Sibling-delete path-compression merge + surviving-sibling overwrite in ONE transaction
      //    remains completely isolated from base snapshot and concurrent forked transaction.
      let left = b"merge/long_compressed_prefix_0123456789/left";
      let right = b"merge/long_compressed_prefix_0123456789/right";
      let other = b"other/key";

      let mut tx0 = <$table_ty>::new().txn();
      tx0.insert(entry_row(left, b"g1", 10)).unwrap();
      tx0.insert(entry_row(right, b"g1", 20)).unwrap();
      tx0.insert(entry_row(other, b"g2", 30)).unwrap();
      let s0 = tx0.commit();

      let mut concurrent_fork = s0.txn();
      let mut merge_tx = s0.txn();
      assert_eq!(merge_tx.remove(right.as_slice()).map(|r| r.val), Some(20));
      let replaced = merge_tx
        .insert(entry_row(left, b"g1_new", 101))
        .unwrap()
        .unwrap();
      assert_eq!(replaced.val, 10);
      let s1 = merge_tx.commit();

      concurrent_fork
        .insert(entry_row(b"fork/k", b"g3", 40))
        .unwrap();
      let s2 = concurrent_fork.commit();

      // Base snapshot s0 and forked s2 must see original left=10 and right=20 untouched.
      assert_eq!(s0.len(), 3);
      assert_eq!(s0.get(left.as_slice()).map(|r| r.val), Some(10));
      assert_eq!(s0.get(right.as_slice()).map(|r| r.val), Some(20));
      assert_eq!(s0.indexes().1.count_exact(b"g1".as_slice()), 2);

      assert_eq!(s2.len(), 4);
      assert_eq!(s2.get(left.as_slice()).map(|r| r.val), Some(10));
      assert_eq!(s2.get(right.as_slice()).map(|r| r.val), Some(20));
      assert_eq!(s2.get(b"fork/k".as_slice()).map(|r| r.val), Some(40));

      // Merged snapshot s1 sees right removed and left updated.
      assert_eq!(s1.len(), 2);
      assert_eq!(s1.get(left.as_slice()).map(|r| r.val), Some(101));
      assert!(s1.get(right.as_slice()).is_none());
      assert_eq!(s1.indexes().1.count_exact(b"g1".as_slice()), 0);
      assert_eq!(s1.indexes().1.count_exact(b"g1_new".as_slice()), 1);

      // 2. Wide 256-fanout + large batch diverging snapshot forks + intermediate snapshot drops.
      let mut base_oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut btx = <$table_ty>::new().txn();
      for b in 0..=255u8 {
        let k = alloc::vec![b'f', b];
        let v = u64::from(b) + 1;
        btx.insert(entry_row(&k, &[b % 16], v)).unwrap();
        base_oracle.insert(k, v);
      }
      let base_snap = btx.commit();

      let mut snapshots: Vec<(Option<$table_ty>, BTreeMap<Vec<u8>, u64>)> = Vec::new();
      snapshots.push((Some(base_snap.clone()), base_oracle.clone()));

      let rounds = if cfg!(miri) { 6 } else { 14 };
      let ops_per_round = if cfg!(miri) { 20 } else { 180 };
      let mut rng = Rng::new(0xC002_1234_5678_9ABC);

      // Build two diverging snapshot histories from `base_snap`.
      for branch in 0..2u64 {
        let mut cur_snap = base_snap.clone();
        let mut cur_oracle = base_oracle.clone();
        for round in 0..rounds {
          let mut tx = cur_snap.txn();
          for op in 0..ops_per_round {
            let key = alloc::vec![b'f', rng.gen_range(256) as u8];
            let v = (branch << 32) | ((round as u64) << 16) | (op as u64) + 1000;
            if rng.gen_range(3) == 0 {
              tx.remove(key.as_slice());
              cur_oracle.remove(&key);
            } else {
              let g = [rng.gen_range(16) as u8];
              tx.insert(entry_row(&key, &g, v)).unwrap();
              cur_oracle.insert(key, v);
            }
          }
          cur_snap = tx.commit();
          snapshots.push((Some(cur_snap.clone()), cur_oracle.clone()));
        }
      }

      // Drop odd-numbered intermediate snapshots to exercise intermediate reclamation while
      // keeping older and newer snapshots alive.
      for (idx, (slot, _)) in snapshots.iter_mut().enumerate() {
        if idx % 2 == 1 {
          *slot = None;
        }
      }

      for (slot, oracle) in &snapshots {
        if let Some(snap) = slot {
          let got: Vec<(Vec<u8>, u64)> = snap.iter().map(|r| (r.id.clone(), r.val)).collect();
          let want: Vec<(Vec<u8>, u64)> = oracle.iter().map(|(k, v)| (k.clone(), *v)).collect();
          assert_eq!(got, want);
          assert_eq!(snap.indexes().0.len(), oracle.len());
          let got_u: Vec<(Vec<u8>, u64)> = snap
            .indexes()
            .0
            .iter()
            .map(|r| (r.id.clone(), r.val))
            .collect();
          assert_eq!(got_u, want);
        }
      }
    }};
  }

  check!(SyncEntryTable);
  check!(UnsyncEntryTable);
}

#[cfg(feature = "std")]
#[test]
fn concurrent_readers_writer_commits_forks_and_snapshot_churn() {
  use radex::{Schema, SchemaTable, TableTxn};
  use std::{sync::Barrier, thread};

  #[derive(Clone, Default)]
  struct ConcurrentSchema {
    entries: SyncEntryTable,
  }

  struct ConcurrentTxn {
    entries: TableTxn<EntryRow, EntryId, SyncEntryIndexes>,
  }

  impl Schema for ConcurrentSchema {
    type Txn = ConcurrentTxn;

    fn begin(&self) -> Self::Txn {
      ConcurrentTxn {
        entries: self.entries.begin_table(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        entries: Table::commit_table(txn.entries),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.entries.notify_table_changes_since(&old.entries);
    }
  }

  // 1. Concurrent multi-index readers racing serialized writer commits and aborts.
  let db = radex::sync::Radex::<ConcurrentSchema>::default();
  {
    let mut tx = db.write();
    for i in 0u8..32 {
      tx.entries
        .insert(entry_row(&[b'k', i], &[b'g', i % 4], u64::from(i)))
        .unwrap();
    }
    tx.commit();
  }

  let reader_count = if cfg!(miri) { 2 } else { 4 };
  let writer_rounds = if cfg!(miri) { 20 } else { 150 };
  let done = AtomicBool::new(false);
  let start = Barrier::new(reader_count + 1);

  thread::scope(|s| {
    for r_idx in 0..reader_count {
      let db_ref = &db;
      let done_ref = &done;
      let start_ref = &start;
      s.spawn(move || {
        start_ref.wait();
        let mut reads = 0usize;
        while !done_ref.load(Ordering::Acquire) || reads < 4 {
          let guard = db_ref.read();
          let tbl = &guard.entries;
          let count = tbl.len();
          assert_eq!(tbl.indexes().0.len(), count);
          for row in tbl.iter() {
            assert_eq!(
              tbl.indexes().0.get(row.code.as_slice()).map(|r| r.val),
              Some(row.val)
            );
            assert!(tbl.indexes().1.count_exact(row.group.as_slice()) >= 1);
            assert!(tbl.indexes().2.count_exact(row.id.as_slice()) >= 1);
          }
          drop(guard);

          let snap = db_ref.snapshot();
          assert_eq!(snap.entries.indexes().0.len(), snap.entries.len());
          let _ = snap.entries.iter_rev().take(r_idx + 2).count();
          reads += 1;
        }
      });
    }

    start.wait();
    for round in 0..writer_rounds {
      let mut tx = db.write();
      let idx = (round % 32) as u8;
      let val = (round as u64) + 100;
      if round % 5 == 0 {
        tx.entries.remove([b'k', idx].as_slice());
        tx.abort();
      } else if round % 3 == 0 {
        tx.entries.remove([b'k', idx].as_slice());
        tx.commit();
      } else {
        tx.entries
          .insert(entry_row(&[b'k', idx], &[b'g', (round % 8) as u8], val))
          .unwrap();
        tx.commit();
      }
    }
    done.store(true, Ordering::Release);
  });

  // 2. Sibling forked snapshots mutated concurrently across threads without cross-contamination.
  let base_snap = db.snapshot();
  let base_pairs: Vec<(Vec<u8>, u64)> = base_snap
    .entries
    .iter()
    .map(|r| (r.id.clone(), r.val))
    .collect();

  let fork_threads = if cfg!(miri) { 2 } else { 4 };
  let fork_ops = if cfg!(miri) { 20 } else { 80 };
  thread::scope(|s| {
    for tid in 0..fork_threads {
      let snap = base_snap.clone();
      s.spawn(move || {
        let mut local = snap.entries.clone();
        for step in 0..fork_ops {
          let mut tx = local.txn();
          let k = [b't', tid as u8, step as u8];
          tx.insert(entry_row(
            &k,
            &[b'f', tid as u8],
            ((tid as u64) << 16) + (step as u64),
          ))
          .unwrap();
          // Also overwrite a shared key inside the thread-local fork.
          tx.insert(entry_row(
            b"shared_fork_key",
            &[b'f', tid as u8],
            tid as u64,
          ))
          .unwrap();
          local = tx.commit();
        }
        assert_eq!(
          local.get(b"shared_fork_key".as_slice()).map(|r| r.val),
          Some(tid as u64)
        );
        for other_tid in 0..fork_threads {
          if other_tid != tid {
            assert!(local.get([b't', other_tid as u8, 0u8].as_slice()).is_none());
          }
        }
      });
    }
  });

  // Base snapshot must remain identical after all thread-local forks finished.
  let after_pairs: Vec<(Vec<u8>, u64)> = base_snap
    .entries
    .iter()
    .map(|r| (r.id.clone(), r.val))
    .collect();
  assert_eq!(after_pairs, base_pairs);

  // 3. Concurrent snapshot clone and drop churn across threads.
  let churn_rounds = if cfg!(miri) { 25 } else { 250 };
  thread::scope(|s| {
    for _ in 0..fork_threads {
      let root = base_snap.clone();
      s.spawn(move || {
        for _ in 0..churn_rounds {
          let s1 = root.clone();
          let s2 = s1.entries.clone();
          assert_eq!(s2.len(), root.entries.len());
          drop(s1);
          drop(s2);
        }
      });
    }
  });
}

#[test]
fn remove_where_high_fanout_and_panic_safety() {
  macro_rules! check_fanout {
    ($table_ty:ty) => {{
      let mut tx = <$table_ty>::new().txn();
      for b in 0..=255u8 {
        tx.insert(entry_row(&[b], &[b % 8], u64::from(b))).unwrap();
      }
      let snap = tx.commit();

      // Remove every even byte key across 256-child fanout.
      let mut rtx = snap.txn();
      assert_eq!(rtx.remove_where(|r| r.id[0] % 2 == 0), 128);
      let odd_only = rtx.commit();
      assert_eq!(odd_only.len(), 128);
      assert_eq!(odd_only.indexes().0.len(), 128);
      for b in 0..=255u8 {
        assert_eq!(odd_only.get([b].as_slice()).is_some(), b % 2 == 1);
      }

      // Remove a contiguous middle band 64..=191.
      let mut rtx2 = odd_only.txn();
      let removed = rtx2.remove_where(|r| (64..=191).contains(&r.id[0]));
      assert_eq!(removed, 64);
      let after = rtx2.commit();
      assert_eq!(after.len(), 64);
      assert_eq!(after.indexes().0.len(), 64);
    }};
  }

  check_fanout!(SyncEntryTable);
  check_fanout!(UnsyncEntryTable);

  // Panicking user predicate on clean and dirty tables, plus panicking Row::drop during
  // remove_where.
  macro_rules! check_panics {
    ($table_ty:ty) => {{
      let created = Arc::new(AtomicUsize::new(0));
      let dropped = Arc::new(AtomicUsize::new(0));
      let panic_armed = Arc::new(AtomicBool::new(false));
      let fail_clone = Arc::new(AtomicUsize::new(0));

      let base = {
        let mut tx = <$table_ty>::new().txn();
        for id in 0..20u64 {
          tx.insert(TrackedRow::new(
            id,
            id % 4,
            &created,
            &dropped,
            None,
            &panic_armed,
            &fail_clone,
          ))
          .unwrap();
        }
        tx.commit()
      };

      // 1. Predicate panics on a clean transaction: txn remains clean and base stays intact.
      let mut clean_tx = base.txn();
      let mut seen = 0usize;
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clean_tx.remove_where(|r| {
          seen += 1;
          if r.id == 10 {
            panic!("predicate-clean-boom");
          }
          r.id % 2 == 0
        })
      }));
      assert!(res.is_err());
      assert!(seen >= 10);
      assert!(!clean_tx.is_dirty());
      let clean_committed = clean_tx.commit();
      assert_eq!(clean_committed.len(), 20);
      drop(clean_committed);

      // 2. Predicate panics on a dirty transaction: prior staged write remains intact.
      let mut dirty_tx = base.txn();
      dirty_tx
        .insert(TrackedRow::new(
          999,
          1,
          &created,
          &dropped,
          None,
          &panic_armed,
          &fail_clone,
        ))
        .unwrap();
      let res_dirty = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dirty_tx.remove_where(|r| {
          if r.id == 15 {
            panic!("predicate-dirty-boom");
          }
          r.id < 5
        })
      }));
      assert!(res_dirty.is_err());
      assert!(dirty_tx.is_dirty());
      assert_eq!(dirty_tx.len(), 21);
      assert!(dirty_tx.get(&999u64).is_some());
      drop(dirty_tx);

      // 3. Row::drop panics partway through remove_where: committed base stays intact and zero
      //    rows leak.
      let drop_panic_base = {
        let mut tx = <$table_ty>::new().txn();
        for id in 0..12u64 {
          tx.insert(TrackedRow::new(
            id,
            id % 3,
            &created,
            &dropped,
            Some(4),
            &panic_armed,
            &fail_clone,
          ))
          .unwrap();
        }
        tx.commit()
      };
      panic_armed.store(true, Ordering::SeqCst);
      let mut rtx = drop_panic_base.txn();
      let res_drop = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rtx.remove_where(|r| r.id % 2 == 0)
      }));
      assert!(res_drop.is_err());
      let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(rtx)));
      assert_eq!(drop_panic_base.len(), 12);
      assert_eq!(drop_panic_base.indexes().0.len(), 12);
      let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        drop(drop_panic_base);
      }));
      drop(base);

      assert_eq!(
        dropped.load(Ordering::SeqCst),
        created.load(Ordering::SeqCst)
      );
    }};
  }

  check_panics!(SyncTrackedTable);
  check_panics!(UnsyncTrackedTable);
}

#[test]
fn drop_counting_across_tiers_and_panicking_row_drop() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let created = Arc::new(AtomicUsize::new(0));
      let dropped = Arc::new(AtomicUsize::new(0));
      let panic_armed = Arc::new(AtomicBool::new(false));
      let fail_clone = Arc::new(AtomicUsize::new(0));

      // 1. Exact-once drop counting across Table + all 3 indexes including Tree buckets (>64 rows
      //    sharing the same secondary/multi group key).
      {
        let mut tx = <$table_ty>::new().txn();
        for id in 0..76u64 {
          tx.insert(TrackedRow::new(
            id,
            7,
            &created,
            &dropped,
            None,
            &panic_armed,
            &fail_clone,
          ))
          .unwrap();
        }
        let s1 = tx.commit();
        assert_eq!(s1.indexes().1.count_exact(&7u64), 76);
        assert_eq!(s1.indexes().2.count_exact(&7u64), 76);

        let mut tx2 = s1.txn();
        for id in 0..20u64 {
          tx2
            .insert(TrackedRow::new(
              id,
              8,
              &created,
              &dropped,
              None,
              &panic_armed,
              &fail_clone,
            ))
            .unwrap();
        }
        for id in 20..40u64 {
          assert!(tx2.remove(&id).is_some());
        }
        let s2 = tx2.commit();
        let mut tx3 = s2.txn();
        assert_eq!(tx3.clear(), 56);
        let s3 = tx3.commit();
        assert!(s3.is_empty());

        drop(s3);
        drop(s2);
        drop(s1);
      }
      assert!(created.load(Ordering::SeqCst) > 0);
      assert_eq!(
        dropped.load(Ordering::SeqCst),
        created.load(Ordering::SeqCst)
      );

      // 2. Panicking Row::drop during Table drop, TableTxn::clear, and TableTxn::remove.
      for mode in ["table_drop", "txn_clear", "txn_remove"] {
        let c = Arc::new(AtomicUsize::new(0));
        let d = Arc::new(AtomicUsize::new(0));
        let armed = Arc::new(AtomicBool::new(false));
        let fc = Arc::new(AtomicUsize::new(0));

        let tbl = {
          let mut tx = <$table_ty>::new().txn();
          for id in 0..70u64 {
            tx.insert(TrackedRow::new(id, 1, &c, &d, Some(33), &armed, &fc))
              .unwrap();
          }
          tx.commit()
        };

        armed.store(true, Ordering::SeqCst);
        match mode {
          "table_drop" => {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
              drop(tbl);
            }));
            assert!(res.is_err(), "expected drop panic in {mode}");
          }
          "txn_clear" => {
            let mut tx = tbl.txn();
            drop(tbl);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
              let _ = tx.clear();
            }));
            assert!(res.is_err(), "expected drop panic in {mode}");
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
              drop(tx);
            }));
          }
          "txn_remove" => {
            let mut tx = tbl.txn();
            drop(tbl);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
              let _ = tx.remove(&33u64);
            }));
            assert!(res.is_err(), "expected drop panic in {mode}");
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
              drop(tx);
            }));
          }
          _ => unreachable!(),
        }
        assert_eq!(
          d.load(Ordering::SeqCst),
          c.load(Ordering::SeqCst),
          "drop imbalance after panic in {mode}"
        );
      }
    }};
  }

  check!(SyncTrackedTable);
  check!(UnsyncTrackedTable);
}

#[test]
fn panicking_row_clone_preserves_snapshot_and_frees_partial_allocations() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let created = Arc::new(AtomicUsize::new(0));
      let dropped = Arc::new(AtomicUsize::new(0));
      let panic_armed = Arc::new(AtomicBool::new(false));
      let fail_clone = Arc::new(AtomicUsize::new(0));

      // Seed a shared snapshot with a 10-row Small bucket on group=42 so inserting into a derived
      // txn triggers both primary/index row clones AND Bucket COW Vec cloning.
      let base = {
        let mut tx = <$table_ty>::new().txn();
        for id in 0..10u64 {
          tx.insert(TrackedRow::new(
            id,
            42,
            &created,
            &dropped,
            None,
            &panic_armed,
            &fail_clone,
          ))
          .unwrap();
        }
        tx.commit()
      };

      // Sweep fail_clone countdown 1..=16 to hit every clone site (primary insert, unique index,
      // secondary COW bucket clone, multi COW bucket clone).
      let mut panics_observed = 0usize;
      for step in 1..=16usize {
        fail_clone.store(step, Ordering::SeqCst);
        let mut tx = base.txn();
        let row = TrackedRow::new(
          100 + (step as u64),
          42,
          &created,
          &dropped,
          None,
          &panic_armed,
          &fail_clone,
        );
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.insert(row)));
        fail_clone.store(0, Ordering::SeqCst);
        if res.is_err() {
          panics_observed += 1;
        }
        drop(tx);

        // Prior snapshot must remain completely intact across primary and all indexes.
        assert_eq!(base.len(), 10);
        assert_eq!(base.indexes().0.len(), 10);
        assert_eq!(base.indexes().1.count_exact(&42u64), 10);
        assert_eq!(base.indexes().2.count_exact(&42u64), 10);
        for id in 0..10u64 {
          assert_eq!(base.get(&id).map(|r| r.id), Some(id));
        }
      }
      assert!(
        panics_observed >= 4,
        "expected panics across primary and COW bucket clone sites"
      );

      drop(base);
      assert_eq!(
        dropped.load(Ordering::SeqCst),
        created.load(Ordering::SeqCst)
      );
    }};
  }

  check!(SyncTrackedTable);
  check!(UnsyncTrackedTable);
}

#[test]
fn deep_prefix_chain_stack_safety() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let depth: usize = if cfg!(miri) { 128 } else { 1_200 };
      let mut tx = <$table_ty>::new().txn();
      for len in 1..=depth {
        let key = alloc::vec![b'a'; len];
        tx.insert(entry_row(&key, b"deep", len as u64)).unwrap();
      }
      let snap = tx.commit();
      assert_eq!(snap.len(), depth);
      assert_eq!(snap.indexes().0.len(), depth);
      assert_eq!(snap.indexes().1.count_exact(b"deep".as_slice()), depth);

      // Exact lookups at shallow, middle, and deepest levels.
      let mid = depth / 2;
      assert_eq!(snap.get(alloc::vec![b'a'; 1].as_slice()).map(|r| r.val), Some(1));
      assert_eq!(
        snap.get(alloc::vec![b'a'; mid].as_slice()).map(|r| r.val),
        Some(mid as u64)
      );
      assert_eq!(
        snap.get(alloc::vec![b'a'; depth].as_slice()).map(|r| r.val),
        Some(depth as u64)
      );

      // Longest-prefix query extending beyond the deepest stored key.
      let beyond = alloc::vec![b'a'; depth + 16];
      assert_eq!(snap.longest_prefix(beyond.as_slice()).map(|r| r.val), Some(depth as u64));

      // Prefix iteration starting halfway down the chain.
      let half_pref = alloc::vec![b'a'; mid];
      assert_eq!(snap.iter_prefix(half_pref.as_slice()).count(), depth - mid + 1);

      // Delete every even-length key and drop both snapshots without stack overflow.
      let mut dtx = snap.txn();
      for len in (2..=depth).step_by(2) {
        let key = alloc::vec![b'a'; len];
        assert!(dtx.remove(key.as_slice()).is_some());
      }
      let after = dtx.commit();
      assert_eq!(after.len(), depth - (depth / 2));
      drop(after);
      drop(snap);
    }};
  }

  check!(SyncEntryTable);
  check!(UnsyncEntryTable);
}

#[test]
fn zero_sized_rows_and_key_components() {
  // 1. Zero-sized Row type across Table, all 3 indexes, and Bucket (sync & unsync).
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct ZstRow;
  impl CheapClone for ZstRow {}

  assert_eq!(core::mem::size_of::<ZstRow>(), 0);

  struct ZstPk;
  impl PrimaryKey<ZstRow> for ZstPk {
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(_row: &ZstRow) -> Self::Ref<'_> {
      b"only".as_slice()
    }
  }

  struct ZstCode;
  impl KeyExtractor<ZstRow> for ZstCode {
    const NAME: &'static str = "zst.code";
    const ALLOW_MISSING: bool = false;
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(_row: &ZstRow) -> Option<Self::Ref<'_>> {
      Some(b"only".as_slice())
    }
  }

  struct ZstGroup;
  impl KeyExtractor<ZstRow> for ZstGroup {
    const NAME: &'static str = "zst.group";
    const ALLOW_MISSING: bool = false;
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(_row: &ZstRow) -> Option<Self::Ref<'_>> {
      Some(b"grp".as_slice())
    }
  }

  struct ZstTags;
  impl MultiKeyExtractor<ZstRow> for ZstTags {
    const NAME: &'static str = "zst.tags";
    const ALLOW_MISSING: bool = false;
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    type Iter<'a> = core::array::IntoIter<&'a [u8], 2>;

    fn extract(_row: &ZstRow) -> Self::Iter<'_> {
      [b"t1".as_slice(), b"t2".as_slice()].into_iter()
    }
  }

  type SyncZstRowIdx = (
    UniqueIndex<ZstRow, ZstCode>,
    SecondaryIndex<ZstRow, ZstGroup>,
    MultiIndex<ZstRow, ZstTags>,
  );
  type UnsyncZstRowIdx = (
    unsync::UniqueIndex<ZstRow, ZstCode>,
    unsync::SecondaryIndex<ZstRow, ZstGroup>,
    unsync::MultiIndex<ZstRow, ZstTags>,
  );

  macro_rules! check_zst_row {
    ($table_ty:ty, $bucket_ty:ty) => {{
      let mut tx = <$table_ty>::new().txn();
      assert!(tx.insert(ZstRow).unwrap().is_none());
      assert_eq!(tx.insert(ZstRow).unwrap(), Some(ZstRow));
      let snap = tx.commit();
      assert_eq!(snap.len(), 1);
      assert_eq!(snap.get(b"only".as_slice()), Some(&ZstRow));
      assert_eq!(snap.first(), Some(&ZstRow));
      assert_eq!(snap.last(), Some(&ZstRow));
      assert_eq!(snap.iter().count(), 1);
      assert_eq!(snap.indexes().0.get(b"only".as_slice()), Some(&ZstRow));
      assert_eq!(snap.indexes().1.count_exact(b"grp".as_slice()), 1);
      assert_eq!(snap.indexes().2.count_exact(b"t1".as_slice()), 1);
      assert_eq!(snap.indexes().2.count_exact(b"t2".as_slice()), 1);

      let mut dtx = snap.txn();
      assert_eq!(dtx.clear(), 1);
      let empty = dtx.commit();
      assert!(empty.is_empty());

      let b = <$bucket_ty>::single(ZstRow);
      assert_eq!(b.len(), 1);
      assert_eq!(b.get::<ZstPk, _>(b"only".as_slice()), Some(&ZstRow));
      assert_eq!(b.iter().count(), 1);
      assert!(b.remove::<ZstPk, _>(b"only".as_slice()).is_none());
    }};
  }

  check_zst_row!(Table<ZstRow, ZstPk, SyncZstRowIdx>, Bucket<ZstRow>);
  check_zst_row!(
    unsync::Table<ZstRow, ZstPk, UnsyncZstRowIdx>,
    unsync::Bucket<ZstRow>
  );

  // 2. Zero-sized key components `[ZstComp]` of varying lengths 0..N across Table and all 3
  //    indexes (promoting SecondaryIndex and MultiIndex buckets past 64 into Tree tier).
  #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
  struct ZstComp;

  assert_eq!(core::mem::size_of::<ZstComp>(), 0);

  #[derive(Debug, Clone, PartialEq, Eq)]
  struct ZstKeyRow {
    key: Vec<ZstComp>,
    val: usize,
  }
  impl CheapClone for ZstKeyRow {}

  struct ZstCompPk;
  impl PrimaryKey<ZstKeyRow> for ZstCompPk {
    type Key = [ZstComp];
    type Ref<'a> = &'a [ZstComp];

    fn extract(row: &ZstKeyRow) -> Self::Ref<'_> {
      row.key.as_slice()
    }
  }

  struct ZstCompCode;
  impl KeyExtractor<ZstKeyRow> for ZstCompCode {
    const NAME: &'static str = "zst_comp.code";
    const ALLOW_MISSING: bool = false;
    type Key = [ZstComp];
    type Ref<'a> = &'a [ZstComp];

    fn extract(row: &ZstKeyRow) -> Option<Self::Ref<'_>> {
      Some(row.key.as_slice())
    }
  }

  struct ZstCompGroup;
  impl KeyExtractor<ZstKeyRow> for ZstCompGroup {
    const NAME: &'static str = "zst_comp.group";
    const ALLOW_MISSING: bool = false;
    type Key = [ZstComp];
    type Ref<'a> = &'a [ZstComp];

    fn extract(_row: &ZstKeyRow) -> Option<Self::Ref<'_>> {
      const GROUP: &[ZstComp] = &[ZstComp, ZstComp];
      Some(GROUP)
    }
  }

  struct ZstCompTags;
  impl MultiKeyExtractor<ZstKeyRow> for ZstCompTags {
    const NAME: &'static str = "zst_comp.tags";
    const ALLOW_MISSING: bool = false;
    type Key = [ZstComp];
    type Ref<'a> = &'a [ZstComp];
    type Iter<'a> = core::iter::Once<&'a [ZstComp]>;

    fn extract(_row: &ZstKeyRow) -> Self::Iter<'_> {
      const TAG: &[ZstComp] = &[ZstComp];
      core::iter::once(TAG)
    }
  }

  type SyncZstCompIdx = (
    UniqueIndex<ZstKeyRow, ZstCompCode>,
    SecondaryIndex<ZstKeyRow, ZstCompGroup>,
    MultiIndex<ZstKeyRow, ZstCompTags>,
  );
  type UnsyncZstCompIdx = (
    unsync::UniqueIndex<ZstKeyRow, ZstCompCode>,
    unsync::SecondaryIndex<ZstKeyRow, ZstCompGroup>,
    unsync::MultiIndex<ZstKeyRow, ZstCompTags>,
  );

  macro_rules! check_zst_comp {
    ($table_ty:ty) => {{
      let count = if cfg!(miri) { 70 } else { 96 };
      let mut tx = <$table_ty>::new().txn();
      for n in (0..count).rev() {
        tx.insert(ZstKeyRow {
          key: alloc::vec![ZstComp; n],
          val: n,
        })
        .unwrap();
      }
      let snap = tx.commit();
      assert_eq!(snap.len(), count);
      assert_eq!(snap.indexes().0.len(), count);
      assert_eq!(snap.indexes().1.count_exact([ZstComp, ZstComp].as_slice()), count);
      assert_eq!(snap.indexes().2.count_exact([ZstComp].as_slice()), count);

      for n in 0..count {
        let probe = alloc::vec![ZstComp; n];
        assert_eq!(snap.get(probe.as_slice()).map(|r| r.val), Some(n));
        assert_eq!(snap.indexes().0.get(probe.as_slice()).map(|r| r.val), Some(n));
      }
      let fwd: Vec<usize> = snap.iter().map(|r| r.val).collect();
      let want: Vec<usize> = (0..count).collect();
      assert_eq!(fwd, want);
      let mut rev: Vec<usize> = snap.iter_rev().map(|r| r.val).collect();
      rev.reverse();
      assert_eq!(rev, want);

      let mut dtx = snap.txn();
      assert_eq!(dtx.clear(), count);
      let empty = dtx.commit();
      assert!(empty.is_empty());
      assert!(empty.indexes().1.is_empty());
      assert!(empty.indexes().2.is_empty());
    }};
  }

  check_zst_comp!(Table<ZstKeyRow, ZstCompPk, SyncZstCompIdx>);
  check_zst_comp!(unsync::Table<ZstKeyRow, ZstCompPk, UnsyncZstCompIdx>);
}
