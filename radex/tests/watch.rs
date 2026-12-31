#![cfg(feature = "watch")]

extern crate alloc;

use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::{
  future::Future,
  pin::Pin,
  task::{Context, Poll, Waker},
};

use radex::{
  KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SchemaTable, SecondaryIndex,
  Table, TableTxn, UniqueIndex, Watch, WatchSet, Watched, unsync,
};

#[derive(Debug)]
struct Entry {
  id: String,
  code: String,
  group: String,
  tags: Vec<String>,
}

type EntryRow = Arc<Entry>;

struct EntryId;
impl PrimaryKey<EntryRow> for EntryId {
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &EntryRow) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct EntryCode;
impl KeyExtractor<EntryRow> for EntryCode {
  const NAME: &'static str = "entries.code";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &EntryRow) -> Option<Self::Ref<'_>> {
    (!row.code.is_empty()).then_some(row.code.as_str())
  }
}

struct EntryGroup;
impl KeyExtractor<EntryRow> for EntryGroup {
  const NAME: &'static str = "entries.group";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &EntryRow) -> Option<Self::Ref<'_>> {
    (!row.group.is_empty()).then_some(row.group.as_str())
  }
}

struct EntryTags;
impl MultiKeyExtractor<EntryRow> for EntryTags {
  const NAME: &'static str = "entries.tags";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
  fn extract(row: &EntryRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type EntryIdx = (
  UniqueIndex<EntryRow, EntryCode>,
  SecondaryIndex<EntryRow, EntryGroup>,
  MultiIndex<EntryRow, EntryTags>,
);

#[derive(Clone, Default)]
struct WatchSchema {
  entries: Table<EntryRow, EntryId, EntryIdx>,
  other: Table<EntryRow, EntryId>,
}

struct WatchSchemaTxn {
  entries: TableTxn<EntryRow, EntryId, EntryIdx>,
  other: TableTxn<EntryRow, EntryId>,
}

impl Schema for WatchSchema {
  type Txn = WatchSchemaTxn;

  fn begin(&self) -> Self::Txn {
    WatchSchemaTxn {
      entries: self.entries.begin_table(),
      other: self.other.begin_table(),
    }
  }

  fn commit(txn: Self::Txn) -> Self {
    Self {
      entries: Table::commit_table(txn.entries),
      other: Table::commit_table(txn.other),
    }
  }

  fn notify_changes_since(&self, old: &Self) {
    self.entries.notify_table_changes_since(&old.entries);
    self.other.notify_table_changes_since(&old.other);
  }
}

fn entry(id: &str, code: &str, group: &str, tags: &[&str]) -> EntryRow {
  Arc::new(Entry {
    id: id.into(),
    code: code.into(),
    group: group.into(),
    tags: tags.iter().map(|s| String::from(*s)).collect(),
  })
}

fn is_ready(fut: &mut (impl Future<Output = ()> + Unpin)) -> bool {
  let waker = Waker::noop();
  let mut cx = Context::from_waker(waker);
  matches!(Pin::new(fut).poll(&mut cx), Poll::Ready(()))
}

fn watch_fired(watch: Watch) -> bool {
  let mut fut = watch.changed();
  is_ready(&mut fut)
}

#[test]
fn watched_struct_accessors_and_combinators() {
  let db = unsync::Radex::<WatchSchema>::default();
  let snap = db.snapshot();

  let mut w = snap.entries.get_watch("k1");
  assert!(w.value().is_none());
  *w.value_mut() = None;
  let _wref: &Watch = w.watch();
  let mapped = w.map(|opt| opt.is_some());
  assert!(!*mapped.value());
  let (val, watch) = mapped.into_parts();
  assert!(!val);
  assert!(!watch_fired(watch));

  let w2 = Watched::new(42u32, snap.entries.watch("k1"));
  assert_eq!(w2.into_value(), 42);

  let mut ws = WatchSet::with_capacity(2);
  assert!(ws.is_empty());
  let count = ws.track(snap.entries.iter_prefix_watch("k")).count();
  assert_eq!(count, 0);
  let _ = snap.entries.get_watch("k2").track_in(&mut ws);
  assert_eq!(ws.len(), 2);
  assert!(!ws.is_empty());
}

#[test]
fn watch_fires_on_insert_update_delete_prefix_and_clear() {
  let db = unsync::Radex::<WatchSchema>::default();

  // 1. Insert fires watches armed on empty table and indexes.
  let snap0 = db.snapshot();
  let w_tbl_key = snap0.entries.watch("a-1");
  let w_tbl_prefix = snap0.entries.watch_prefix("a-");
  let w_tbl_all = snap0.entries.watch_all();
  let w_uniq = snap0.entries.indexes().0.watch("c-1");
  let w_uniq_all = snap0.entries.indexes().0.watch_all();
  let w_sec_exact = snap0
    .entries
    .indexes()
    .1
    .get_bucket_watch("g1")
    .into_watch();
  let w_sec_all = snap0.entries.indexes().1.watch_all();
  let w_multi_exact = snap0
    .entries
    .indexes()
    .2
    .get_bucket_watch("t1")
    .into_watch();
  let w_multi_prefix = snap0.entries.indexes().2.watch_prefix("t");
  let w_multi_all = snap0.entries.indexes().2.watch_all();

  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("a-1", "c-1", "g1", &["t1", "t2"]))
      .unwrap();
    tx.entries
      .insert(entry("b-1", "c-2", "g2", &["u1"]))
      .unwrap();
    tx.commit();
  }

  assert!(watch_fired(w_tbl_key));
  assert!(watch_fired(w_tbl_prefix));
  assert!(watch_fired(w_tbl_all));
  assert!(watch_fired(w_uniq));
  assert!(watch_fired(w_uniq_all));
  assert!(watch_fired(w_sec_exact));
  assert!(watch_fired(w_sec_all));
  assert!(watch_fired(w_multi_exact));
  assert!(watch_fired(w_multi_prefix));
  assert!(watch_fired(w_multi_all));

  // 2. Update fires watches on modified key/group/tag, NOT on disjoint branch.
  let snap1 = db.snapshot();
  let w_a1 = snap1.entries.watch("a-1");
  let w_b1 = snap1.entries.watch("b-1");
  let w_sec_g1 = snap1
    .entries
    .indexes()
    .1
    .iter_exact_watch("g1")
    .into_watch();
  let w_multi_t2 = snap1
    .entries
    .indexes()
    .2
    .iter_exact_watch("t2")
    .into_watch();
  let w_multi_u1 = snap1
    .entries
    .indexes()
    .2
    .iter_exact_watch("u1")
    .into_watch();

  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("a-1", "c-1", "g3", &["t1"]))
      .unwrap();
    tx.commit();
  }

  assert!(watch_fired(w_a1));
  assert!(!watch_fired(w_b1));
  assert!(watch_fired(w_sec_g1));
  assert!(watch_fired(w_multi_t2));
  assert!(!watch_fired(w_multi_u1));

  // 3. Delete (`remove`) fires watches on deleted entry & its secondary/multi keys.
  let snap2 = db.snapshot();
  let w_del_pk = snap2.entries.watch("a-1");
  let w_del_code = snap2.entries.indexes().0.get_watch("c-1").into_watch();
  let w_del_tag = snap2
    .entries
    .indexes()
    .2
    .iter_prefix_watch("t")
    .into_watch();
  {
    let mut tx = db.write();
    assert!(tx.entries.remove("a-1").is_some());
    tx.commit();
  }
  assert!(watch_fired(w_del_pk));
  assert!(watch_fired(w_del_code));
  assert!(watch_fired(w_del_tag));

  // 4. `remove_prefix` and `clear` fire watches cleanly.
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("p-1", "cp1", "gp", &["tp1"]))
      .unwrap();
    tx.entries
      .insert(entry("p-2", "cp2", "gp", &["tp2"]))
      .unwrap();
    tx.entries
      .insert(entry("z-1", "cz1", "gz", &["tz1"]))
      .unwrap();
    tx.commit();
  }
  let snap3 = db.snapshot();
  let w_pref = snap3.entries.watch_prefix("p-");
  let w_other_key = snap3.entries.watch("b-1");
  {
    let mut tx = db.write();
    assert_eq!(tx.entries.remove_prefix("p-"), 2);
    tx.commit();
  }
  assert!(watch_fired(w_pref));
  assert!(!watch_fired(w_other_key));

  let snap4 = db.snapshot();
  let w_clear = snap4.entries.watch_all();
  let w_clear_code = snap4.entries.indexes().0.watch("c-2");
  {
    let mut tx = db.write();
    assert_eq!(tx.entries.clear(), 2);
    tx.commit();
  }
  assert!(watch_fired(w_clear));
  assert!(watch_fired(w_clear_code));
}

#[test]
fn no_spurious_notification_on_abort_failed_insert_detached_or_unrelated_table() {
  let db = unsync::Radex::<WatchSchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("a-1", "c-1", "g1", &["t1"]))
      .unwrap();
    tx.other.insert(entry("o-1", "co-1", "", &[])).unwrap();
    tx.commit();
  }

  let snap = db.snapshot();
  let w_entries_all = snap.entries.watch_all();
  let w_other_all = snap.other.watch_all();
  let w_entries_key = snap.entries.watch("a-1");

  // 1. Aborted write transaction fires zero watches.
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("a-2", "c-2", "g1", &["t1"]))
      .unwrap();
    tx.other.insert(entry("o-2", "co-2", "", &[])).unwrap();
    tx.abort();
  }
  assert!(!watch_fired(snap.entries.watch_all()));
  assert!(!watch_fired(snap.other.watch_all()));

  // 2. Detached snapshot mutation (go-memdb TestWatchUpdate) never fires watches on live DB.
  {
    let mut detached_tx = snap.entries.txn();
    detached_tx.remove("a-1");
    let _detached_next = detached_tx.commit();
  }
  assert!(!watch_fired(snap.entries.watch("a-1")));

  // 3. Failed Phase-1 insert on Clean table followed by commit fires zero watches.
  {
    let mut tx = db.write();
    let err = tx
      .entries
      .insert(entry("a-dup", "c-1", "g1", &["t1"]))
      .unwrap_err();
    assert!(err.kind().is_unique_violation());
    assert!(!tx.entries.is_dirty());
    tx.commit();
  }
  assert!(!watch_fired(snap.entries.watch_all()));

  // 4. Mutating `other` table fires `other` watches, NOT `entries` watches.
  {
    let mut tx = db.write();
    tx.other.insert(entry("o-2", "co-2", "", &[])).unwrap();
    tx.commit();
  }
  assert!(watch_fired(w_other_all));
  assert!(!watch_fired(w_entries_all));
  assert!(!watch_fired(w_entries_key));
}

#[test]
fn watch_armed_after_mutation_published_resolves_immediately() {
  let db = unsync::Radex::<WatchSchema>::default();
  let snap0 = db.snapshot();

  {
    let mut tx = db.write();
    tx.entries.insert(entry("k1", "c1", "g1", &["t1"])).unwrap();
    tx.commit();
  }

  // Arming a watch on the superseded snapshot `snap0` AFTER publication must resolve immediately.
  let late_watch = snap0.entries.watch("k1");
  assert!(watch_fired(late_watch));

  let late_idx_watch = snap0.entries.indexes().0.watch("c1");
  assert!(watch_fired(late_idx_watch));
}

#[test]
fn unsync_table_forwards_notifications_to_watch_capable_indexes() {
  #[derive(Clone, Default)]
  struct MixedSchema {
    entries: unsync::Table<EntryRow, EntryId, UniqueIndex<EntryRow, EntryCode>>,
  }

  struct MixedSchemaTxn {
    entries: unsync::TableTxn<EntryRow, EntryId, UniqueIndex<EntryRow, EntryCode>>,
  }

  impl Schema for MixedSchema {
    type Txn = MixedSchemaTxn;

    fn begin(&self) -> Self::Txn {
      MixedSchemaTxn {
        entries: self.entries.begin_table(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        entries: unsync::Table::commit_table(txn.entries),
      }
    }

    fn notify_changes_since(&self, old: &Self) {
      self.entries.notify_table_changes_since(&old.entries);
    }
  }

  let db = unsync::Radex::<MixedSchema>::default();
  let snap0 = db.snapshot();
  let w_code = snap0.entries.indexes().watch("c-1");
  assert!(!watch_fired(snap0.entries.indexes().watch("c-1")));

  {
    let mut tx = db.write();
    tx.entries.insert(entry("e-1", "c-1", "g1", &[])).unwrap();
    tx.commit();
  }

  assert!(watch_fired(w_code));

  // Overlapping unsync writers: w1 inserts a row and commits, a reader arms a watch on the new
  // snapshot, then stale w2 attempts to commit. Under optimistic generation checking, w2 panics
  // before modifying state, keeping snap1 and its watch slot intact until a fresh writer commits.
  let db2 = unsync::Radex::<MixedSchema>::default();
  let mut w1 = db2.write();
  let w2 = db2.write();
  w1.entries.insert(entry("e-1", "c-1", "g1", &[])).unwrap();
  w1.commit();

  let snap1 = db2.snapshot();
  let w_live = snap1.entries.indexes().watch("c-1");
  assert!(!watch_fired(snap1.entries.indexes().watch("c-1")));

  let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    w2.commit();
  }));
  assert!(stale.is_err(), "stale overlapping unsync commit must panic");
  assert_eq!(db2.snapshot().entries.len(), 1);
  assert!(!watch_fired(snap1.entries.indexes().watch("c-1")));

  // A fresh transaction mutating "e-1" fires the watch armed on snap1.
  {
    let mut w3 = db2.write();
    assert!(w3.entries.remove("e-1").is_some());
    w3.commit();
  }
  assert!(watch_fired(w_live));
}

#[test]
fn overlapping_unsync_two_clear_empty_table_watch_does_not_strand() {
  // Exact two-clear regression test (runs under both `std`+`watch` and `alloc`+`watch`):
  // open two writers on a non-empty watch-capable table, clear in both, commit A, arm watches on
  // A's empty snapshot, reject stale commit B before modifying state, then verify a fresh insert
  // fires A's empty-table watches.
  let db = unsync::Radex::<WatchSchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("e-1", "c-1", "g1", &["t1"]))
      .unwrap();
    tx.commit();
  }

  let mut w_a = db.write();
  let mut w_b = db.write();
  let mut w_abort = db.write();
  assert_eq!(w_a.entries.clear(), 1);
  assert_eq!(w_b.entries.clear(), 1);
  assert_eq!(w_abort.entries.clear(), 1);

  w_a.commit();

  // Aborting an overlapping writer remains valid and leaves state/watches untouched.
  w_abort.abort();

  let empty_snap = db.snapshot();
  assert!(empty_snap.entries.is_empty());
  let w_tbl_key = empty_snap.entries.watch("e-2");
  let w_tbl_all = empty_snap.entries.watch_all();
  let w_uniq = empty_snap.entries.indexes().0.watch("c-2");
  let w_sec = empty_snap.entries.indexes().1.watch_all();
  let w_multi = empty_snap.entries.indexes().2.watch_all();
  assert!(!watch_fired(empty_snap.entries.watch_all()));

  // Stale writer B must be rejected before publishing a distinct empty watch slot.
  let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    w_b.commit();
  }));
  assert!(stale.is_err(), "stale second clear commit must be rejected");
  assert!(db.snapshot().entries.is_empty());
  assert!(!watch_fired(empty_snap.entries.watch_all()));

  // Next insertion on a fresh transaction must fire every watch armed on A's empty snapshot.
  {
    let mut w_c = db.write();
    w_c
      .entries
      .insert(entry("e-2", "c-2", "g2", &["t2"]))
      .unwrap();
    w_c.commit();
  }
  assert!(watch_fired(w_tbl_key));
  assert!(watch_fired(w_tbl_all));
  assert!(watch_fired(w_uniq));
  assert!(watch_fired(w_sec));
  assert!(watch_fired(w_multi));
}

#[test]
fn commit_panic_in_notify_still_runs_deferred_and_releases_locks() {
  use alloc::sync::Weak;
  use core::cell::RefCell;

  #[derive(Clone)]
  struct PanickingNotifySchema {
    entries: Table<EntryRow, EntryId>,
    generation: Arc<()>,
  }

  impl Default for PanickingNotifySchema {
    fn default() -> Self {
      Self {
        entries: Table::new(),
        generation: Arc::new(()),
      }
    }
  }

  struct PanickingNotifyTxn {
    entries: TableTxn<EntryRow, EntryId>,
  }

  impl Schema for PanickingNotifySchema {
    type Txn = PanickingNotifyTxn;

    fn begin(&self) -> Self::Txn {
      PanickingNotifyTxn {
        entries: self.entries.begin_table(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        entries: Table::commit_table(txn.entries),
        generation: Arc::new(()),
      }
    }

    fn notify_changes_since(&self, _old: &Self) {
      panic!("notify-boom");
    }
  }

  let db = unsync::Radex::<PanickingNotifySchema>::default();
  let old_gen: Weak<()> = Arc::downgrade(&db.snapshot().generation);
  let log = RefCell::new(String::new());
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    tx.entries.insert(entry("e1", "c1", "g1", &[])).unwrap();
    tx.defer(|| {
      assert_eq!(db.snapshot().entries.len(), 1);
      assert!(
        old_gen.upgrade().is_none(),
        "old snapshot must be dropped before deferred callbacks run"
      );
      log.borrow_mut().push('b');
    });
    tx.defer(|| log.borrow_mut().push('a'));
    tx.commit();
  }));
  let payload = res.unwrap_err();
  assert_eq!(payload.downcast_ref::<&str>(), Some(&"notify-boom"));
  assert_eq!(*log.borrow(), "ab");
  assert_eq!(db.snapshot().entries.len(), 1);

  #[cfg(feature = "std")]
  {
    use std::sync::Mutex;

    let sdb = radex::sync::Radex::<PanickingNotifySchema>::default();
    let sold_gen = Arc::clone(&sdb.read().generation);
    let slog = Mutex::new(String::new());
    let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = sdb.write();
      tx.entries.insert(entry("e1", "c1", "g1", &[])).unwrap();
      tx.defer(|| {
        assert_eq!(sdb.read().entries.len(), 1);
        assert!(
          !Arc::ptr_eq(&sdb.read().generation, &sold_gen),
          "published sync snapshot must replace the old generation before deferred callbacks run"
        );
        // Writer lock must already be released before deferred callbacks execute.
        sdb.write().abort();
        slog.lock().unwrap().push('b');
      });
      tx.defer(|| {
        slog.lock().unwrap().push('a');
        panic!("defer-secondary-boom");
      });
      tx.commit();
    }));
    let spayload = sres.unwrap_err();
    assert_eq!(spayload.downcast_ref::<&str>(), Some(&"notify-boom"));
    assert_eq!(*slog.lock().unwrap(), "ab");
    assert_eq!(sdb.read().entries.len(), 1);
    // Writer lock must remain usable without deadlock after panic.
    let mut next_tx = sdb.write();
    next_tx
      .entries
      .insert(entry("e2", "c2", "g1", &[]))
      .unwrap();
    next_tx.abort();
  }
}

#[test]
fn watch_set_fan_in_sweep_and_collections() {
  // Mirrors go-memdb/watch_test.go TestWatch: sweep set sizes and firing slots.
  let db = unsync::Radex::<WatchSchema>::default();
  {
    let mut tx = db.write();
    for i in 0..16u32 {
      let id = format!("k-{i:02}");
      let code = format!("c-{i:02}");
      tx.entries.insert(entry(&id, &code, "g", &[])).unwrap();
    }
    tx.commit();
  }

  // Empty WatchSet::changed() stays Pending.
  let mut empty_fut = WatchSet::new().changed();
  assert!(!is_ready(&mut empty_fut));

  for size in [1usize, 2, 5, 16] {
    // No-fire case: all watches remain pending.
    let snap = db.snapshot();
    let ws: WatchSet = (0..size)
      .map(|i| snap.entries.watch(&format!("k-{i:02}")))
      .collect();
    assert_eq!(ws.len(), size);
    let mut fut = ws.changed();
    assert!(!is_ready(&mut fut));

    // Fire each individual slot 0..size and verify WatchSet wakes.
    for fire_slot in 0..size {
      let snap = db.snapshot();
      let mut ws = WatchSet::new();
      ws.extend((0..size).map(|i| snap.entries.watch(&format!("k-{i:02}"))));
      let mut fut = ws.changed();
      assert!(!is_ready(&mut fut));

      let target_id = format!("k-{fire_slot:02}");
      let target_code = format!("c-{fire_slot:02}");
      {
        let mut tx = db.write();
        tx.entries
          .insert(entry(&target_id, &target_code, "updated", &[]))
          .unwrap();
        tx.commit();
      }
      assert!(
        is_ready(&mut fut),
        "WatchSet(size={size}) failed to wake when slot {fire_slot} fired"
      );
    }
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_watch_set_block_wait_and_timeout() {
  use core::time::Duration;
  use std::thread;

  // Empty set: block_wait returns immediately; block_wait_timeout returns false.
  WatchSet::new().block_wait();
  assert!(!WatchSet::new().block_wait_timeout(Duration::ZERO));

  let db = Arc::new(radex::sync::Radex::<WatchSchema>::default());
  {
    let mut tx = db.write();
    tx.entries.insert(entry("k1", "c1", "g1", &[])).unwrap();
    tx.entries.insert(entry("k2", "c2", "g2", &[])).unwrap();
    tx.commit();
  }

  // Single watch timeout = false before write; true after write.
  let snap = db.snapshot();
  assert!(!WatchSet::from(snap.entries.watch("k1")).block_wait_timeout(Duration::ZERO));

  // Multi-watch set timeout = false before write, then wakes via background writer thread.
  let mut ws_timeout = WatchSet::new();
  ws_timeout.push(snap.entries.watch("k1"));
  ws_timeout.push(snap.entries.watch("k2"));
  assert!(!ws_timeout.block_wait_timeout(Duration::ZERO));

  let mut ws_block = WatchSet::new();
  ws_block.push(snap.entries.watch("k1"));
  ws_block.push(snap.entries.watch("k2"));
  let mut ws_block_timeout = WatchSet::new();
  ws_block_timeout.push(snap.entries.watch("k1"));
  ws_block_timeout.push(snap.entries.watch("k2"));

  let writer_db = Arc::clone(&db);
  let handle = thread::spawn(move || {
    let mut tx = writer_db.write();
    tx.entries
      .insert(entry("k2", "c2", "g2-updated", &[]))
      .unwrap();
    tx.commit();
  });

  ws_block.block_wait();
  assert!(ws_block_timeout.block_wait_timeout(Duration::from_secs(5)));
  handle.join().unwrap();
}

#[cfg(all(feature = "std", feature = "tokio"))]
#[test]
fn watch_set_tokio_changed_and_changed_timeout() {
  use core::time::Duration;

  let rt = tokio::runtime::Builder::new_current_thread()
    .enable_time()
    .build()
    .unwrap();

  rt.block_on(async {
    let db = Arc::new(radex::sync::Radex::<WatchSchema>::default());
    let snap = db.snapshot();

    // Timeout on quiet WatchSet returns Err(Elapsed).
    let mut quiet = WatchSet::new();
    quiet.push(snap.entries.watch("k1"));
    quiet.push(snap.other.watch_all());
    assert!(
      quiet
        .changed_timeout::<radex::TokioRuntime>(Duration::from_millis(10))
        .await
        .is_err()
    );

    // Timeout on empty WatchSet also returns Err(Elapsed).
    assert!(
      WatchSet::new()
        .changed_timeout::<radex::TokioRuntime>(Duration::from_millis(5))
        .await
        .is_err()
    );

    // Wakes cleanly when background task commits.
    let mut active = WatchSet::new();
    active.push(snap.entries.watch("k1"));
    active.push(snap.other.watch("o1"));

    let writer_db = Arc::clone(&db);
    let task = tokio::spawn(async move {
      tokio::time::sleep(Duration::from_millis(10)).await;
      let mut tx = writer_db.write();
      tx.other.insert(entry("o1", "co1", "", &[])).unwrap();
      tx.commit();
    });

    active
      .changed_timeout::<radex::TokioRuntime>(Duration::from_secs(5))
      .await
      .expect("WatchSet should resolve before timeout");
    task.await.unwrap();
  });
}

#[cfg(feature = "std")]
#[test]
fn sync_watch_empty_epoch_preserved_after_same_txn_bulk_deletions() {
  for mode in [
    "clear",
    "remove_prefix",
    "remove_prefix_then_remove",
    "remove_where_all",
    "remove_where_ops",
    "remove_where_ops_then_remove",
  ] {
    let db = radex::sync::Radex::<WatchSchema>::default();
    let snap0 = db.snapshot();
    let mut entries_fut = snap0.entries.watch_all().changed();
    let mut other_fut = snap0.other.watch_all().changed();
    assert!(!is_ready(&mut entries_fut));
    assert!(!is_ready(&mut other_fut));

    // Insert and bulk-delete back to empty within one transaction: net None -> None must neither
    // spuriously fire the empty watch nor break its empty epoch.
    {
      let mut tx = db.write();
      tx.entries
        .insert(entry("p/1", "c1", "g1", &["t1"]))
        .unwrap();
      tx.other.insert(entry("p/1", "c1", "", &[])).unwrap();
      match mode {
        "clear" => {
          assert_eq!(tx.entries.clear(), 1);
          assert_eq!(tx.other.clear(), 1);
        }
        "remove_prefix" => {
          assert_eq!(tx.entries.remove_prefix("p/"), 1);
          assert_eq!(tx.other.remove_prefix("p/"), 1);
        }
        "remove_prefix_then_remove" => {
          tx.entries
            .insert(entry("q/1", "c2", "g2", &["t2"]))
            .unwrap();
          tx.other.insert(entry("q/1", "c2", "", &[])).unwrap();
          assert_eq!(tx.entries.remove_prefix("p/"), 1);
          assert_eq!(tx.other.remove_prefix("p/"), 1);
          assert!(tx.entries.remove("q/1").is_some());
          assert!(tx.other.remove("q/1").is_some());
        }
        "remove_where_all" => {
          assert_eq!(tx.entries.remove_where(|_| true), 1);
          assert_eq!(tx.other.remove_where(|_| true), 1);
        }
        "remove_where_ops" => {
          tx.entries
            .insert(entry("p/2", "c2", "g1", &["t2"]))
            .unwrap();
          tx.other.insert(entry("p/2", "c2", "", &[])).unwrap();
          assert_eq!(tx.entries.remove_where(|e| e.id == "p/1"), 1);
          assert_eq!(tx.entries.remove_where(|e| e.id == "p/2"), 1);
          assert_eq!(tx.other.remove_where(|e| e.id == "p/1"), 1);
          assert_eq!(tx.other.remove_where(|e| e.id == "p/2"), 1);
        }
        "remove_where_ops_then_remove" => {
          tx.entries
            .insert(entry("q/1", "c2", "g2", &["t2"]))
            .unwrap();
          tx.other.insert(entry("q/1", "c2", "", &[])).unwrap();
          assert_eq!(tx.entries.remove_where(|e| e.id == "p/1"), 1);
          assert_eq!(tx.other.remove_where(|e| e.id == "p/1"), 1);
          assert!(tx.entries.remove("q/1").is_some());
          assert!(tx.other.remove("q/1").is_some());
        }
        _ => unreachable!(),
      }
      tx.commit();
    }
    assert!(
      !is_ready(&mut entries_fut),
      "net-empty indexed bulk delete ({mode}) must not spuriously fire empty watch"
    );
    assert!(
      !is_ready(&mut other_fut),
      "net-empty index-free bulk delete ({mode}) must not spuriously fire empty watch"
    );

    // A later insert from empty must still wake both empty-epoch watches.
    {
      let mut tx = db.write();
      tx.entries
        .insert(entry("z/1", "cz", "gz", &["tz"]))
        .unwrap();
      tx.other.insert(entry("z/1", "cz", "", &[])).unwrap();
      tx.commit();
    }
    assert!(
      is_ready(&mut entries_fut),
      "indexed empty watch must still wake after net-empty bulk delete ({mode})"
    );
    assert!(
      is_ready(&mut other_fut),
      "index-free empty watch must still wake after net-empty bulk delete ({mode})"
    );
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_watch_index_empty_epoch_preserved_after_net_empty_commit() {
  for mode in [
    "remove",
    "clear",
    "remove_prefix",
    "remove_where_all",
    "remove_where_ops",
  ] {
    let db = radex::sync::Radex::<WatchSchema>::default();
    let snap0 = db.snapshot();
    let mut tbl_all = snap0.entries.watch_all().changed();
    let mut uniq_exact = snap0.entries.indexes().0.watch("cz").changed();
    let mut uniq_all = snap0.entries.indexes().0.watch_all().changed();
    let mut sec_exact = snap0
      .entries
      .indexes()
      .1
      .get_bucket_watch("gz")
      .into_watch()
      .changed();
    let mut sec_all = snap0.entries.indexes().1.watch_all().changed();
    let mut multi_exact = snap0
      .entries
      .indexes()
      .2
      .get_bucket_watch("tz")
      .into_watch()
      .changed();
    let mut multi_prefix = snap0.entries.indexes().2.watch_prefix("t").changed();
    let mut multi_all = snap0.entries.indexes().2.watch_all().changed();

    // Insert and remove back to empty within one transaction on Arc-backed rows so every index
    // commits empty -> empty and preserves its empty watch epoch.
    {
      let mut tx = db.write();
      tx.entries
        .insert(entry("p/1", "c1", "g1", &["t1"]))
        .unwrap();
      match mode {
        "remove" => {
          assert!(tx.entries.remove("p/1").is_some());
        }
        "clear" => {
          assert_eq!(tx.entries.clear(), 1);
        }
        "remove_prefix" => {
          assert_eq!(tx.entries.remove_prefix("p/"), 1);
        }
        "remove_where_all" => {
          assert_eq!(tx.entries.remove_where(|_| true), 1);
        }
        "remove_where_ops" => {
          tx.entries
            .insert(entry("p/2", "c2", "g1", &["t2"]))
            .unwrap();
          assert_eq!(tx.entries.remove_where(|e| e.id == "p/1"), 1);
          assert_eq!(tx.entries.remove_where(|e| e.id == "p/2"), 1);
        }
        _ => unreachable!(),
      }
      tx.commit();
    }

    assert!(
      !is_ready(&mut tbl_all),
      "mode={mode}: tbl_all spuriously fired"
    );
    assert!(
      !is_ready(&mut uniq_exact),
      "mode={mode}: uniq_exact spuriously fired"
    );
    assert!(
      !is_ready(&mut uniq_all),
      "mode={mode}: uniq_all spuriously fired"
    );
    assert!(
      !is_ready(&mut sec_exact),
      "mode={mode}: sec_exact spuriously fired"
    );
    assert!(
      !is_ready(&mut sec_all),
      "mode={mode}: sec_all spuriously fired"
    );
    assert!(
      !is_ready(&mut multi_exact),
      "mode={mode}: multi_exact spuriously fired"
    );
    assert!(
      !is_ready(&mut multi_prefix),
      "mode={mode}: multi_prefix spuriously fired"
    );
    assert!(
      !is_ready(&mut multi_all),
      "mode={mode}: multi_all spuriously fired"
    );

    // Next insertion must wake every watch armed on the initially empty indexes.
    {
      let mut tx = db.write();
      tx.entries
        .insert(entry("z/1", "cz", "gz", &["tz"]))
        .unwrap();
      tx.commit();
    }

    assert!(is_ready(&mut tbl_all), "mode={mode}: tbl_all stranded");
    assert!(
      is_ready(&mut uniq_exact),
      "mode={mode}: uniq_exact stranded"
    );
    assert!(is_ready(&mut uniq_all), "mode={mode}: uniq_all stranded");
    assert!(is_ready(&mut sec_exact), "mode={mode}: sec_exact stranded");
    assert!(is_ready(&mut sec_all), "mode={mode}: sec_all stranded");
    assert!(
      is_ready(&mut multi_exact),
      "mode={mode}: multi_exact stranded"
    );
    assert!(
      is_ready(&mut multi_prefix),
      "mode={mode}: multi_prefix stranded"
    );
    assert!(is_ready(&mut multi_all), "mode={mode}: multi_all stranded");
  }

  // Secondary and multi indexes starting empty on a non-empty table also preserve their empty
  // epoch across net-empty index mutations.
  let db = radex::sync::Radex::<WatchSchema>::default();
  {
    let mut tx = db.write();
    tx.entries.insert(entry("keep/1", "ck", "", &[])).unwrap();
    tx.commit();
  }
  let snap = db.snapshot();
  let mut sec_all = snap.entries.indexes().1.watch_all().changed();
  let mut multi_all = snap.entries.indexes().2.watch_all().changed();
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("tmp/1", "ct", "g1", &["t1"]))
      .unwrap();
    assert!(tx.entries.remove("tmp/1").is_some());
    tx.commit();
  }
  assert!(!is_ready(&mut sec_all));
  assert!(!is_ready(&mut multi_all));
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("z/1", "cz", "g1", &["t1"]))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut sec_all));
  assert!(is_ready(&mut multi_all));
}

#[test]
fn notify_fanout_notifies_later_tables_and_indexes_after_first_hook_panics() {
  use radex::{Error, TableIndex};

  #[derive(Clone, Default)]
  struct PanickingNotifyIndex;

  impl TableIndex<EntryRow, EntryId> for PanickingNotifyIndex {
    type Txn = ();

    fn begin(&self) -> Self::Txn {}

    fn validate_insert(_txn: &Self::Txn, _pk: &[char], _row: &EntryRow) -> Result<(), Error> {
      Ok(())
    }

    fn validate_update(
      _txn: &Self::Txn,
      _pk: &[char],
      _old: &EntryRow,
      _new: &EntryRow,
    ) -> Result<(), Error> {
      Ok(())
    }

    fn apply_insert(_txn: &mut Self::Txn, _pk: &[char], _row: &EntryRow) {}

    fn apply_update(_txn: &mut Self::Txn, _pk: &[char], _old: &EntryRow, _new: &EntryRow) {}

    fn remove(_txn: &mut Self::Txn, _pk: &[char], _old: &EntryRow) {}

    fn commit(_txn: Self::Txn) -> Self {
      Self
    }

    fn notify_changes_since(&self, _old: &Self) {
      panic!("index-notify-boom");
    }
  }

  // 1. Tuple TableIndex fan-out: index 0 panics, index 1 (UniqueIndex) still fires its watch!
  type FanoutIdx = (PanickingNotifyIndex, UniqueIndex<EntryRow, EntryCode>);
  let tbl = Table::<EntryRow, EntryId, FanoutIdx>::new();
  let mut w_primary = tbl.watch("a-1").changed();
  let mut w_code = tbl.indexes().1.watch("c-1").changed();
  assert!(!is_ready(&mut w_primary));
  assert!(!is_ready(&mut w_code));

  let next = {
    let mut tx = tbl.txn();
    tx.insert(entry("a-1", "c-1", "g1", &[])).unwrap();
    tx.commit()
  };
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    next.notify_changes_since(&tbl);
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"index-notify-boom")
  );
  assert!(
    is_ready(&mut w_primary),
    "primary watch must fire despite index notify panic"
  );
  assert!(
    is_ready(&mut w_code),
    "later tuple index watch must fire despite earlier index notify panic"
  );

  // 2. Derived Schema & Derived TableIndex fan-out on both sync and unsync Radex.
  #[cfg(feature = "derive")]
  {
    #[derive(Clone, Default)]
    struct PanickingTable;

    impl SchemaTable for PanickingTable {
      type Txn = ();

      fn begin_table(&self) -> Self::Txn {}

      fn commit_table(_txn: Self::Txn) -> Self {
        Self
      }

      fn notify_table_changes_since(&self, _old: &Self) {
        panic!("first-table-notify-boom");
      }
    }

    #[derive(Clone, Default, radex::TableIndex)]
    #[radex(row = EntryRow, pk = EntryId)]
    struct DerivedFanoutIdx {
      bad: PanickingNotifyIndex,
      code: UniqueIndex<EntryRow, EntryCode>,
    }

    #[derive(Clone, Default, radex::Schema)]
    struct SinglePanicSchema {
      first: PanickingTable,
      entries: Table<EntryRow, EntryId, UniqueIndex<EntryRow, EntryCode>>,
    }

    #[derive(Clone, Default, radex::Schema)]
    struct DerivedIdxOnlySchema {
      entries: Table<EntryRow, EntryId, DerivedFanoutIdx>,
    }

    // Unsync Radex (runs under both `std` and `no_std + alloc + watch + derive`):
    // 2a. First derived Schema table panics -> later table's primary + index watches still fire
    //     and deferred callbacks still run after watch notification.
    let udb_single = unsync::Radex::<SinglePanicSchema>::default();
    let usnap_s0 = udb_single.snapshot();
    let mut uw_s_tbl = usnap_s0.entries.watch("us-1").changed();
    let mut uw_s_idx = usnap_s0.entries.indexes().watch("usc-1").changed();
    let u_defer_saw = Arc::new(core::sync::atomic::AtomicBool::new(false));
    let u_defer_flag = Arc::clone(&u_defer_saw);
    let uw_check = usnap_s0.entries.indexes().watch("usc-1");
    let ures_s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = udb_single.write();
      tx.entries
        .insert(entry("us-1", "usc-1", "g1", &[]))
        .unwrap();
      tx.defer(move || {
        u_defer_flag.store(watch_fired(uw_check), core::sync::atomic::Ordering::SeqCst);
      });
      tx.commit();
    }));
    assert_eq!(
      ures_s.unwrap_err().downcast_ref::<&str>(),
      Some(&"first-table-notify-boom")
    );
    assert!(is_ready(&mut uw_s_tbl));
    assert!(is_ready(&mut uw_s_idx));
    assert!(u_defer_saw.load(core::sync::atomic::Ordering::SeqCst));

    // 2b. First derived TableIndex field panics -> later field's watch still fires on both `std`
    //     and `no_std + alloc + watch + derive`.
    let udb_idx = unsync::Radex::<DerivedIdxOnlySchema>::default();
    let usnap_i0 = udb_idx.snapshot();
    let mut uw_i_tbl = usnap_i0.entries.watch("ui-1").changed();
    let mut uw_i_idx = usnap_i0.entries.indexes().code.watch("uic-1").changed();
    let ures_i = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = udb_idx.write();
      tx.entries
        .insert(entry("ui-1", "uic-1", "g1", &[]))
        .unwrap();
      tx.commit();
    }));
    assert_eq!(
      ures_i.unwrap_err().downcast_ref::<&str>(),
      Some(&"index-notify-boom")
    );
    assert!(is_ready(&mut uw_i_tbl));
    assert!(is_ready(&mut uw_i_idx));

    // Multi-panic nested Schema + TableIndex fan-out requires `catch_unwind` (`std` feature).
    #[cfg(feature = "std")]
    {
      #[derive(Clone, Default, radex::Schema)]
      struct FanoutSchema {
        first: PanickingTable,
        entries: Table<EntryRow, EntryId, DerivedFanoutIdx>,
      }

      // Sync Radex: first table panics in notify, yet `entries` primary + `code` watches still fire
      // before deferred callbacks run!
      let sdb = radex::sync::Radex::<FanoutSchema>::default();
      let snap0 = sdb.snapshot();
      let mut w_tbl = snap0.entries.watch("s-1").changed();
      let mut w_idx = snap0.entries.indexes().code.watch("sc-1").changed();
      let deferred_saw_fired = std::sync::Arc::new(core::sync::atomic::AtomicBool::new(false));
      let deferred_flag = Arc::clone(&deferred_saw_fired);
      let w_check = snap0.entries.indexes().code.watch("sc-1");

      let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = sdb.write();
        tx.entries.insert(entry("s-1", "sc-1", "g1", &[])).unwrap();
        tx.defer(move || {
          deferred_flag.store(watch_fired(w_check), core::sync::atomic::Ordering::SeqCst);
        });
        tx.commit();
      }));
      assert_eq!(
        sres.unwrap_err().downcast_ref::<&str>(),
        Some(&"first-table-notify-boom")
      );
      assert!(is_ready(&mut w_tbl));
      assert!(is_ready(&mut w_idx));
      assert!(deferred_saw_fired.load(core::sync::atomic::Ordering::SeqCst));

      // Unsync Radex: same multi-panic fan-out guarantee under `std`.
      let udb = unsync::Radex::<FanoutSchema>::default();
      let usnap0 = udb.snapshot();
      let mut uw_tbl = usnap0.entries.watch("u-1").changed();
      let mut uw_idx = usnap0.entries.indexes().code.watch("uc-1").changed();
      let ures = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = udb.write();
        tx.entries.insert(entry("u-1", "uc-1", "g1", &[])).unwrap();
        tx.commit();
      }));
      assert_eq!(
        ures.unwrap_err().downcast_ref::<&str>(),
        Some(&"first-table-notify-boom")
      );
      assert!(is_ready(&mut uw_tbl));
      assert!(is_ready(&mut uw_idx));
    }
  }
}

#[test]
fn all_index_watch_entry_points_and_already_fired_watch_set() {
  let db = unsync::Radex::<WatchSchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("e-1", "p-1", "grp-a", &["tag-x"]))
      .unwrap();
    tx.entries
      .insert(entry("e-2", "q-1", "other", &["tag-y"]))
      .unwrap();
    tx.commit();
  }

  let snap = db.snapshot();
  let (uniq, sec, multi) = snap.entries.indexes();

  let watched_uniq_pfx = uniq.iter_prefix_watch("p-");
  assert_eq!(
    watched_uniq_pfx
      .value()
      .clone()
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["e-1"]
  );
  let mut f_uniq_pfx = watched_uniq_pfx.into_watch().changed();

  let mut f_sec_exact = sec.watch("grp-a").changed();
  let mut f_sec_pfx = sec.watch_prefix("grp-").changed();
  let watched_sec_pfx = sec.iter_prefix_watch("grp-");
  assert_eq!(watched_sec_pfx.value().clone().count(), 1);
  let mut f_sec_iter_pfx = watched_sec_pfx.into_watch().changed();

  let mut f_multi_exact = multi.watch("tag-x").changed();

  // Disjoint write must not fire any of the five watches.
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("e-3", "q-2", "other", &["tag-y"]))
      .unwrap();
    tx.commit();
  }
  assert!(!is_ready(&mut f_uniq_pfx));
  assert!(!is_ready(&mut f_sec_exact));
  assert!(!is_ready(&mut f_sec_pfx));
  assert!(!is_ready(&mut f_sec_iter_pfx));
  assert!(!is_ready(&mut f_multi_exact));

  // Matching write fires all five watches.
  {
    let mut tx = db.write();
    tx.entries
      .insert(entry("e-1", "p-1", "grp-b", &["tag-z"]))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut f_uniq_pfx));
  assert!(is_ready(&mut f_sec_exact));
  assert!(is_ready(&mut f_sec_pfx));
  assert!(is_ready(&mut f_sec_iter_pfx));
  assert!(is_ready(&mut f_multi_exact));

  // `WatchSet::changed()` resolves immediately when an already-fired watch sits at slot 0 or last.
  let fresh_snap = db.snapshot();
  let mut ws_first = WatchSet::new();
  ws_first.push(snap.entries.watch("e-1")); // already fired
  ws_first.push(fresh_snap.entries.watch("e-2"));
  assert!(is_ready(&mut ws_first.changed()));

  let mut ws_last = WatchSet::new();
  ws_last.push(fresh_snap.entries.watch("e-2"));
  ws_last.push(snap.entries.watch("e-1")); // already fired
  assert!(is_ready(&mut ws_last.changed()));
}

#[cfg(feature = "std")]
#[test]
fn watch_set_single_nonzero_and_max_duration_blocking_paths() {
  use core::time::Duration;
  use std::thread;

  let short = if cfg!(miri) {
    Duration::from_millis(2)
  } else {
    Duration::from_millis(15)
  };

  // Empty set with non-zero timeout sleeps briefly and returns `false`.
  assert!(!WatchSet::new().block_wait_timeout(short));

  let db = Arc::new(radex::sync::Radex::<WatchSchema>::default());
  {
    let mut tx = db.write();
    tx.entries.insert(entry("k1", "c1", "g1", &[])).unwrap();
    tx.entries.insert(entry("k2", "c2", "g2", &[])).unwrap();
    tx.commit();
  }

  let snap = db.snapshot();

  // Multi-watch set timing out with non-zero duration returns `false`.
  let mut quiet_multi = WatchSet::new();
  quiet_multi.push(snap.entries.watch("k1"));
  quiet_multi.push(snap.entries.watch("k2"));
  assert!(!quiet_multi.block_wait_timeout(short));

  // Single-watch `block_wait`, single-watch `block_wait_timeout`, and multi-watch `Duration::MAX`
  // (`deadline == None` branch) all wake when a background writer commits.
  let ws_single_block = WatchSet::from(snap.entries.watch("k1"));
  let ws_single_timeout = WatchSet::from(snap.entries.watch("k1"));
  let mut ws_max_timeout = WatchSet::new();
  ws_max_timeout.push(snap.entries.watch("k2"));
  ws_max_timeout.push(snap.entries.watch("k1"));

  let writer_db = Arc::clone(&db);
  let handle = thread::spawn(move || {
    let mut tx = writer_db.write();
    tx.entries
      .insert(entry("k1", "c1", "g1-updated", &[]))
      .unwrap();
    tx.commit();
  });

  ws_single_block.block_wait();
  assert!(ws_single_timeout.block_wait_timeout(Duration::from_secs(5)));
  assert!(ws_max_timeout.block_wait_timeout(Duration::MAX));
  handle.join().unwrap();

  // Already-fired single and multi watch sets return immediately.
  WatchSet::from(snap.entries.watch("k1")).block_wait();
  assert!(WatchSet::from(snap.entries.watch("k1")).block_wait_timeout(Duration::ZERO));
  let mut already_multi = WatchSet::new();
  already_multi.push(db.snapshot().entries.watch("k2"));
  already_multi.push(snap.entries.watch("k1"));
  assert!(already_multi.block_wait_timeout(Duration::ZERO));
}
