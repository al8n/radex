extern crate alloc;

use alloc::{rc::Rc, string::String, sync::Arc, vec::Vec};
use core::cell::RefCell;

use radex::{
  CheapClone, KeyExtractor, PrimaryKey, Schema, SchemaTable, SecondaryIndex, Table, unsync,
};
#[cfg(feature = "std")]
use radex::{MultiIndex, MultiKeyExtractor};

#[cfg(feature = "std")]
const fn deadlock_timeout() -> std::time::Duration {
  if cfg!(miri) {
    std::time::Duration::from_secs(600)
  } else {
    std::time::Duration::from_secs(60)
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Obj {
  id: String,
  tag: String,
  note: String,
}

type ObjArc = Arc<Obj>;

struct ObjArcId;
impl PrimaryKey<ObjArc> for ObjArcId {
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &ObjArc) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct ObjArcByTag;
impl KeyExtractor<ObjArc> for ObjArcByTag {
  const NAME: &'static str = "objs.tag";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &ObjArc) -> Option<Self::Ref<'_>> {
    (!row.tag.is_empty()).then_some(row.tag.as_str())
  }
}

#[derive(Clone, Default)]
struct MultiTableSchema {
  primary_tbl: Table<ObjArc, ObjArcId, SecondaryIndex<ObjArc, ObjArcByTag>>,
  audit_tbl: Table<ObjArc, ObjArcId>,
}

struct MultiTableTxn {
  primary_tbl: radex::TableTxn<ObjArc, ObjArcId, SecondaryIndex<ObjArc, ObjArcByTag>>,
  audit_tbl: radex::TableTxn<ObjArc, ObjArcId>,
}

impl Schema for MultiTableSchema {
  type Txn = MultiTableTxn;

  fn begin(&self) -> Self::Txn {
    MultiTableTxn {
      primary_tbl: self.primary_tbl.begin_table(),
      audit_tbl: self.audit_tbl.begin_table(),
    }
  }

  fn commit(txn: &mut Self::Txn) -> Self {
    Self {
      primary_tbl: Table::commit_table(&mut txn.primary_tbl),
      audit_tbl: Table::commit_table(&mut txn.audit_tbl),
    }
  }

  #[cfg(feature = "watch")]
  fn notify_changes_since(&self, old: &Self) {
    self
      .primary_tbl
      .notify_table_changes_since(&old.primary_tbl);
    self.audit_tbl.notify_table_changes_since(&old.audit_tbl);
  }
}

fn obj(id: &str, tag: &str, note: &str) -> ObjArc {
  Arc::new(Obj {
    id: id.into(),
    tag: tag.into(),
    note: note.into(),
  })
}

#[test]
fn snapshot_isolation_no_dirty_non_repeatable_or_phantom_reads() {
  // Port of go-memdb/isolation_test.go (dirty reads, non-repeatable reads, phantom reads).
  let db = unsync::Radex::<MultiTableSchema>::default();
  {
    let mut tx = db.write();
    tx.primary_tbl
      .insert(obj("object-one", "t1", "initial"))
      .unwrap();
    tx.primary_tbl
      .insert(obj("object-three", "t1", "initial"))
      .unwrap();
    tx.commit();
  }

  // 1. Dirty read prevention: uncommitted update & insert are invisible to existing & new snapshots.
  let snap_before = db.snapshot();
  {
    let mut tx = db.write();
    tx.primary_tbl
      .insert(obj("object-one", "t1", "nope"))
      .unwrap();
    tx.primary_tbl
      .insert(obj("object-two", "t1", "nope"))
      .unwrap();

    // Writer sees its own staged writes, while base() and snapshots see committed state.
    assert_eq!(tx.primary_tbl.get("object-one").unwrap().note, "nope");
    assert_eq!(
      tx.base().primary_tbl.get("object-one").unwrap().note,
      "initial"
    );
    assert_eq!(
      snap_before.primary_tbl.get("object-one").unwrap().note,
      "initial"
    );
    assert!(snap_before.primary_tbl.get("object-two").is_none());

    let snap_during = db.snapshot();
    assert_eq!(
      snap_during.primary_tbl.get("object-one").unwrap().note,
      "initial"
    );
    assert!(snap_during.primary_tbl.get("object-two").is_none());

    // 2. Non-repeatable read prevention after commit.
    tx.commit();
    assert_eq!(
      snap_before.primary_tbl.get("object-one").unwrap().note,
      "initial"
    );
    assert!(snap_before.primary_tbl.get("object-two").is_none());
    assert_eq!(
      snap_during.primary_tbl.get("object-one").unwrap().note,
      "initial"
    );
    assert!(snap_during.primary_tbl.get("object-two").is_none());
  }

  // 3. Phantom read prevention: iterator mid-scan on an older snapshot must not observe later
  //    inserts or deletes committed to the live DB.
  let mut iter = snap_before.primary_tbl.iter_prefix("object-");
  assert_eq!(iter.next().unwrap().id, "object-one");

  // Delete object-one and insert object-four on live DB while `iter` is paused mid-scan.
  {
    let mut tx = db.write();
    assert!(tx.primary_tbl.remove("object-one").is_some());
    tx.primary_tbl
      .insert(obj("object-four", "t1", "new"))
      .unwrap();
    tx.commit();
  }

  // Old iterator yields only object-three (never object-two or object-four).
  assert_eq!(iter.next().unwrap().id, "object-three");
  assert!(iter.next().is_none());

  // Re-scanning old snapshot still sees deleted object-one and object-three.
  let old_ids: Vec<&str> = snap_before
    .primary_tbl
    .iter_prefix("object-")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(old_ids, alloc::vec!["object-one", "object-three"]);
}

#[test]
fn multi_table_lazy_clean_commit_and_abort() {
  let db = unsync::Radex::<MultiTableSchema>::default();

  // Mutating only `primary_tbl` keeps `audit_tbl` clean.
  {
    let mut tx = db.write();
    assert!(!tx.primary_tbl.is_dirty());
    assert!(!tx.audit_tbl.is_dirty());
    tx.primary_tbl.insert(obj("p1", "tag", "v1")).unwrap();
    assert!(tx.primary_tbl.is_dirty());
    assert!(!tx.audit_tbl.is_dirty());
    tx.commit();
  }
  let snap1 = db.snapshot();
  assert_eq!(snap1.primary_tbl.len(), 1);
  assert_eq!(snap1.audit_tbl.len(), 0);

  // Explicit abort discards mutations across all tables.
  {
    let mut tx = db.write();
    tx.primary_tbl.insert(obj("p2", "tag", "v2")).unwrap();
    tx.audit_tbl.insert(obj("a1", "", "log")).unwrap();
    tx.abort();
  }
  assert_eq!(db.snapshot().primary_tbl.len(), 1);
  assert_eq!(db.snapshot().audit_tbl.len(), 0);

  // Implicit drop aborts cleanly.
  {
    let mut tx = db.write();
    tx.primary_tbl.remove("p1");
    tx.audit_tbl.insert(obj("a2", "", "log")).unwrap();
  }
  assert_eq!(db.snapshot().primary_tbl.len(), 1);
  assert_eq!(db.snapshot().audit_tbl.len(), 0);

  // Atomic multi-table commit publishes both tables together.
  {
    let mut tx = db.write();
    tx.primary_tbl.insert(obj("p2", "tag", "v2")).unwrap();
    tx.audit_tbl.insert(obj("a1", "", "log")).unwrap();
    tx.commit();
  }
  let snap2 = db.snapshot();
  assert_eq!(snap2.primary_tbl.len(), 2);
  assert_eq!(snap2.audit_tbl.len(), 1);
}

#[test]
fn unsync_txn_defer_lifo_abort_and_reentrant_access() {
  let db = unsync::Radex::<MultiTableSchema>::default();
  let log = RefCell::new(String::new());

  // Deferred callbacks run in LIFO order on commit and can read/write `db` without borrow panics.
  {
    let mut tx = db.write();
    tx.primary_tbl.insert(obj("k1", "t", "committed")).unwrap();
    tx.defer(|| {
      assert_eq!(db.snapshot().primary_tbl.len(), 1);
      log.borrow_mut().push('c');
    });
    tx.defer(|| {
      // Follow-up write inside deferred callback works because RefCell borrow was released.
      let mut follow_up = db.write();
      follow_up
        .audit_tbl
        .insert(obj("a1", "", "deferred"))
        .unwrap();
      follow_up.commit();
      log.borrow_mut().push('b');
    });
    tx.defer(|| {
      log.borrow_mut().push('a');
    });
    tx.commit();
  }
  assert_eq!(*log.borrow(), "abc");
  assert_eq!(db.snapshot().audit_tbl.len(), 1);

  // Explicit abort discards deferred callbacks.
  let aborted = RefCell::new(false);
  {
    let mut tx = db.write();
    tx.defer(|| *aborted.borrow_mut() = true);
    tx.abort();
  }
  assert!(!*aborted.borrow());

  // Drop without commit discards deferred callbacks.
  {
    let mut tx = db.write();
    tx.defer(|| *aborted.borrow_mut() = true);
  }
  assert!(!*aborted.borrow());
}

#[test]
fn unsync_rc_tables_and_indexes_non_send_rows_end_to_end() {
  // Uses Rc<Row> (!Send, !Sync) with unsync::Table and unsync::*Index end to end.
  #[derive(Debug)]
  struct LocalUser {
    id: u64,
    email: String,
    role: String,
    tags: Vec<String>,
  }
  type LocalRow = Rc<LocalUser>;

  struct LocalId;
  impl PrimaryKey<LocalRow> for LocalId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &LocalRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct LocalEmail;
  impl KeyExtractor<LocalRow> for LocalEmail {
    const NAME: &'static str = "local.email";
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &LocalRow) -> Option<Self::Ref<'_>> {
      (!row.email.is_empty()).then_some(row.email.as_str())
    }
  }

  struct LocalRole;
  impl KeyExtractor<LocalRow> for LocalRole {
    const NAME: &'static str = "local.role";
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &LocalRow) -> Option<Self::Ref<'_>> {
      (!row.role.is_empty()).then_some(row.role.as_str())
    }
  }

  struct LocalTag;
  impl radex::MultiKeyExtractor<LocalRow> for LocalTag {
    const NAME: &'static str = "local.tags";
    type Key = str;
    type Ref<'a> = &'a str;
    type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
    fn extract(row: &LocalRow) -> Self::Iter<'_> {
      row.tags.iter().map(String::as_str as fn(&String) -> &str)
    }
  }

  type LocalIdx = (
    unsync::UniqueIndex<LocalRow, LocalEmail>,
    unsync::SecondaryIndex<LocalRow, LocalRole>,
    unsync::MultiIndex<LocalRow, LocalTag>,
  );

  #[derive(Clone, Default)]
  struct LocalSchema {
    users: unsync::Table<LocalRow, LocalId, LocalIdx>,
  }

  struct LocalSchemaTxn {
    users: unsync::TableTxn<LocalRow, LocalId, LocalIdx>,
  }

  impl Schema for LocalSchema {
    type Txn = LocalSchemaTxn;
    fn begin(&self) -> Self::Txn {
      LocalSchemaTxn {
        users: self.users.begin_table(),
      }
    }
    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        users: unsync::Table::commit_table(&mut txn.users),
      }
    }
    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.users.notify_table_changes_since(&old.users);
    }
  }

  let db = unsync::Radex::<LocalSchema>::default();
  {
    let mut tx = db.write();
    tx.users
      .insert(Rc::new(LocalUser {
        id: 1,
        email: "alice@local".into(),
        role: "admin".into(),
        tags: alloc::vec!["rust".into(), "wasm".into()],
      }))
      .unwrap();
    tx.users
      .insert(Rc::new(LocalUser {
        id: 2,
        email: "bob@local".into(),
        role: "admin".into(),
        tags: alloc::vec!["wasm".into()],
      }))
      .unwrap();
    tx.commit();
  }

  let snap = db.snapshot();
  assert_eq!(snap.users.len(), 2);
  assert_eq!(snap.users.first().unwrap().id, 1);
  assert_eq!(snap.users.last().unwrap().id, 2);
  assert_eq!(snap.users.indexes().0.get("bob@local").unwrap().id, 2);
  assert_eq!(snap.users.indexes().1.count_exact("admin"), 2);
  assert_eq!(snap.users.indexes().1.first_exact("admin").unwrap().id, 1);
  assert_eq!(snap.users.indexes().1.last_exact("admin").unwrap().id, 2);
  assert_eq!(snap.users.indexes().2.count_exact("wasm"), 2);
  assert_eq!(snap.users.indexes().2.iter_prefix("wa").count(), 2);
}

#[cfg(feature = "std")]
#[test]
fn sync_txn_preserves_conditional_sync_and_covariance() {
  fn assert_sync<T: Sync>() {}
  fn assert_covariant<'a, S: Schema>(tx: radex::sync::Txn<'static, S>) -> radex::sync::Txn<'a, S> {
    tx
  }
  assert_sync::<radex::sync::Txn<'_, MultiTableSchema>>();
  let _ = assert_covariant::<MultiTableSchema>;
}

#[cfg(feature = "std")]
#[test]
fn sync_single_writer_multi_reader_and_defer() {
  use std::{
    sync::{
      Barrier, Mutex,
      atomic::{AtomicBool, Ordering},
      mpsc,
    },
    thread,
  };

  let db = Arc::new(radex::sync::Radex::<MultiTableSchema>::default());
  {
    let mut tx = db.write();
    tx.primary_tbl.insert(obj("k1", "t", "v0")).unwrap();
    tx.commit();
  }

  // Writer 1 holds the write lock while multiple concurrent readers read without blocking,
  // and Writer 2 blocks until Writer 1 commits.
  let defer_log = Mutex::new(String::new());
  let (defer_ch_tx, defer_ch_rx) = mpsc::channel();
  let defer_ch_tx = Mutex::new(defer_ch_tx);
  let mut w1 = db.write();
  w1.primary_tbl.insert(obj("k1", "t", "v1")).unwrap();
  w1.primary_tbl.insert(obj("k2", "t", "v1")).unwrap();

  let reader_barrier = Arc::new(Barrier::new(4));
  let mut reader_handles = Vec::new();
  for _ in 0..3 {
    let rdb = Arc::clone(&db);
    let b = Arc::clone(&reader_barrier);
    reader_handles.push(thread::spawn(move || {
      // Wait-free read while Writer 1 holds the mutex; must see v0 and not k2.
      let snap = rdb.read();
      assert_eq!(snap.primary_tbl.get("k1").unwrap().note, "v0");
      assert!(snap.primary_tbl.get("k2").is_none());
      b.wait();
    }));
  }
  reader_barrier.wait();
  for h in reader_handles {
    h.join().unwrap();
  }

  let w2_acquired = Arc::new(AtomicBool::new(false));
  let (w2_started_tx, w2_started_rx) = mpsc::channel();
  let (w2_done_tx, w2_done_rx) = mpsc::channel();

  let w2_db = Arc::clone(&db);
  let w2_flag = Arc::clone(&w2_acquired);
  let w2_handle = thread::spawn(move || {
    w2_started_tx.send(()).unwrap();
    let mut w2 = w2_db.write();
    w2_flag.store(true, Ordering::SeqCst);
    // Must observe Writer 1's committed state.
    assert_eq!(w2.base().primary_tbl.get("k1").unwrap().note, "v1");
    assert_eq!(w2.primary_tbl.len(), 2);
    w2.primary_tbl.insert(obj("k3", "t", "v2")).unwrap();
    w2.commit();
    w2_done_tx.send(()).unwrap();
  });

  w2_started_rx.recv().unwrap();
  // Give Writer 2 a yield to enter mutex wait; it must NOT have acquired the lock yet.
  thread::yield_now();
  assert!(!w2_acquired.load(Ordering::SeqCst));

  // Verify sync::Txn::defer runs in LIFO order after publish and unlock.
  let defer_log_ref = &defer_log;
  w1.defer(|| {
    assert_eq!(db.read().primary_tbl.get("k1").unwrap().note, "v1");
    defer_log_ref.lock().unwrap().push('c');
  });
  w1.defer(move || {
    defer_ch_tx
      .lock()
      .unwrap()
      .send("sent-after-commit")
      .unwrap();
    defer_log_ref.lock().unwrap().push('b');
  });
  w1.defer(|| defer_log_ref.lock().unwrap().push('a'));
  w1.commit();
  assert_eq!(*defer_log.lock().unwrap(), "abc");
  assert_eq!(defer_ch_rx.recv().unwrap(), "sent-after-commit");

  w2_done_rx.recv().unwrap();
  w2_handle.join().unwrap();
  assert!(w2_acquired.load(Ordering::SeqCst));
  assert_eq!(db.snapshot().primary_tbl.len(), 3);

  // Sync abort & drop must NOT run deferred callbacks.
  let ran = AtomicBool::new(false);
  {
    let mut tx = db.write();
    tx.defer(|| ran.store(true, Ordering::SeqCst));
    tx.abort();
  }
  assert!(!ran.load(Ordering::SeqCst));
  {
    let mut tx = db.write();
    tx.defer(|| ran.store(true, Ordering::SeqCst));
  }
  assert!(!ran.load(Ordering::SeqCst));
}

#[test]
fn defer_runs_remaining_callbacks_on_panic() {
  let db = unsync::Radex::<MultiTableSchema>::default();
  let log = RefCell::new(String::new());
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    tx.primary_tbl.insert(obj("p1", "t", "committed")).unwrap();
    tx.defer(|| log.borrow_mut().push('c'));
    tx.defer(|| {
      log.borrow_mut().push('b');
      panic!("defer-boom");
    });
    tx.defer(|| log.borrow_mut().push('a'));
    tx.commit();
  }));
  assert!(res.is_err());
  assert_eq!(*log.borrow(), "abc");
  assert_eq!(db.snapshot().primary_tbl.len(), 1);

  #[cfg(feature = "std")]
  {
    use std::sync::Mutex;

    struct DropPanics;
    impl Drop for DropPanics {
      fn drop(&mut self) {
        panic!("suppressed-payload-drop-boom");
      }
    }

    let sdb = radex::sync::Radex::<MultiTableSchema>::default();
    let slog = Mutex::new(String::new());
    let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = sdb.write();
      tx.primary_tbl.insert(obj("s1", "t", "committed")).unwrap();
      tx.defer(|| slog.lock().unwrap().push('c'));
      tx.defer(|| {
        slog.lock().unwrap().push('b');
        std::panic::panic_any(DropPanics);
      });
      tx.defer(|| {
        slog.lock().unwrap().push('a');
        panic!("first-boom");
      });
      tx.commit();
    }));
    let payload = sres.unwrap_err();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"first-boom"));
    assert_eq!(*slog.lock().unwrap(), "abc");
    assert_eq!(sdb.read().primary_tbl.len(), 1);
  }
}

#[test]
fn cheap_clone_and_sync_reexports_smoke() {
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct Tiny(u64);
  impl CheapClone for Tiny {}

  struct TinyId;
  impl PrimaryKey<Tiny> for TinyId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &Tiny) -> Self::Ref<'_> {
      &row.0
    }
  }

  let t = unsync::Table::<Tiny, TinyId>::new();
  let t2 = t.cheap_clone();
  assert!(t2.is_empty());

  #[cfg(feature = "std")]
  {
    let st = radex::sync::Table::<Tiny, TinyId>::new();
    let st2 = st.cheap_clone();
    assert!(st2.is_empty());
  }
}

#[cfg(feature = "std")]
#[test]
fn commit_handles_panicking_next_drop_during_defer_and_pre_commit_unlock_order() {
  use core::sync::atomic::{AtomicBool, Ordering};

  // Schema whose snapshot Drop can be armed to panic, verifying commit drops `next` inside
  // catch_first_panic before resuming an earlier deferred panic (preventing double-panic abort).
  #[derive(Clone)]
  struct PanicDropSchema {
    arm: Arc<AtomicBool>,
    version: u64,
  }

  impl Default for PanicDropSchema {
    fn default() -> Self {
      Self {
        arm: Arc::new(AtomicBool::new(false)),
        version: 0,
      }
    }
  }

  impl Drop for PanicDropSchema {
    fn drop(&mut self) {
      if self.arm.swap(false, Ordering::SeqCst) {
        panic!("next-drop-boom");
      }
    }
  }

  struct PanicDropTxn {
    arm: Arc<AtomicBool>,
    next_version: u64,
  }

  impl Schema for PanicDropSchema {
    type Txn = PanicDropTxn;

    fn begin(&self) -> Self::Txn {
      PanicDropTxn {
        arm: Arc::clone(&self.arm),
        next_version: self.version + 1,
      }
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        arm: Arc::clone(&txn.arm),
        version: txn.next_version,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // 1. Unsync: `next` is distinct from `published`; arming drop panic inside a panicking
  // deferred callback must resume the original deferred panic instead of aborting.
  let udb = unsync::Radex::<PanicDropSchema>::default();
  let uarm = Arc::clone(&udb.snapshot().arm);
  let ures = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    tx.defer(move || {
      uarm.store(true, Ordering::SeqCst);
      panic!("unsync-defer-first");
    });
    tx.commit();
  }));
  assert_eq!(
    ures.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-defer-first")
  );
  assert_eq!(udb.snapshot().version, 1);

  // 2. Sync: a reentrant deferred callback replaces `db.state`, leaving `next` as the last Arc
  // owner, then arms `next`'s Drop panic and panics itself.
  let sdb = Arc::new(radex::sync::Radex::<PanicDropSchema>::default());
  let sdb_cb = Arc::clone(&sdb);
  let sarm = Arc::clone(&sdb.read().arm);
  let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = sdb.write();
    tx.defer(move || {
      // Replace published snapshot so `commit`'s `next` becomes sole owner.
      sdb_cb.write().commit();
      sarm.store(true, Ordering::SeqCst);
      panic!("sync-defer-first");
    });
    tx.commit();
  }));
  assert_eq!(
    sres.unwrap_err().downcast_ref::<&str>(),
    Some(&"sync-defer-first")
  );
  assert_eq!(sdb.read().version, 2);

  // 3. Sync pre-publication panic in `S::commit`: writer mutex must release BEFORE abandoned
  // deferred captures drop so a capture destructor opening `db.write()` cannot deadlock.
  #[derive(Clone, Default)]
  struct PanicCommitSchema;

  impl Schema for PanicCommitSchema {
    type Txn = ();

    fn begin(&self) -> Self::Txn {}

    fn commit(_txn: &mut Self::Txn) -> Self {
      panic!("pre-publish-commit-boom");
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  struct WriteOnDrop {
    db: Arc<radex::sync::Radex<PanicCommitSchema>>,
    acquired: Arc<AtomicBool>,
  }

  impl Drop for WriteOnDrop {
    fn drop(&mut self) {
      let tx = self.db.write();
      self.acquired.store(true, Ordering::SeqCst);
      tx.abort();
    }
  }

  let pdb = Arc::new(radex::sync::Radex::<PanicCommitSchema>::default());
  let acquired = Arc::new(AtomicBool::new(false));
  let guard_drop = WriteOnDrop {
    db: Arc::clone(&pdb),
    acquired: Arc::clone(&acquired),
  };
  let pres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = pdb.write();
    tx.defer(move || {
      let _keep = &guard_drop;
    });
    tx.commit();
  }));
  assert_eq!(
    pres.unwrap_err().downcast_ref::<&str>(),
    Some(&"pre-publish-commit-boom")
  );
  assert!(acquired.load(Ordering::SeqCst));
}

#[test]
fn unsync_stale_commit_rejected_without_corrupting_state_or_deferred() {
  let db = unsync::Radex::<MultiTableSchema>::default();
  let mut w1 = db.write();
  let mut w2 = db.write();
  let mut w_aborted = db.write();

  w1.primary_tbl.insert(obj("k1", "t", "from-w1")).unwrap();
  w2.primary_tbl.insert(obj("k2", "t", "from-w2")).unwrap();
  w_aborted
    .primary_tbl
    .insert(obj("k3", "t", "aborted"))
    .unwrap();

  let stale_defer_ran = RefCell::new(false);
  w2.defer(|| *stale_defer_ran.borrow_mut() = true);

  w1.commit();
  // Aborting an overlapping writer after another commits succeeds cleanly.
  w_aborted.abort();

  // Committing stale w2 panics before modifying db state or running its deferred callbacks.
  let stale_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    w2.commit();
  }));
  assert!(stale_res.is_err());
  assert!(!*stale_defer_ran.borrow());
  assert_eq!(db.snapshot().primary_tbl.len(), 1);
  assert!(db.snapshot().primary_tbl.get("k1").is_some());
  assert!(db.snapshot().primary_tbl.get("k2").is_none());

  // Fresh writers (including reentrant writes inside defer) continue working normally.
  let mut w3 = db.write();
  w3.primary_tbl.insert(obj("k2", "t", "from-w3")).unwrap();
  w3.defer(|| {
    let mut follow_up = db.write();
    follow_up
      .audit_tbl
      .insert(obj("a1", "", "reentrant"))
      .unwrap();
    follow_up.commit();
  });
  w3.commit();
  assert_eq!(db.snapshot().primary_tbl.len(), 2);
  assert_eq!(db.snapshot().audit_tbl.len(), 1);
}

#[cfg(feature = "std")]
#[test]
fn pre_publication_panic_with_panicking_deferred_drop_does_not_abort() {
  use core::sync::atomic::{AtomicBool, Ordering};

  struct PanicOnDrop(&'static str);
  impl Drop for PanicOnDrop {
    fn drop(&mut self) {
      panic!("{}", self.0);
    }
  }

  struct FlagOnDrop(Arc<AtomicBool>);
  impl Drop for FlagOnDrop {
    fn drop(&mut self) {
      self.0.store(true, Ordering::SeqCst);
    }
  }

  #[derive(Clone)]
  struct ConfigurablePrePublishSchema {
    panic_on_commit: bool,
    panic_on_clone: Arc<AtomicBool>,
    panic_on_drop: Arc<AtomicBool>,
    version: u64,
  }

  impl Default for ConfigurablePrePublishSchema {
    fn default() -> Self {
      Self {
        panic_on_commit: false,
        panic_on_clone: Arc::new(AtomicBool::new(false)),
        panic_on_drop: Arc::new(AtomicBool::new(false)),
        version: 0,
      }
    }
  }

  impl Drop for ConfigurablePrePublishSchema {
    fn drop(&mut self) {
      if self.panic_on_drop.swap(false, Ordering::SeqCst) {
        panic!("schema-drop-boom");
      }
    }
  }

  struct ConfigurableTxn {
    panic_on_commit: bool,
    panic_on_clone: Arc<AtomicBool>,
    panic_on_drop: Arc<AtomicBool>,
    next_version: u64,
    panic_txn_drop: bool,
  }

  impl Drop for ConfigurableTxn {
    fn drop(&mut self) {
      if self.panic_txn_drop {
        panic!("txn-drop-boom");
      }
    }
  }

  impl Schema for ConfigurablePrePublishSchema {
    type Txn = ConfigurableTxn;

    fn begin(&self) -> Self::Txn {
      ConfigurableTxn {
        panic_on_commit: self.panic_on_commit,
        panic_on_clone: Arc::clone(&self.panic_on_clone),
        panic_on_drop: Arc::clone(&self.panic_on_drop),
        next_version: self.version + 1,
        panic_txn_drop: false,
      }
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      txn.panic_txn_drop = false;
      if txn.panic_on_commit {
        panic!("pre-pub-commit-boom");
      }
      Self {
        panic_on_commit: false,
        panic_on_clone: Arc::clone(&txn.panic_on_clone),
        panic_on_drop: Arc::clone(&txn.panic_on_drop),
        version: txn.next_version,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // Wrapper whose Clone can panic on demand (for testing `next.clone()` pre-publication panic).
  #[derive(Default)]
  struct ClonePanicSchema {
    inner: ConfigurablePrePublishSchema,
  }

  impl Clone for ClonePanicSchema {
    fn clone(&self) -> Self {
      if self.inner.panic_on_clone.swap(false, Ordering::SeqCst) {
        self.inner.panic_on_drop.store(true, Ordering::SeqCst);
        panic!("pre-pub-clone-boom");
      }
      Self {
        inner: self.inner.clone(),
      }
    }
  }

  impl Schema for ClonePanicSchema {
    type Txn = ConfigurableTxn;

    fn begin(&self) -> Self::Txn {
      self.inner.begin()
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        inner: ConfigurablePrePublishSchema::commit(txn),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // 1. sync::Radex: S::commit panics while one deferred capture panics in Drop and another
  //    capture records drop + acquires db.write() (verifying `_guard` was released first).
  struct SyncWriteAndFlagOnDrop {
    db: Arc<radex::sync::Radex<ClonePanicSchema>>,
    flag: Arc<AtomicBool>,
  }
  impl Drop for SyncWriteAndFlagOnDrop {
    fn drop(&mut self) {
      let tx = self.db.write();
      tx.abort();
      self.flag.store(true, Ordering::SeqCst);
    }
  }

  let sdb = Arc::new(radex::sync::Radex::<ClonePanicSchema>::default());
  let sync_other_dropped = Arc::new(AtomicBool::new(false));
  let sync_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = sdb.write();
    tx.panic_on_commit = true;
    let first_cap = SyncWriteAndFlagOnDrop {
      db: Arc::clone(&sdb),
      flag: Arc::clone(&sync_other_dropped),
    };
    let panic_cap = PanicOnDrop("sync-deferred-drop-boom");
    tx.defer(move || {
      let _keep = &first_cap;
    });
    tx.defer(move || {
      let _keep = &panic_cap;
    });
    tx.commit();
  }));
  assert_eq!(
    sync_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"pre-pub-commit-boom")
  );
  assert!(sync_other_dropped.load(Ordering::SeqCst));
  assert_eq!(sdb.read().inner.version, 0);

  // 2a. unsync::Radex: S::commit panics + panicking deferred Drop + normal deferred Drop.
  let udb = unsync::Radex::<ClonePanicSchema>::default();
  let unsync_commit_dropped = Arc::new(AtomicBool::new(false));
  let ures_commit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    tx.panic_on_commit = true;
    let keep_flag = FlagOnDrop(Arc::clone(&unsync_commit_dropped));
    let panic_cap = PanicOnDrop("unsync-commit-deferred-drop-boom");
    tx.defer(move || {
      let _keep = &keep_flag;
    });
    tx.defer(move || {
      let _keep = &panic_cap;
    });
    tx.commit();
  }));
  assert_eq!(
    ures_commit.unwrap_err().downcast_ref::<&str>(),
    Some(&"pre-pub-commit-boom")
  );
  assert!(unsync_commit_dropped.load(Ordering::SeqCst));
  assert_eq!(udb.snapshot().inner.version, 0);

  // 2b. unsync::Radex: next.clone() panics + panicking next Drop + panicking deferred Drop.
  let unsync_clone_dropped = Arc::new(AtomicBool::new(false));
  let ures_clone = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    tx.panic_on_clone.store(true, Ordering::SeqCst);
    let keep_flag = FlagOnDrop(Arc::clone(&unsync_clone_dropped));
    let panic_cap = PanicOnDrop("unsync-clone-deferred-drop-boom");
    tx.defer(move || {
      let _keep = &keep_flag;
    });
    tx.defer(move || {
      let _keep = &panic_cap;
    });
    tx.commit();
  }));
  assert_eq!(
    ures_clone.unwrap_err().downcast_ref::<&str>(),
    Some(&"pre-pub-clone-boom")
  );
  assert!(unsync_clone_dropped.load(Ordering::SeqCst));
  assert_eq!(udb.snapshot().inner.version, 0);

  // 2c. unsync::Radex: stale-generation panic + panicking txn Drop + panicking deferred Drop.
  let unsync_stale_dropped = Arc::new(AtomicBool::new(false));
  let w1 = udb.write();
  let mut w2 = udb.write();
  w1.commit();
  let ures_stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    w2.panic_txn_drop = true;
    let keep_flag = FlagOnDrop(Arc::clone(&unsync_stale_dropped));
    let panic_cap = PanicOnDrop("unsync-stale-deferred-drop-boom");
    w2.defer(move || {
      let _keep = &keep_flag;
    });
    w2.defer(move || {
      let _keep = &panic_cap;
    });
    w2.commit();
  }));
  assert!(ures_stale.is_err());
  assert!(unsync_stale_dropped.load(Ordering::SeqCst));
  assert_eq!(udb.snapshot().inner.version, 1);
}

#[cfg(feature = "std")]
#[test]
fn uncommitted_txn_drop_and_abort_do_not_abort_on_panicking_deferred_captures() {
  use core::sync::atomic::{AtomicBool, Ordering};

  struct PanicOnDrop(&'static str);
  impl Drop for PanicOnDrop {
    fn drop(&mut self) {
      std::panic::panic_any(self.0);
    }
  }

  struct DropPanicsPayload;
  impl Drop for DropPanicsPayload {
    fn drop(&mut self) {
      panic!("nested-payload-drop-boom");
    }
  }

  struct PanicWithDropPanicsPayload;
  impl Drop for PanicWithDropPanicsPayload {
    fn drop(&mut self) {
      std::panic::panic_any(DropPanicsPayload);
    }
  }

  struct FlagOnDrop(Arc<AtomicBool>);
  impl Drop for FlagOnDrop {
    fn drop(&mut self) {
      self.0.store(true, Ordering::SeqCst);
    }
  }

  struct UnlockProbeOnDrop {
    db: Arc<radex::sync::Radex<MultiTableSchema>>,
    flag: Arc<AtomicBool>,
  }
  impl Drop for UnlockProbeOnDrop {
    fn drop(&mut self) {
      // Must not deadlock: `_guard` drops before `deferred` on both implicit unwind and abort.
      let _w = self.db.write();
      self.flag.store(true, Ordering::SeqCst);
    }
  }

  // 1a. sync::Txn implicit unwind: mutation panics while deferred capture Drop also panics.
  let sdb = Arc::new(radex::sync::Radex::<MultiTableSchema>::default());
  let sync_unwind_probe = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = sdb.write();
    let probe = UnlockProbeOnDrop {
      db: Arc::clone(&sdb),
      flag: Arc::clone(&sync_unwind_probe),
    };
    let cap1 = PanicOnDrop("sync-unwind-cap1");
    let cap2 = PanicWithDropPanicsPayload;
    tx.defer(move || {
      let _keep = &probe;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    panic!("sync-mutation-boom");
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"sync-mutation-boom")
  );
  assert!(sync_unwind_probe.load(Ordering::SeqCst));

  // 1b. sync::Txn explicit abort with two independently panicking deferred captures.
  let sync_abort_probe = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = sdb.write();
    let probe = UnlockProbeOnDrop {
      db: Arc::clone(&sdb),
      flag: Arc::clone(&sync_abort_probe),
    };
    let cap1 = PanicWithDropPanicsPayload;
    let cap2 = PanicOnDrop("sync-abort-first-cap");
    tx.defer(move || {
      let _keep = &probe;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    tx.abort();
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"sync-abort-first-cap")
  );
  assert!(sync_abort_probe.load(Ordering::SeqCst));

  // 1c. sync::Txn implicit normal drop with two independently panicking deferred captures.
  let sync_drop_probe = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = sdb.write();
    let probe = UnlockProbeOnDrop {
      db: Arc::clone(&sdb),
      flag: Arc::clone(&sync_drop_probe),
    };
    let cap1 = PanicOnDrop("sync-drop-second-cap");
    let cap2 = PanicOnDrop("sync-drop-first-cap");
    tx.defer(move || {
      let _keep = &probe;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    drop(tx);
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"sync-drop-first-cap")
  );
  assert!(sync_drop_probe.load(Ordering::SeqCst));

  // 2a. unsync::Txn implicit unwind: mutation panics while deferred captures also panic on Drop.
  let udb = unsync::Radex::<MultiTableSchema>::default();
  let unsync_unwind_flag = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    let flag = FlagOnDrop(Arc::clone(&unsync_unwind_flag));
    let cap1 = PanicOnDrop("unsync-unwind-cap1");
    let cap2 = PanicWithDropPanicsPayload;
    tx.defer(move || {
      let _keep = &flag;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    panic!("unsync-mutation-boom");
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-mutation-boom")
  );
  assert!(unsync_unwind_flag.load(Ordering::SeqCst));

  // 2b. unsync::Txn explicit abort with two independently panicking deferred captures.
  let unsync_abort_flag = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    let flag = FlagOnDrop(Arc::clone(&unsync_abort_flag));
    let cap1 = PanicWithDropPanicsPayload;
    let cap2 = PanicOnDrop("unsync-abort-first-cap");
    tx.defer(move || {
      let _keep = &flag;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    tx.abort();
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-abort-first-cap")
  );
  assert!(unsync_abort_flag.load(Ordering::SeqCst));

  // 2c. unsync::Txn implicit normal drop with two independently panicking deferred captures.
  let unsync_drop_flag = Arc::new(AtomicBool::new(false));
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = udb.write();
    let flag = FlagOnDrop(Arc::clone(&unsync_drop_flag));
    let cap1 = PanicOnDrop("unsync-drop-second-cap");
    let cap2 = PanicOnDrop("unsync-drop-first-cap");
    tx.defer(move || {
      let _keep = &flag;
    });
    tx.defer(move || {
      let _keep = &cap1;
    });
    tx.defer(move || {
      let _keep = &cap2;
    });
    drop(tx);
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-drop-first-cap")
  );
  assert!(unsync_drop_flag.load(Ordering::SeqCst));
}

#[test]
fn unsync_stale_commit_drops_staged_txn_and_base_before_deferred_captures() {
  use core::cell::{Cell, RefMut};

  struct BorrowOnDrop<'a> {
    cell: &'a RefCell<u32>,
    log: &'a RefCell<Vec<&'static str>>,
    label: &'static str,
  }

  impl Drop for BorrowOnDrop<'_> {
    fn drop(&mut self) {
      let mut v = self.cell.borrow_mut();
      *v += 1;
      self.log.borrow_mut().push(self.label);
    }
  }

  struct HoldBorrowTxn<'a> {
    cell: &'a RefCell<u32>,
    log: &'a RefCell<Vec<&'static str>>,
    hold_next: &'a Cell<bool>,
    _borrow: Option<RefMut<'a, u32>>,
    commit_other: Option<Rc<unsync::Radex<BorrowCellSchema<'a>>>>,
  }

  impl Drop for HoldBorrowTxn<'_> {
    fn drop(&mut self) {
      self.log.borrow_mut().push("txn-drop");
    }
  }

  #[derive(Clone)]
  struct BorrowCellSchema<'a> {
    cell: &'a RefCell<u32>,
    log: &'a RefCell<Vec<&'static str>>,
    hold_next: &'a Cell<bool>,
  }

  impl<'a> Schema for BorrowCellSchema<'a> {
    type Txn = HoldBorrowTxn<'a>;

    fn begin(&self) -> Self::Txn {
      let _borrow = self
        .hold_next
        .replace(false)
        .then(|| self.cell.borrow_mut());
      HoldBorrowTxn {
        cell: self.cell,
        log: self.log,
        hold_next: self.hold_next,
        _borrow,
        commit_other: None,
      }
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      // Drop any held borrow before reentrantly committing another writer (for Case 2).
      txn._borrow = None;
      if let Some(other_db) = txn.commit_other.take() {
        other_db.write().commit();
      }
      Self {
        cell: txn.cell,
        log: txn.log,
        hold_next: txn.hold_next,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // Case 1: Pre-S::commit stale check drops staged `txn` (releasing its `RefMut`) before
  // dropping deferred captures (which mutably borrow the same `RefCell`), in LIFO order.
  let cell = RefCell::new(0u32);
  let log = RefCell::new(Vec::new());
  let hold_next = Cell::new(true);
  let db = Rc::new(unsync::Radex::new(BorrowCellSchema {
    cell: &cell,
    log: &log,
    hold_next: &hold_next,
  }));

  let mut older = db.write();
  let cap1 = BorrowOnDrop {
    cell: &cell,
    log: &log,
    label: "cap1",
  };
  let cap2 = BorrowOnDrop {
    cell: &cell,
    log: &log,
    label: "cap2",
  };
  older.defer(move || {
    let _keep = &cap1;
  });
  older.defer(move || {
    let _keep = &cap2;
  });

  // Newer writer commits without borrowing `cell`, advancing generation.
  db.write().commit();
  log.borrow_mut().clear();

  // Older stale writer's commit must drop `txn` (releasing `RefMut`) before dropping `cap2`/`cap1`,
  // avoiding a nested borrow panic (and process abort on alloc-only hosts).
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    older.commit();
  }));
  assert!(res.is_err());
  assert_eq!(*cell.borrow(), 2);
  assert_eq!(&*log.borrow(), &["txn-drop", "cap2", "cap1"]);

  // Case 2: Post-S::commit reentrant stale check also drops `published`/`next`/`base` before
  // draining deferred captures in LIFO order.
  log.borrow_mut().clear();
  let mut reentrant = db.write();
  reentrant.commit_other = Some(Rc::clone(&db));
  let cap_a = BorrowOnDrop {
    cell: &cell,
    log: &log,
    label: "cap_a",
  };
  let cap_b = BorrowOnDrop {
    cell: &cell,
    log: &log,
    label: "cap_b",
  };
  reentrant.defer(move || {
    let _keep = &cap_a;
  });
  reentrant.defer(move || {
    let _keep = &cap_b;
  });
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    reentrant.commit();
  }));
  assert!(res.is_err());
  assert_eq!(*cell.borrow(), 4);
  assert_eq!(&*log.borrow(), &["txn-drop", "txn-drop", "cap_b", "cap_a"]);
}

#[cfg(feature = "std")]
#[test]
fn sync_txn_preserves_ref_unwind_safe() {
  #[derive(Default)]
  struct SimpleSchema(u64);

  impl Schema for SimpleSchema {
    type Txn = u64;

    fn begin(&self) -> Self::Txn {
      self.0
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      Self(*txn)
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  fn assert_ref_unwind_safe<T: core::panic::RefUnwindSafe>() {}
  assert_ref_unwind_safe::<radex::sync::Txn<'_, SimpleSchema>>();

  let db = radex::sync::Radex::<SimpleSchema>::default();
  let tx = db.write();
  let v = std::panic::catch_unwind(|| tx.base().0).unwrap();
  assert_eq!(v, 0);
  tx.abort();
}

#[test]
fn unsync_deferred_drop_preserves_lifo_order_after_capture_panic() {
  use core::cell::RefMut;

  struct BorrowOnDrop<'a> {
    cell: &'a RefCell<u32>,
    log: &'a RefCell<Vec<&'static str>>,
  }
  impl Drop for BorrowOnDrop<'_> {
    fn drop(&mut self) {
      let mut v = self.cell.borrow_mut();
      *v += 1;
      self.log.borrow_mut().push("outer-borrow");
    }
  }

  struct HoldMut<'a> {
    _guard: RefMut<'a, u32>,
    log: &'a RefCell<Vec<&'static str>>,
  }
  impl Drop for HoldMut<'_> {
    fn drop(&mut self) {
      self.log.borrow_mut().push("release-mut");
    }
  }

  struct PanicCapture;
  impl Drop for PanicCapture {
    fn drop(&mut self) {
      std::panic::panic_any("capture-drop-boom");
    }
  }

  // Test all three uncommitted/stale cleanup paths: abort, implicit drop, and stale commit.
  for mode in ["abort", "drop", "stale"] {
    let cell = RefCell::new(0u32);
    let log = RefCell::new(Vec::new());
    let ran = RefCell::new(false);
    let db = unsync::Radex::<MultiTableSchema>::default();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let ran_ref = &ran;
      let mut tx = db.write();
      let outer = BorrowOnDrop {
        cell: &cell,
        log: &log,
      };
      let holder = HoldMut {
        _guard: cell.borrow_mut(),
        log: &log,
      };
      let panicker = PanicCapture;
      tx.defer(move || {
        let _keep = &outer;
        *ran_ref.borrow_mut() = true;
      });
      tx.defer(move || {
        let _keep = &holder;
        *ran_ref.borrow_mut() = true;
      });
      tx.defer(move || {
        let _keep = &panicker;
        *ran_ref.borrow_mut() = true;
      });
      match mode {
        "abort" => tx.abort(),
        "drop" => drop(tx),
        "stale" => {
          db.write().commit();
          tx.commit();
        }
        _ => unreachable!(),
      }
    }));

    assert!(!*ran.borrow(), "callback ran in mode {mode}");
    assert_eq!(*cell.borrow(), 1, "outer borrow did not run in mode {mode}");
    assert_eq!(
      &*log.borrow(),
      &["release-mut", "outer-borrow"],
      "wrong LIFO order in mode {mode}"
    );
    let payload = res.expect_err("expected panic");
    if mode == "stale" {
      // On std, stale_commit panics first and capture panic is suppressed during abort_pre_publish;
      // on alloc-only, DeferredList drops before stale_commit(), propagating "capture-drop-boom".
      let msg = payload.downcast_ref::<&str>().copied();
      assert!(
        msg == Some("capture-drop-boom")
          || msg
            == Some(
              "cannot commit stale unsync transaction: database was modified since transaction began"
            ),
        "unexpected stale panic payload: {msg:?}"
      );
    } else {
      assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"capture-drop-boom"),
        "wrong panic payload in mode {mode}"
      );
    }
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_table_phase2_panic_retains_staged_rows_until_after_writer_unlock() {
  use core::sync::atomic::{AtomicBool, Ordering};

  struct DropWritesRow {
    id: u64,
    panic_on_extract: bool,
    db: Option<Arc<radex::sync::Radex<Phase2Schema>>>,
    dropped: Arc<AtomicBool>,
  }

  impl Drop for DropWritesRow {
    fn drop(&mut self) {
      if let Some(db) = self.db.take() {
        // Must not deadlock: previously staged rows must stay alive inside `TableTxn`
        // until the outer `sync::Txn` releases its writer mutex on abort/drop.
        let tx = db.write();
        tx.abort();
      }
      self.dropped.store(true, Ordering::SeqCst);
    }
  }

  type RowArc = Arc<DropWritesRow>;

  struct RowPk;
  impl PrimaryKey<RowArc> for RowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &RowArc) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct OptionalPanicIdx;
  impl KeyExtractor<RowArc> for OptionalPanicIdx {
    const NAME: &'static str = "rows.opt_panic";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &RowArc) -> Option<Self::Ref<'_>> {
      if row.panic_on_extract {
        panic!("phase2-extractor-boom");
      }
      None
    }
  }

  struct Phase2Schema {
    rows: Table<RowArc, RowPk, SecondaryIndex<RowArc, OptionalPanicIdx>>,
  }

  impl Default for Phase2Schema {
    fn default() -> Self {
      Self { rows: Table::new() }
    }
  }

  struct Phase2Txn {
    rows: radex::TableTxn<RowArc, RowPk, SecondaryIndex<RowArc, OptionalPanicIdx>>,
  }

  impl Schema for Phase2Schema {
    type Txn = Phase2Txn;

    fn begin(&self) -> Self::Txn {
      Phase2Txn {
        rows: self.rows.begin_table(),
      }
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        rows: Table::commit_table(&mut txn.rows),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.rows.notify_table_changes_since(&old.rows);
    }
  }

  // Case 1: Catch Phase 2 panic while `tx` is still held; verify row 1 stays alive until `abort()`
  // unlocks the writer mutex, and invalidated reads still panic.
  let db = Arc::new(radex::sync::Radex::<Phase2Schema>::default());
  let row1_dropped = Arc::new(AtomicBool::new(false));
  let row2_dropped = Arc::new(AtomicBool::new(false));

  let mut tx = db.write();
  assert!(
    tx.rows
      .insert(Arc::new(DropWritesRow {
        id: 1,
        panic_on_extract: false,
        db: Some(Arc::clone(&db)),
        dropped: Arc::clone(&row1_dropped),
      }))
      .is_ok()
  );
  assert!(!row1_dropped.load(Ordering::SeqCst));

  let row2 = Arc::new(DropWritesRow {
    id: 2,
    panic_on_extract: true,
    db: Some(Arc::clone(&db)),
    dropped: Arc::clone(&row2_dropped),
  });
  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = tx.rows.insert(row2);
  }));
  assert_eq!(
    panic_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"phase2-extractor-boom")
  );
  // Both staged rows remain retained inside `TableTxn` while the writer mutex is still held.
  assert!(!row1_dropped.load(Ordering::SeqCst));
  assert!(!row2_dropped.load(Ordering::SeqCst));
  // Invalidated table rejects further reads and mutations.
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.rows.len())).is_err());

  tx.abort();
  assert!(row1_dropped.load(Ordering::SeqCst));
  assert!(row2_dropped.load(Ordering::SeqCst));
  assert!(db.read().rows.is_empty());

  // Case 2: Uncaught Phase 2 panic unwinds `tx` directly; `_guard` drops before `txn`, so row 1's
  // destructor acquires `db.write()` without deadlocking.
  let unwind_dropped = Arc::new(AtomicBool::new(false));
  let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    assert!(
      tx.rows
        .insert(Arc::new(DropWritesRow {
          id: 10,
          panic_on_extract: false,
          db: Some(Arc::clone(&db)),
          dropped: Arc::clone(&unwind_dropped),
        }))
        .is_ok()
    );
    let _ = tx.rows.insert(Arc::new(DropWritesRow {
      id: 20,
      panic_on_extract: true,
      db: None,
      dropped: Arc::new(AtomicBool::new(false)),
    }));
  }));
  assert_eq!(
    unwind_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"phase2-extractor-boom")
  );
  assert!(unwind_dropped.load(Ordering::SeqCst));
  assert!(db.read().rows.is_empty());

  // Case 3: Committing an invalidated transaction unlocks the writer mutex before dropping staged rows.
  let commit_row1_dropped = Arc::new(AtomicBool::new(false));
  let commit_row2_dropped = Arc::new(AtomicBool::new(false));
  let commit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    assert!(
      tx.rows
        .insert(Arc::new(DropWritesRow {
          id: 30,
          panic_on_extract: false,
          db: Some(Arc::clone(&db)),
          dropped: Arc::clone(&commit_row1_dropped),
        }))
        .is_ok()
    );
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let _ = tx.rows.insert(Arc::new(DropWritesRow {
        id: 40,
        panic_on_extract: true,
        db: Some(Arc::clone(&db)),
        dropped: Arc::clone(&commit_row2_dropped),
      }));
    }));
    tx.commit();
  }));
  assert!(commit_res.is_err());
  assert!(commit_row1_dropped.load(Ordering::SeqCst));
  assert!(commit_row2_dropped.load(Ordering::SeqCst));
  assert!(db.read().rows.is_empty());
}

#[test]
fn unsync_table_phase2_panic_retains_staged_rows_until_abort() {
  use core::cell::Cell;

  struct UnsyncDropRow {
    id: u64,
    panic_on_extract: bool,
    db: Option<Rc<unsync::Radex<UnsyncPhase2Schema>>>,
    dropped: Rc<Cell<bool>>,
  }

  impl Drop for UnsyncDropRow {
    fn drop(&mut self) {
      if let Some(db) = self.db.take() {
        let tx = db.write();
        tx.abort();
      }
      self.dropped.set(true);
    }
  }

  type RowRc = Rc<UnsyncDropRow>;

  struct RowPk;
  impl PrimaryKey<RowRc> for RowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &RowRc) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct OptionalPanicIdx;
  impl KeyExtractor<RowRc> for OptionalPanicIdx {
    const NAME: &'static str = "unsync_rows.opt_panic";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &RowRc) -> Option<Self::Ref<'_>> {
      if row.panic_on_extract {
        panic!("unsync-phase2-extractor-boom");
      }
      None
    }
  }

  struct UnsyncPhase2Schema {
    rows: unsync::Table<RowRc, RowPk, unsync::SecondaryIndex<RowRc, OptionalPanicIdx>>,
  }

  impl Clone for UnsyncPhase2Schema {
    fn clone(&self) -> Self {
      Self {
        rows: self.rows.clone(),
      }
    }
  }

  impl Default for UnsyncPhase2Schema {
    fn default() -> Self {
      Self {
        rows: unsync::Table::new(),
      }
    }
  }

  struct UnsyncPhase2Txn {
    rows: unsync::TableTxn<RowRc, RowPk, unsync::SecondaryIndex<RowRc, OptionalPanicIdx>>,
  }

  impl Schema for UnsyncPhase2Schema {
    type Txn = UnsyncPhase2Txn;

    fn begin(&self) -> Self::Txn {
      UnsyncPhase2Txn {
        rows: self.rows.begin_table(),
      }
    }

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        rows: unsync::Table::commit_table(&mut txn.rows),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.rows.notify_table_changes_since(&old.rows);
    }
  }

  let db = Rc::new(unsync::Radex::<UnsyncPhase2Schema>::default());
  let row1_dropped = Rc::new(Cell::new(false));
  let row2_dropped = Rc::new(Cell::new(false));

  let mut tx = db.write();
  assert!(
    tx.rows
      .insert(Rc::new(UnsyncDropRow {
        id: 1,
        panic_on_extract: false,
        db: Some(Rc::clone(&db)),
        dropped: Rc::clone(&row1_dropped),
      }))
      .is_ok()
  );
  assert!(!row1_dropped.get());

  let row2 = Rc::new(UnsyncDropRow {
    id: 2,
    panic_on_extract: true,
    db: Some(Rc::clone(&db)),
    dropped: Rc::clone(&row2_dropped),
  });
  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = tx.rows.insert(row2);
  }));
  assert_eq!(
    panic_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-phase2-extractor-boom")
  );
  assert!(!row1_dropped.get());
  assert!(!row2_dropped.get());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.rows.len())).is_err());

  tx.abort();
  assert!(row1_dropped.get());
  assert!(row2_dropped.get());
  assert!(db.snapshot().rows.is_empty());
}

#[cfg(feature = "std")]
#[test]
fn sync_bulk_deletions_defer_reentrant_row_drops_until_after_unlock() {
  use core::sync::atomic::{AtomicUsize, Ordering};

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct ReentrantRow {
      key: &'static str,
      group: &'static str,
      db: Option<Arc<radex::sync::Radex<BulkSchema>>>,
      drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.take() {
          // Deadlocks if triggered while the outer writer mutex is still held.
          let tx = db.write();
          tx.abort();
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<ReentrantRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        row.key
      }
    }

    struct GroupKey;
    impl KeyExtractor<RowArc> for GroupKey {
      const NAME: &'static str = "bulk.group";
      const ALLOW_MISSING: bool = true;
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &RowArc) -> Option<Self::Ref<'_>> {
        (!row.group.is_empty()).then_some(row.group)
      }
    }

    struct BulkSchema {
      plain: Table<RowArc, RowPk>,
      indexed: Table<RowArc, RowPk, SecondaryIndex<RowArc, GroupKey>>,
    }

    impl Default for BulkSchema {
      fn default() -> Self {
        Self {
          plain: Table::new(),
          indexed: Table::new(),
        }
      }
    }

    struct BulkTxn {
      plain: radex::TableTxn<RowArc, RowPk>,
      indexed: radex::TableTxn<RowArc, RowPk, SecondaryIndex<RowArc, GroupKey>>,
    }

    impl Schema for BulkSchema {
      type Txn = BulkTxn;

      fn begin(&self) -> Self::Txn {
        BulkTxn {
          plain: self.plain.begin_table(),
          indexed: self.indexed.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          plain: Table::commit_table(&mut txn.plain),
          indexed: Table::commit_table(&mut txn.indexed),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.plain.notify_table_changes_since(&old.plain);
        self.indexed.notify_table_changes_since(&old.indexed);
      }
    }

    let db = Arc::new(radex::sync::Radex::<BulkSchema>::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let mk = |key: &'static str, group: &'static str| {
      Arc::new(ReentrantRow {
        key,
        group,
        db: Some(Arc::clone(&db)),
        drops: Arc::clone(&drops),
      })
    };

    // 1. Same-txn insert + clear() on both index-free and indexed tables, then commit.
    {
      let mut tx = db.write();
      assert!(tx.plain.insert(mk("a", "")).is_ok());
      assert!(tx.indexed.insert(mk("a", "g1")).is_ok());
      assert_eq!(tx.plain.clear(), 1);
      assert_eq!(tx.indexed.clear(), 1);
      // Rows must stay alive while writer mutex is held.
      assert_eq!(drops.load(Ordering::SeqCst), 0);
      tx.commit();
      assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    // 2. Same-txn insert + remove_prefix() on both index-free and indexed tables, then commit.
    {
      let mut tx = db.write();
      assert!(tx.plain.insert(mk("p/1", "")).is_ok());
      assert!(tx.plain.insert(mk("p/2", "")).is_ok());
      assert!(tx.indexed.insert(mk("p/1", "g1")).is_ok());
      assert_eq!(tx.plain.remove_prefix("p/"), 2);
      assert_eq!(tx.indexed.remove_prefix("p/"), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 2);
      tx.commit();
      assert_eq!(drops.load(Ordering::SeqCst), 5);
    }

    // 3. Same-txn insert + remove_where() (RemoveAll and mixed exact+prefix Ops) + abort/commit.
    {
      let mut tx = db.write();
      // Mixed ancestor ("k") selected while descendant ("k/keep") survives forces exact removal.
      assert!(tx.plain.insert(mk("k", "")).is_ok());
      assert!(tx.plain.insert(mk("k/keep", "")).is_ok());
      assert!(tx.plain.insert(mk("z/1", "")).is_ok());
      assert!(tx.indexed.insert(mk("k", "g1")).is_ok());
      assert!(tx.indexed.insert(mk("k/keep", "g2")).is_ok());
      assert_eq!(tx.plain.remove_where(|r| r.key != "k/keep"), 2);
      assert_eq!(tx.indexed.remove_where(|r| r.key == "k"), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 5);
      tx.commit();
      assert_eq!(drops.load(Ordering::SeqCst), 8);
    }
    {
      let mut tx = db.write();
      assert_eq!(tx.plain.remove_where(|_| true), 1);
      assert_eq!(tx.indexed.remove_where(|_| true), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 8);
      tx.commit();
      assert_eq!(drops.load(Ordering::SeqCst), 10);
    }

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("reentrant bulk-delete destructors deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn sync_replacement_update_panic_retains_displaced_row_until_after_unlock() {
  use core::sync::atomic::{AtomicBool, Ordering};

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct MultiRow {
      id: u64,
      panic_on_multi: bool,
      db: Option<Arc<radex::sync::Radex<MultiSchema>>>,
      dropped: Arc<AtomicBool>,
    }

    impl Drop for MultiRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.take() {
          let tx = db.write();
          tx.abort();
        }
        self.dropped.store(true, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<MultiRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct PanicMulti;
    impl MultiKeyExtractor<RowArc> for PanicMulti {
      const NAME: &'static str = "multi.tags";
      const ALLOW_MISSING: bool = true;
      type Key = u64;
      type Ref<'a> = &'a u64;
      type Iter<'a> = core::iter::Empty<&'a u64>;
      fn extract(row: &RowArc) -> Self::Iter<'_> {
        if row.panic_on_multi {
          panic!("multi-apply-update-boom");
        }
        core::iter::empty()
      }
    }

    struct MultiSchema {
      rows: Table<RowArc, RowPk, MultiIndex<RowArc, PanicMulti>>,
    }

    impl Default for MultiSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct MultiTxn {
      rows: radex::TableTxn<RowArc, RowPk, MultiIndex<RowArc, PanicMulti>>,
    }

    impl Schema for MultiSchema {
      type Txn = MultiTxn;

      fn begin(&self) -> Self::Txn {
        MultiTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<MultiSchema>::default());
    let prev_dropped = Arc::new(AtomicBool::new(false));
    let new_dropped = Arc::new(AtomicBool::new(false));

    let mut tx = db.write();
    // Transaction-only row with empty MultiIndex key set -> primary holds its only reference.
    assert!(
      tx.rows
        .insert(Arc::new(MultiRow {
          id: 1,
          panic_on_multi: false,
          db: Some(Arc::clone(&db)),
          dropped: Arc::clone(&prev_dropped),
        }))
        .is_ok()
    );
    // Replacement panics inside MultiIndex::apply_update; `prev` must stay retained until unlock.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let _ = tx.rows.insert(Arc::new(MultiRow {
        id: 1,
        panic_on_multi: true,
        db: Some(Arc::clone(&db)),
        dropped: Arc::clone(&new_dropped),
      }));
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"multi-apply-update-boom")
    );
    assert!(!prev_dropped.load(Ordering::SeqCst));
    assert!(!new_dropped.load(Ordering::SeqCst));

    // Rejecting commit on the invalidated transaction must unlock before dropping `prev`.
    let commit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      tx.commit();
    }));
    assert!(commit_res.is_err());
    assert!(prev_dropped.load(Ordering::SeqCst));
    assert!(new_dropped.load(Ordering::SeqCst));
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("displaced replacement row deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(all(feature = "std", feature = "derive"))]
#[test]
fn derived_schema_invalidated_commit_unlocks_before_dropping_other_tables() {
  use core::sync::atomic::{AtomicBool, Ordering};

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct DerivedDropRow {
      id: u64,
      panic_on_extract: bool,
      db: Option<Arc<radex::sync::Radex<DerivedTwoTableSchema>>>,
      dropped: Arc<AtomicBool>,
    }

    impl Drop for DerivedDropRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.take() {
          let tx = db.write();
          tx.abort();
        }
        self.dropped.store(true, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<DerivedDropRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct OptPanicIdx;
    impl KeyExtractor<RowArc> for OptPanicIdx {
      const NAME: &'static str = "derived.opt_panic";
      const ALLOW_MISSING: bool = true;
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Option<Self::Ref<'_>> {
        if row.panic_on_extract {
          panic!("derived-phase2-boom");
        }
        None
      }
    }

    #[derive(Default, radex::Schema)]
    struct DerivedTwoTableSchema {
      clean_other: Table<RowArc, RowPk>,
      failing: Table<RowArc, RowPk, SecondaryIndex<RowArc, OptPanicIdx>>,
    }

    let db = Arc::new(radex::sync::Radex::<DerivedTwoTableSchema>::default());
    let other_dropped = Arc::new(AtomicBool::new(false));
    let failing_dropped = Arc::new(AtomicBool::new(false));

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(
        tx.clean_other
          .insert(Arc::new(DerivedDropRow {
            id: 1,
            panic_on_extract: false,
            db: Some(Arc::clone(&db)),
            dropped: Arc::clone(&other_dropped),
          }))
          .is_ok()
      );
      let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.failing.insert(Arc::new(DerivedDropRow {
          id: 2,
          panic_on_extract: true,
          db: Some(Arc::clone(&db)),
          dropped: Arc::clone(&failing_dropped),
        }));
      }));
      assert!(!other_dropped.load(Ordering::SeqCst));
      assert!(!failing_dropped.load(Ordering::SeqCst));
      tx.commit();
    }));
    assert!(res.is_err());
    assert!(other_dropped.load(Ordering::SeqCst));
    assert!(failing_dropped.load(Ordering::SeqCst));
    assert!(db.read().clean_other.is_empty());
    assert!(db.read().failing.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("derived invalidated commit deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn implicit_txn_drop_isolates_panicking_staged_row_during_active_unwind() {
  use core::sync::atomic::{AtomicBool, Ordering};

  // Sync Radex: implicit drop during active Phase 2 unwind must not abort when a staged row's
  // destructor also panics.
  {
    struct PanicDropRow {
      id: u64,
      panic_on_extract: bool,
      panic_on_drop: bool,
      dropped: Arc<AtomicBool>,
    }

    impl Drop for PanicDropRow {
      fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
        if self.panic_on_drop {
          panic!("sync-staged-row-drop-boom");
        }
      }
    }

    type RowArc = Arc<PanicDropRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct OptPanicIdx;
    impl KeyExtractor<RowArc> for OptPanicIdx {
      const NAME: &'static str = "unwind.opt_panic";
      const ALLOW_MISSING: bool = true;
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Option<Self::Ref<'_>> {
        if row.panic_on_extract {
          panic!("sync-outer-phase2-boom");
        }
        None
      }
    }

    struct SyncSchema {
      rows: Table<RowArc, RowPk, SecondaryIndex<RowArc, OptPanicIdx>>,
    }
    impl Default for SyncSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }
    struct SyncTxn {
      rows: radex::TableTxn<RowArc, RowPk, SecondaryIndex<RowArc, OptPanicIdx>>,
    }
    impl Schema for SyncSchema {
      type Txn = SyncTxn;
      fn begin(&self) -> Self::Txn {
        SyncTxn {
          rows: self.rows.begin_table(),
        }
      }
      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = radex::sync::Radex::<SyncSchema>::default();
    let dropped = Arc::new(AtomicBool::new(false));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(
        tx.rows
          .insert(Arc::new(PanicDropRow {
            id: 1,
            panic_on_extract: false,
            panic_on_drop: true,
            dropped: Arc::clone(&dropped),
          }))
          .is_ok()
      );
      let _ = tx.rows.insert(Arc::new(PanicDropRow {
        id: 2,
        panic_on_extract: true,
        panic_on_drop: false,
        dropped: Arc::new(AtomicBool::new(false)),
      }));
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"sync-outer-phase2-boom")
    );
    assert!(dropped.load(Ordering::SeqCst));
    assert!(db.read().rows.is_empty());
  }

  // Unsync Radex under `std`: implicit drop during active Phase 2 unwind must likewise suppress
  // a secondary staged-row destructor panic instead of aborting the process.
  {
    struct UnsyncPanicDropRow {
      id: u64,
      panic_on_extract: bool,
      panic_on_drop: bool,
      dropped: Arc<AtomicBool>,
    }

    impl Drop for UnsyncPanicDropRow {
      fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
        if self.panic_on_drop {
          panic!("unsync-staged-row-drop-boom");
        }
      }
    }

    type RowRc = Rc<UnsyncPanicDropRow>;

    struct RowPk;
    impl PrimaryKey<RowRc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowRc) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct OptPanicIdx;
    impl KeyExtractor<RowRc> for OptPanicIdx {
      const NAME: &'static str = "unsync_unwind.opt_panic";
      const ALLOW_MISSING: bool = true;
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowRc) -> Option<Self::Ref<'_>> {
        if row.panic_on_extract {
          panic!("unsync-outer-phase2-boom");
        }
        None
      }
    }

    struct UnsyncSchema {
      rows: unsync::Table<RowRc, RowPk, unsync::SecondaryIndex<RowRc, OptPanicIdx>>,
    }
    impl Clone for UnsyncSchema {
      fn clone(&self) -> Self {
        Self {
          rows: self.rows.clone(),
        }
      }
    }
    impl Default for UnsyncSchema {
      fn default() -> Self {
        Self {
          rows: unsync::Table::new(),
        }
      }
    }
    struct UnsyncTxn {
      rows: unsync::TableTxn<RowRc, RowPk, unsync::SecondaryIndex<RowRc, OptPanicIdx>>,
    }
    impl Schema for UnsyncSchema {
      type Txn = UnsyncTxn;
      fn begin(&self) -> Self::Txn {
        UnsyncTxn {
          rows: self.rows.begin_table(),
        }
      }
      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: unsync::Table::commit_table(&mut txn.rows),
        }
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = unsync::Radex::<UnsyncSchema>::default();
    let dropped = Arc::new(AtomicBool::new(false));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(
        tx.rows
          .insert(Rc::new(UnsyncPanicDropRow {
            id: 1,
            panic_on_extract: false,
            panic_on_drop: true,
            dropped: Arc::clone(&dropped),
          }))
          .is_ok()
      );
      let _ = tx.rows.insert(Rc::new(UnsyncPanicDropRow {
        id: 2,
        panic_on_extract: true,
        panic_on_drop: false,
        dropped: Arc::new(AtomicBool::new(false)),
      }));
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"unsync-outer-phase2-boom")
    );
    assert!(dropped.load(Ordering::SeqCst));
    assert!(db.snapshot().rows.is_empty());
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_panicking_index_or_second_table_commit_unlocks_before_dropping_rows() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct ReentrantRow {
      id: u64,
      db: Weak<radex::sync::Radex<TwoTableCommitSchema>>,
      drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.upgrade() {
          // Deadlocks if triggered while the outer writer mutex is still held.
          let tx = db.write();
          tx.abort();
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<ReentrantRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    #[derive(Clone, Default)]
    struct PanickingCommitIndex {
      should_panic: Arc<AtomicBool>,
    }

    impl radex::TableIndex<RowArc, RowPk> for PanickingCommitIndex {
      type Txn = Self;

      fn begin(&self) -> Self::Txn {
        self.clone()
      }

      fn validate_insert(_txn: &Self::Txn, _pk: &[u8], _row: &RowArc) -> Result<(), radex::Error> {
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[u8],
        _old: &RowArc,
        _new: &RowArc,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[u8], _row: &RowArc) {}

      fn apply_update(_txn: &mut Self::Txn, _pk: &[u8], _old: &RowArc, _new: &RowArc) {}

      fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &RowArc) {}

      fn commit(txn: &mut Self::Txn) -> Self {
        if txn.should_panic.load(Ordering::SeqCst) {
          panic!("custom-index-commit-boom");
        }
        txn.clone()
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct TwoTableCommitSchema {
      first: Table<RowArc, RowPk>,
      second: Table<RowArc, RowPk, PanickingCommitIndex>,
    }

    struct TwoTableCommitTxn {
      first: radex::TableTxn<RowArc, RowPk>,
      second: radex::TableTxn<RowArc, RowPk, PanickingCommitIndex>,
    }

    impl Schema for TwoTableCommitSchema {
      type Txn = TwoTableCommitTxn;

      fn begin(&self) -> Self::Txn {
        TwoTableCommitTxn {
          first: self.first.begin_table(),
          second: self.second.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          first: Table::commit_table(&mut txn.first),
          second: Table::commit_table(&mut txn.second),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.first.notify_table_changes_since(&old.first);
        self.second.notify_table_changes_since(&old.second);
      }
    }

    let should_panic = Arc::new(AtomicBool::new(false));
    let db = Arc::new(radex::sync::Radex::new(TwoTableCommitSchema {
      first: Table::new(),
      second: Table::with_indexes(PanickingCommitIndex {
        should_panic: Arc::clone(&should_panic),
      }),
    }));
    let drops = Arc::new(AtomicUsize::new(0));
    let mk = |id: u64| {
      Arc::new(ReentrantRow {
        id,
        db: Arc::downgrade(&db),
        drops: Arc::clone(&drops),
      })
    };

    // Case A: panicking custom TableIndex::commit after clearing a transaction-only row must
    // unlock the writer mutex before dropping deferred rows.
    should_panic.store(true, Ordering::SeqCst);
    let res_a = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(tx.second.insert(mk(1)).is_ok());
      assert_eq!(tx.second.clear(), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 0);
      tx.commit();
    }));
    assert_eq!(
      res_a.unwrap_err().downcast_ref::<&str>(),
      Some(&"custom-index-commit-boom")
    );
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(db.read().second.is_empty());

    // Case B: first table commits both live and cleared transaction-only rows, then second table's
    // commit panics; neither table may drop rows while the writer mutex is still held.
    let res_b = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(tx.first.insert(mk(10)).is_ok());
      assert!(tx.first.insert(mk(11)).is_ok());
      assert_eq!(tx.first.clear(), 2);
      assert!(tx.first.insert(mk(12)).is_ok());
      assert!(tx.second.insert(mk(20)).is_ok());
      assert_eq!(tx.second.clear(), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 1);
      tx.commit();
    }));
    assert_eq!(
      res_b.unwrap_err().downcast_ref::<&str>(),
      Some(&"custom-index-commit-boom")
    );
    assert_eq!(drops.load(Ordering::SeqCst), 5);
    assert!(db.read().first.is_empty());
    assert!(db.read().second.is_empty());

    // Follow-up normal commit succeeds once the panic trigger is disabled.
    should_panic.store(false, Ordering::SeqCst);
    {
      let mut tx = db.write();
      assert!(tx.first.insert(mk(30)).is_ok());
      assert!(tx.second.insert(mk(31)).is_ok());
      tx.commit();
    }
    assert_eq!(db.read().first.len(), 1);
    assert_eq!(db.read().second.len(), 1);

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("panicking index/table commit deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn minimal_manual_schema_without_extra_hooks_defers_drops_past_unlock() {
  use core::sync::atomic::{AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct ReentrantRow {
      id: u64,
      panic_on_extract: bool,
      db: Weak<radex::sync::Radex<MinimalSchema>>,
      drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.upgrade() {
          let tx = db.write();
          tx.abort();
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<ReentrantRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct OptPanicIdx;
    impl KeyExtractor<RowArc> for OptPanicIdx {
      const NAME: &'static str = "minimal.opt_panic";
      const ALLOW_MISSING: bool = true;
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Option<Self::Ref<'_>> {
        if row.panic_on_extract {
          panic!("minimal-phase2-boom");
        }
        None
      }
    }

    struct MinimalSchema {
      rows: Table<RowArc, RowPk, SecondaryIndex<RowArc, OptPanicIdx>>,
    }

    impl Default for MinimalSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct MinimalTxn {
      rows: radex::TableTxn<RowArc, RowPk, SecondaryIndex<RowArc, OptPanicIdx>>,
    }

    // Minimal Schema implementing only `begin`, `commit(&mut Self::Txn)`, and watch notification.
    impl Schema for MinimalSchema {
      type Txn = MinimalTxn;

      fn begin(&self) -> Self::Txn {
        MinimalTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<MinimalSchema>::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let mk = |id: u64, panic_on_extract: bool| {
      Arc::new(ReentrantRow {
        id,
        panic_on_extract,
        db: Arc::downgrade(&db),
        drops: Arc::clone(&drops),
      })
    };

    // 1. Normal commit after insert + clear defers row drop until after unlock.
    {
      let mut tx = db.write();
      assert!(tx.rows.insert(mk(1, false)).is_ok());
      assert_eq!(tx.rows.clear(), 1);
      assert_eq!(drops.load(Ordering::SeqCst), 0);
      tx.commit();
      assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    // 2. Committing after a caught Phase 2 panic unlocks before dropping staged and pending rows.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(tx.rows.insert(mk(2, false)).is_ok());
      let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(3, true));
      }));
      assert_eq!(drops.load(Ordering::SeqCst), 1);
      tx.commit();
    }));
    assert!(res.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("minimal manual schema deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn inline_cheap_clone_rows_never_drop_under_writer_lock_across_all_indexes() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  use radex::UniqueIndex;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct InlineRow {
      id: u64,
      code: u64,
      group: &'static str,
      tag_a: &'static str,
      tag_b: &'static str,
      db: Weak<radex::sync::Radex<InlineSchema>>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_during_mutation: Arc<AtomicUsize>,
      total_drops: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for InlineRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InlineRow")
          .field("id", &self.id)
          .field("code", &self.code)
          .field("group", &self.group)
          .finish()
      }
    }

    impl Clone for InlineRow {
      fn clone(&self) -> Self {
        Self {
          id: self.id,
          code: self.code,
          group: self.group,
          tag_a: self.tag_a,
          tag_b: self.tag_b,
          db: Weak::clone(&self.db),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_during_mutation: Arc::clone(&self.dropped_during_mutation),
          total_drops: Arc::clone(&self.total_drops),
        }
      }
    }

    impl CheapClone for InlineRow {}

    impl Drop for InlineRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_during_mutation.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          // Deadlocks if any index drops an inline row clone while writer mutex is held.
          let tx = db.write();
          tx.abort();
        }
        self.total_drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    struct InlinePk;
    impl PrimaryKey<InlineRow> for InlinePk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &InlineRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct ByCode;
    impl KeyExtractor<InlineRow> for ByCode {
      const NAME: &'static str = "inline.code";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &InlineRow) -> Option<Self::Ref<'_>> {
        Some(&row.code)
      }
    }

    struct ByGroup;
    impl KeyExtractor<InlineRow> for ByGroup {
      const NAME: &'static str = "inline.group";
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &InlineRow) -> Option<Self::Ref<'_>> {
        Some(row.group)
      }
    }

    struct ByTags;
    impl MultiKeyExtractor<InlineRow> for ByTags {
      const NAME: &'static str = "inline.tags";
      type Key = str;
      type Ref<'a> = &'a str;
      type Iter<'a> = core::array::IntoIter<&'a str, 2>;
      fn extract(row: &InlineRow) -> Self::Iter<'_> {
        [row.tag_a, row.tag_b].into_iter()
      }
    }

    type InlineIndexes = (
      UniqueIndex<InlineRow, ByCode>,
      SecondaryIndex<InlineRow, ByGroup>,
      MultiIndex<InlineRow, ByTags>,
    );

    struct InlineSchema {
      rows: Table<InlineRow, InlinePk, InlineIndexes>,
    }

    impl Default for InlineSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct InlineTxn {
      rows: radex::TableTxn<InlineRow, InlinePk, InlineIndexes>,
    }

    impl Schema for InlineSchema {
      type Txn = InlineTxn;

      fn begin(&self) -> Self::Txn {
        InlineTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<InlineSchema>::default());
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_during_mutation = Arc::new(AtomicUsize::new(0));
    let total_drops = Arc::new(AtomicUsize::new(0));

    let mk = |id: u64, code: u64, group: &'static str, tag_a: &'static str, tag_b: &'static str| {
      InlineRow {
        id,
        code,
        group,
        tag_a,
        tag_b,
        db: Arc::downgrade(&db),
        mutating_under_lock: Arc::clone(&mutating_under_lock),
        dropped_during_mutation: Arc::clone(&dropped_during_mutation),
        total_drops: Arc::clone(&total_drops),
      }
    };

    // 1. Same-txn Single -> Small(2) -> Single(1) -> Empty lifecycle across all 3 index types.
    {
      let mut caller_returned = Vec::new();
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      assert!(
        tx.rows
          .insert(mk(1, 1001, "solo", "shared", "a"))
          .unwrap()
          .is_none()
      );
      caller_returned.extend(tx.rows.insert(mk(1, 1002, "solo", "shared", "b")).unwrap());
      assert!(
        tx.rows
          .insert(mk(2, 1003, "solo", "shared", "c"))
          .unwrap()
          .is_none()
      );
      caller_returned.extend(tx.rows.insert(mk(2, 1004, "solo", "shared", "d")).unwrap());
      caller_returned.extend(tx.rows.remove(&2u64));
      caller_returned.extend(tx.rows.remove(&1u64));
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
      drop(caller_returned);
    }
    assert_eq!(dropped_during_mutation.load(Ordering::SeqCst), 0);
    assert!(db.read().rows.is_empty());

    // 2. Populate 66 rows into one bucket ("hot" / "shared"), promoting Small -> Tree (> 64).
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      for id in 1..=66u64 {
        let tag_b = if id.is_multiple_of(2) { "even" } else { "odd" };
        assert!(
          tx.rows
            .insert(mk(id, id, "hot", "shared", tag_b))
            .unwrap()
            .is_none()
        );
      }
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
    }
    assert_eq!(dropped_during_mutation.load(Ordering::SeqCst), 0);
    assert_eq!(db.read().rows.len(), 66);

    // 3. Shared-with-base + unique-in-txn updates, removes, and Tree -> Small demotion (<= 16).
    {
      let mut caller_returned = Vec::new();
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      // Shared Tree replace + UniqueIndex key change + MultiIndex tag swap.
      caller_returned.extend(
        tx.rows
          .insert(mk(10, 10_010, "hot", "shared", "v2"))
          .unwrap(),
      );
      // Second replace on now-unique Tree/UniqueIndex path.
      caller_returned.extend(
        tx.rows
          .insert(mk(10, 10_011, "hot", "shared", "v3"))
          .unwrap(),
      );
      // Move row 20 out of Tree bucket into a fresh Single bucket.
      caller_returned.extend(
        tx.rows
          .insert(mk(20, 10_020, "cold", "moved", "v2"))
          .unwrap(),
      );
      // Transaction-only insert, replace, and remove inside Tree bucket.
      assert!(
        tx.rows
          .insert(mk(100, 10_100, "hot", "shared", "tmp"))
          .unwrap()
          .is_none()
      );
      caller_returned.extend(
        tx.rows
          .insert(mk(100, 10_101, "hot", "shared", "tmp2"))
          .unwrap(),
      );
      caller_returned.extend(tx.rows.remove(&100u64));
      // Demote "hot" Tree (65 rows) -> Small (<= 16 rows) via remove_where.
      assert_eq!(tx.rows.remove_where(|r| r.id > 16 && r.id != 20), 49);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
      drop(caller_returned);
    }
    assert_eq!(dropped_during_mutation.load(Ordering::SeqCst), 0);
    assert_eq!(db.read().rows.len(), 17);
    assert_eq!(db.read().rows.indexes().1.count_exact("hot"), 16);
    assert_eq!(db.read().rows.indexes().1.count_exact("cold"), 1);

    // 4. Shared Small remove_prefix and clear all remaining rows.
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      assert_eq!(tx.rows.remove_prefix(&1u64), 1);
      assert_eq!(tx.rows.clear(), 16);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
    }
    assert_eq!(dropped_during_mutation.load(Ordering::SeqCst), 0);
    assert!(total_drops.load(Ordering::SeqCst) > 0);
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("inline CheapClone row destructor deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[test]
fn committed_table_and_index_txns_panic_cleanly_on_reuse() {
  use radex::{MultiIndex, MultiKeyExtractor, TableIndex, UniqueIndex};

  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct SmallRow {
    id: u64,
    code: u64,
    group: u64,
  }
  impl CheapClone for SmallRow {}

  struct SmallPk;
  impl PrimaryKey<SmallRow> for SmallPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &SmallRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct SmallCode;
  impl KeyExtractor<SmallRow> for SmallCode {
    const NAME: &'static str = "small.code";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &SmallRow) -> Option<Self::Ref<'_>> {
      Some(&row.code)
    }
  }

  struct SmallGroup;
  impl KeyExtractor<SmallRow> for SmallGroup {
    const NAME: &'static str = "small.group";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &SmallRow) -> Option<Self::Ref<'_>> {
      Some(&row.group)
    }
  }

  struct SmallTags;
  impl MultiKeyExtractor<SmallRow> for SmallTags {
    const NAME: &'static str = "small.tags";
    type Key = u64;
    type Ref<'a> = &'a u64;
    type Iter<'a> = core::iter::Once<&'a u64>;
    fn extract(row: &SmallRow) -> Self::Iter<'_> {
      core::iter::once(&row.group)
    }
  }

  let sample = SmallRow {
    id: 1,
    code: 10,
    group: 100,
  };
  let sample_pk = 1u64.to_be_bytes();

  // Sync Table (clean and dirty): second commit_table and any post-commit access panic cleanly.
  let table = Table::<SmallRow, SmallPk>::new();
  let mut clean_tx = table.txn();
  let _ = Table::commit_table(&mut clean_tx);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Table::commit_table(
      &mut clean_tx
    )))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| clean_tx.len())).is_err());

  let mut dirty_tx = table.txn();
  assert!(dirty_tx.insert(sample).unwrap().is_none());
  let committed = Table::commit_table(&mut dirty_tx);
  assert_eq!(committed.len(), 1);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Table::commit_table(
      &mut dirty_tx
    )))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dirty_tx.is_dirty())).is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dirty_tx.get(&1u64))).is_err());
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dirty_tx.insert(sample))).is_err()
  );
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dirty_tx.remove(&1u64))).is_err()
  );
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(
      || dirty_tx.remove_prefix(&1u64)
    ))
    .is_err()
  );
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(
      || dirty_tx.remove_where(|_| true)
    ))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dirty_tx.clear())).is_err());

  // Unsync Table: same post-commit rejection.
  let utable = unsync::Table::<SmallRow, SmallPk>::new();
  let mut utx = utable.txn();
  assert!(utx.insert(sample).unwrap().is_none());
  let ucommitted = unsync::Table::commit_table(&mut utx);
  assert_eq!(ucommitted.len(), 1);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(
      || unsync::Table::commit_table(&mut utx)
    ))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| utx.len())).is_err());

  // Built-in sync and unsync index transactions reject double-commit and post-commit use.
  let mut su =
    <UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::begin(&UniqueIndex::new());
  let _ = <UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::commit(&mut su);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::commit(&mut su)
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| su.trie())).is_err());
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::apply_insert(
        &mut su, &sample_pk, &sample,
      )
    }))
    .is_err()
  );

  let mut ss = <SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::begin(
    &SecondaryIndex::new(),
  );
  let _ = <SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::commit(&mut ss);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::commit(&mut ss)
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ss.trie())).is_err());

  let mut sm =
    <MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::begin(&MultiIndex::new());
  let _ = <MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::commit(&mut sm);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::commit(&mut sm)
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sm.trie())).is_err());

  let mut uu = <unsync::UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::begin(
    &unsync::UniqueIndex::new(),
  );
  let _ =
    <unsync::UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::commit(&mut uu);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <unsync::UniqueIndex<SmallRow, SmallCode> as TableIndex<SmallRow, SmallPk>>::commit(&mut uu)
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| uu.trie())).is_err());

  let mut us =
    <unsync::SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::begin(
      &unsync::SecondaryIndex::new(),
    );
  let _ = <unsync::SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::commit(
    &mut us,
  );
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <unsync::SecondaryIndex<SmallRow, SmallGroup> as TableIndex<SmallRow, SmallPk>>::commit(
        &mut us,
      )
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| us.trie())).is_err());

  let mut um = <unsync::MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::begin(
    &unsync::MultiIndex::new(),
  );
  let _ =
    <unsync::MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::commit(&mut um);
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      <unsync::MultiIndex<SmallRow, SmallTags> as TableIndex<SmallRow, SmallPk>>::commit(&mut um)
    }))
    .is_err()
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| um.trie())).is_err());
}

#[cfg(feature = "std")]
#[test]
fn sync_commit_skips_index_clone_and_unlocks_before_dropping_rows_on_index_commit_panic() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct ReentrantRow {
      id: u64,
      db: Weak<radex::sync::Radex<ClonePanicIdxSchema>>,
      panic_on_clone: Arc<AtomicBool>,
      drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantRow {
      fn drop(&mut self) {
        if let Some(db) = self.db.upgrade() {
          // Temporarily disarm `panic_on_clone` only for this post-unlock `db.write()` probe
          // (which calls `Schema::begin` -> `Idx::clone`), while keeping it armed throughout the
          // outer commit's critical section. Deadlocks if triggered under the writer mutex.
          let prev = self.panic_on_clone.swap(false, Ordering::SeqCst);
          let tx = db.write();
          tx.abort();
          self.panic_on_clone.store(prev, Ordering::SeqCst);
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    type RowArc = Arc<ReentrantRow>;

    struct RowPk;
    impl PrimaryKey<RowArc> for RowPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &RowArc) -> Self::Ref<'_> {
        &row.id
      }
    }

    #[derive(Default)]
    struct PanicOnCloneIndex {
      panic_on_clone: Arc<AtomicBool>,
      panic_on_commit: Arc<AtomicBool>,
    }

    impl Clone for PanicOnCloneIndex {
      fn clone(&self) -> Self {
        if self.panic_on_clone.load(Ordering::SeqCst) {
          panic!("index-clone-commit-boom");
        }
        Self {
          panic_on_clone: Arc::clone(&self.panic_on_clone),
          panic_on_commit: Arc::clone(&self.panic_on_commit),
        }
      }
    }

    struct PanicOnCloneIndexTxn {
      panic_on_clone: Arc<AtomicBool>,
      panic_on_commit: Arc<AtomicBool>,
    }

    impl radex::TableIndex<RowArc, RowPk> for PanicOnCloneIndex {
      type Txn = PanicOnCloneIndexTxn;

      fn begin(&self) -> Self::Txn {
        PanicOnCloneIndexTxn {
          panic_on_clone: Arc::clone(&self.panic_on_clone),
          panic_on_commit: Arc::clone(&self.panic_on_commit),
        }
      }

      fn validate_insert(_txn: &Self::Txn, _pk: &[u8], _row: &RowArc) -> Result<(), radex::Error> {
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[u8],
        _old: &RowArc,
        _new: &RowArc,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[u8], _row: &RowArc) {}

      fn apply_update(_txn: &mut Self::Txn, _pk: &[u8], _old: &RowArc, _new: &RowArc) {}

      fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &RowArc) {}

      fn commit(txn: &mut Self::Txn) -> Self {
        if txn.panic_on_commit.swap(false, Ordering::SeqCst) {
          panic!("index-commit-boom");
        }
        Self {
          panic_on_clone: Arc::clone(&txn.panic_on_clone),
          panic_on_commit: Arc::clone(&txn.panic_on_commit),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct ClonePanicIdxSchema {
      plain: Table<RowArc, RowPk>,
      tricky: Table<RowArc, RowPk, PanicOnCloneIndex>,
    }

    struct ClonePanicIdxTxn {
      plain: radex::TableTxn<RowArc, RowPk>,
      tricky: radex::TableTxn<RowArc, RowPk, PanicOnCloneIndex>,
    }

    impl Schema for ClonePanicIdxSchema {
      type Txn = ClonePanicIdxTxn;

      fn begin(&self) -> Self::Txn {
        ClonePanicIdxTxn {
          plain: self.plain.begin_table(),
          tricky: self.tricky.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          plain: Table::commit_table(&mut txn.plain),
          tricky: Table::commit_table(&mut txn.tricky),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.plain.notify_table_changes_since(&old.plain);
        self.tricky.notify_table_changes_since(&old.tricky);
      }
    }

    let panic_on_clone = Arc::new(AtomicBool::new(false));
    let panic_on_commit = Arc::new(AtomicBool::new(false));
    let db = Arc::new(radex::sync::Radex::new(ClonePanicIdxSchema {
      plain: Table::new(),
      tricky: Table::with_indexes(PanicOnCloneIndex {
        panic_on_clone: Arc::clone(&panic_on_clone),
        panic_on_commit: Arc::clone(&panic_on_commit),
      }),
    }));
    let drops = Arc::new(AtomicUsize::new(0));
    let mk = |id: u64| {
      Arc::new(ReentrantRow {
        id,
        db: Arc::downgrade(&db),
        panic_on_clone: Arc::clone(&panic_on_clone),
        drops: Arc::clone(&drops),
      })
    };

    // Case 1: Dirty `tricky` table with a cleared transaction-only row must NOT invoke `Idx::clone`
    // during `commit_in_place`, and must unlock before dropping the retained row.
    {
      let mut tx = db.write();
      assert!(tx.tricky.insert(mk(1)).is_ok());
      assert_eq!(tx.tricky.clear(), 1);
      panic_on_clone.store(true, Ordering::SeqCst);
      let _ = tx.commit();
    }
    assert!(panic_on_clone.load(Ordering::SeqCst));
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // Case 2: Clean `tricky` table alongside dirty `plain` must NOT invoke `Idx::clone` during
    // `commit_in_place`.
    panic_on_clone.store(false, Ordering::SeqCst);
    {
      let mut tx = db.write();
      assert!(tx.plain.insert(mk(2)).is_ok());
      panic_on_clone.store(true, Ordering::SeqCst);
      let _ = tx.commit();
    }
    assert!(panic_on_clone.load(Ordering::SeqCst));
    assert_eq!(db.read().plain.len(), 1);
    assert!(db.read().tricky.is_empty());

    // Case 3: When `Idx::commit` panics on `tricky` after `plain` already committed a new row,
    // `plain`'s retained primary root keeps its row alive until writer unlock (zero deadlock).
    panic_on_clone.store(false, Ordering::SeqCst);
    let res_commit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(tx.plain.insert(mk(3)).is_ok());
      assert!(tx.tricky.insert(mk(4)).is_ok());
      panic_on_commit.store(true, Ordering::SeqCst);
      let _ = tx.commit();
    }));
    assert_eq!(
      res_commit.unwrap_err().downcast_ref::<&str>(),
      Some(&"index-commit-boom")
    );
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    assert_eq!(db.read().plain.len(), 1);
    assert!(db.read().tricky.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("index commit panic deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn sync_bucket_comparison_and_clone_panics_keep_inline_rows_alive_until_unlock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct FlakyInlineRow {
      id: u64,
      group: &'static str,
      db: Weak<radex::sync::Radex<FlakySchema>>,
      panic_pk_on_id: Arc<AtomicUsize>,
      panic_clone_countdown: Arc<AtomicUsize>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for FlakyInlineRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlakyInlineRow")
          .field("id", &self.id)
          .field("group", &self.group)
          .finish()
      }
    }

    impl Clone for FlakyInlineRow {
      fn clone(&self) -> Self {
        let prev = self.panic_clone_countdown.load(Ordering::SeqCst);
        if prev > 0
          && self
            .panic_clone_countdown
            .compare_exchange(prev, prev - 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
          && prev == 1
        {
          panic!("flaky-inline-clone-boom");
        }
        Self {
          id: self.id,
          group: self.group,
          db: Weak::clone(&self.db),
          panic_pk_on_id: Arc::clone(&self.panic_pk_on_id),
          panic_clone_countdown: Arc::clone(&self.panic_clone_countdown),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
        }
      }
    }

    impl CheapClone for FlakyInlineRow {}

    impl Drop for FlakyInlineRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          // Deadlocks if triggered while writer mutex is still held.
          let tx = db.write();
          tx.abort();
        }
      }
    }

    struct FlakyPk;
    impl PrimaryKey<FlakyInlineRow> for FlakyPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &FlakyInlineRow) -> Self::Ref<'_> {
        if row.panic_pk_on_id.load(Ordering::SeqCst) == row.id as usize {
          panic!("flaky-pk-extract-boom");
        }
        &row.id
      }
    }

    struct FlakyGroup;
    impl KeyExtractor<FlakyInlineRow> for FlakyGroup {
      const NAME: &'static str = "flaky.group";
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &FlakyInlineRow) -> Option<Self::Ref<'_>> {
        Some(row.group)
      }
    }

    struct FlakySchema {
      rows: Table<FlakyInlineRow, FlakyPk, SecondaryIndex<FlakyInlineRow, FlakyGroup>>,
    }

    impl Default for FlakySchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct FlakyTxn {
      rows: radex::TableTxn<FlakyInlineRow, FlakyPk, SecondaryIndex<FlakyInlineRow, FlakyGroup>>,
    }

    impl Schema for FlakySchema {
      type Txn = FlakyTxn;

      fn begin(&self) -> Self::Txn {
        FlakyTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<FlakySchema>::default());
    let panic_pk_on_id = Arc::new(AtomicUsize::new(0));
    let panic_clone_countdown = Arc::new(AtomicUsize::new(0));
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_under_lock = Arc::new(AtomicUsize::new(0));

    let mk = |id: u64, group: &'static str| FlakyInlineRow {
      id,
      group,
      db: Arc::downgrade(&db),
      panic_pk_on_id: Arc::clone(&panic_pk_on_id),
      panic_clone_countdown: Arc::clone(&panic_clone_countdown),
      mutating_under_lock: Arc::clone(&mutating_under_lock),
      dropped_under_lock: Arc::clone(&dropped_under_lock),
    };

    // Case 1: Single bucket comparison panic on insert (existing row's Pk::extract panics).
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      assert!(tx.rows.insert(mk(1, "solo")).unwrap().is_none());
      panic_pk_on_id.store(1, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(2, "solo"));
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-pk-extract-boom")
      );
      panic_pk_on_id.store(0, Ordering::SeqCst);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

    // Case 2: Shared Small bucket mid-copy CheapClone panic on insert and remove.
    {
      let mut tx = db.write();
      for id in 1..=6u64 {
        assert!(tx.rows.insert(mk(id, "small")).unwrap().is_none());
      }
      tx.commit();
    }
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      // 1st clone is incoming row into pending_row, 2nd & 3rd clone rows[0..2], 4th panics!
      panic_clone_countdown.store(4, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(10, "small"));
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-inline-clone-boom")
      );
      panic_clone_countdown.store(0, Ordering::SeqCst);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      // Clones rows[0..2] into scratch, then panics on row[2] while copying shared Small bucket.
      panic_clone_countdown.store(3, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.remove(&5u64);
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-inline-clone-boom")
      );
      panic_clone_countdown.store(0, Ordering::SeqCst);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

    // Case 3: Shared Tree (> 64 rows) mid-copy CheapClone panic on insert & remove.
    {
      let mut tx = db.write();
      for id in 101..=166u64 {
        assert!(tx.rows.insert(mk(id, "tree")).unwrap().is_none());
      }
      tx.commit();
    }
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      panic_clone_countdown.store(5, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(200, "tree"));
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-inline-clone-boom")
      );
      panic_clone_countdown.store(0, Ordering::SeqCst);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      panic_clone_countdown.store(4, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.remove(&133u64);
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-inline-clone-boom")
      );
      panic_clone_countdown.store(0, Ordering::SeqCst);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

    // Clean out DB before teardown.
    {
      let mut tx = db.write();
      let _ = tx.rows.clear();
      tx.commit();
    }
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("bucket comparison/clone panic deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn sync_indexed_remove_prefix_panic_drops_zero_rows_under_writer_lock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct PrefixInlineRow {
      key: &'static str,
      panic_on_remove: bool,
      db: Weak<radex::sync::Radex<PrefixSchema>>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for PrefixInlineRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PrefixInlineRow")
          .field("key", &self.key)
          .finish()
      }
    }

    impl Clone for PrefixInlineRow {
      fn clone(&self) -> Self {
        Self {
          key: self.key,
          panic_on_remove: self.panic_on_remove,
          db: Weak::clone(&self.db),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
        }
      }
    }

    impl CheapClone for PrefixInlineRow {}

    impl Drop for PrefixInlineRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          let tx = db.write();
          tx.abort();
        }
      }
    }

    struct PrefixPk;
    impl PrimaryKey<PrefixInlineRow> for PrefixPk {
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &PrefixInlineRow) -> Self::Ref<'_> {
        row.key
      }
    }

    #[derive(Clone, Default)]
    struct PanicOnRemoveIndex;

    impl radex::TableIndex<PrefixInlineRow, PrefixPk> for PanicOnRemoveIndex {
      type Txn = ();

      fn begin(&self) -> Self::Txn {}

      fn validate_insert(
        _txn: &Self::Txn,
        _pk: &[char],
        _row: &PrefixInlineRow,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[char],
        _old: &PrefixInlineRow,
        _new: &PrefixInlineRow,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[char], _row: &PrefixInlineRow) {}

      fn apply_update(
        _txn: &mut Self::Txn,
        _pk: &[char],
        _old: &PrefixInlineRow,
        _new: &PrefixInlineRow,
      ) {
      }

      fn remove(_txn: &mut Self::Txn, _pk: &[char], old: &PrefixInlineRow) {
        if old.panic_on_remove {
          panic!("remove-prefix-idx-boom");
        }
      }

      fn commit(_txn: &mut Self::Txn) -> Self {
        Self
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct PrefixSchema {
      rows: Table<PrefixInlineRow, PrefixPk, PanicOnRemoveIndex>,
    }

    impl Default for PrefixSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct PrefixTxn {
      rows: radex::TableTxn<PrefixInlineRow, PrefixPk, PanicOnRemoveIndex>,
    }

    impl Schema for PrefixSchema {
      type Txn = PrefixTxn;

      fn begin(&self) -> Self::Txn {
        PrefixTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<PrefixSchema>::default());
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_under_lock = Arc::new(AtomicUsize::new(0));
    let mk = |key: &'static str, panic_on_remove: bool| PrefixInlineRow {
      key,
      panic_on_remove,
      db: Arc::downgrade(&db),
      mutating_under_lock: Arc::clone(&mutating_under_lock),
      dropped_under_lock: Arc::clone(&dropped_under_lock),
    };

    let mut tx = db.write();
    mutating_under_lock.store(true, Ordering::SeqCst);
    assert!(tx.rows.insert(mk("p/1", false)).unwrap().is_none());
    assert!(tx.rows.insert(mk("p/2", true)).unwrap().is_none());
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let _ = tx.rows.remove_prefix("p/");
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"remove-prefix-idx-boom")
    );
    mutating_under_lock.store(false, Ordering::SeqCst);
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
    tx.abort();

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("indexed remove_prefix panic deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn sync_clean_validation_rejection_and_panic_defer_candidate_txn_until_unlock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct CandRow {
      id: u64,
      code: u64,
    }
    impl CheapClone for CandRow {}

    struct CandPk;
    impl PrimaryKey<CandRow> for CandPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &CandRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct CandCode;
    impl KeyExtractor<CandRow> for CandCode {
      const NAME: &'static str = "cand.code";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &CandRow) -> Option<Self::Ref<'_>> {
        Some(&row.code)
      }
    }

    struct ReentrantCandTxn {
      db: Weak<radex::sync::Radex<CandSchema>>,
      panic_on_validate: Arc<AtomicBool>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      candidate_drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantCandTxn {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          // Deadlocks if triggered while the outer writer mutex is still held.
          let tx = db.write();
          tx.abort();
        }
        self.candidate_drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    #[derive(Clone)]
    struct ReentrantCandIndex {
      db: Weak<radex::sync::Radex<CandSchema>>,
      panic_on_validate: Arc<AtomicBool>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      candidate_drops: Arc<AtomicUsize>,
    }

    impl radex::TableIndex<CandRow, CandPk> for ReentrantCandIndex {
      type Txn = ReentrantCandTxn;
      const SUPPORTS_CLEAN_VALIDATION: bool = false;

      fn begin(&self) -> Self::Txn {
        ReentrantCandTxn {
          db: Weak::clone(&self.db),
          panic_on_validate: Arc::clone(&self.panic_on_validate),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
          candidate_drops: Arc::clone(&self.candidate_drops),
        }
      }

      fn validate_insert(txn: &Self::Txn, _pk: &[u8], _row: &CandRow) -> Result<(), radex::Error> {
        if txn.panic_on_validate.swap(false, Ordering::SeqCst) {
          panic!("candidate-validate-boom");
        }
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[u8],
        _old: &CandRow,
        _new: &CandRow,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[u8], _row: &CandRow) {}

      fn apply_update(_txn: &mut Self::Txn, _pk: &[u8], _old: &CandRow, _new: &CandRow) {}

      fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &CandRow) {}

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          db: Weak::clone(&txn.db),
          panic_on_validate: Arc::clone(&txn.panic_on_validate),
          mutating_under_lock: Arc::clone(&txn.mutating_under_lock),
          dropped_under_lock: Arc::clone(&txn.dropped_under_lock),
          candidate_drops: Arc::clone(&txn.candidate_drops),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    type CandIndexes = (radex::UniqueIndex<CandRow, CandCode>, ReentrantCandIndex);

    struct CandSchema {
      rows: Table<CandRow, CandPk, CandIndexes>,
    }

    struct CandTxn {
      rows: radex::TableTxn<CandRow, CandPk, CandIndexes>,
    }

    impl Schema for CandSchema {
      type Txn = CandTxn;

      fn begin(&self) -> Self::Txn {
        CandTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let panic_on_validate = Arc::new(AtomicBool::new(false));
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_under_lock = Arc::new(AtomicUsize::new(0));
    let candidate_drops = Arc::new(AtomicUsize::new(0));

    let db = Arc::new_cyclic(|weak| {
      radex::sync::Radex::new(CandSchema {
        rows: Table::with_indexes((
          radex::UniqueIndex::new(),
          ReentrantCandIndex {
            db: Weak::clone(weak),
            panic_on_validate: Arc::clone(&panic_on_validate),
            mutating_under_lock: Arc::clone(&mutating_under_lock),
            dropped_under_lock: Arc::clone(&dropped_under_lock),
            candidate_drops: Arc::clone(&candidate_drops),
          },
        )),
      })
    });

    // Seed row 1 with code 100.
    {
      let mut tx = db.write();
      assert!(
        tx.rows
          .insert(CandRow { id: 1, code: 100 })
          .unwrap()
          .is_none()
      );
      tx.commit();
    }
    assert_eq!(candidate_drops.swap(0, Ordering::SeqCst), 1);

    // On a clean table: ordinary duplicate rejection, caught validation panic, then valid retry
    // must all retain candidate index transactions until writer unlock.
    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);

      let err = tx.rows.insert(CandRow { id: 2, code: 100 }).unwrap_err();
      assert_eq!(err.into_row(), CandRow { id: 2, code: 100 });
      assert!(!tx.rows.is_dirty());
      assert_eq!(candidate_drops.load(Ordering::SeqCst), 0);

      panic_on_validate.store(true, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(CandRow { id: 3, code: 300 });
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"candidate-validate-boom")
      );
      assert!(!tx.rows.is_dirty());
      assert_eq!(candidate_drops.load(Ordering::SeqCst), 0);

      assert!(
        tx.rows
          .insert(CandRow { id: 4, code: 400 })
          .unwrap()
          .is_none()
      );
      assert!(tx.rows.is_dirty());
      assert_eq!(candidate_drops.load(Ordering::SeqCst), 0);

      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
    assert_eq!(candidate_drops.load(Ordering::SeqCst), 3);
    assert_eq!(db.read().rows.len(), 2);
    assert_eq!(
      db.read().rows.get(&4u64),
      Some(&CandRow { id: 4, code: 400 })
    );

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("clean-validation candidate drop deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn sync_phase1_key_and_validation_panics_defer_incoming_row_until_unlock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct Phase1Row {
      id: u64,
      panic_pk: bool,
      panic_validate: bool,
      db: Weak<radex::sync::Radex<Phase1Schema>>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      total_drops: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for Phase1Row {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Phase1Row").field("id", &self.id).finish()
      }
    }

    impl Clone for Phase1Row {
      fn clone(&self) -> Self {
        Self {
          id: self.id,
          panic_pk: self.panic_pk,
          panic_validate: self.panic_validate,
          db: Weak::clone(&self.db),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
          total_drops: Arc::clone(&self.total_drops),
        }
      }
    }

    impl CheapClone for Phase1Row {}

    impl Drop for Phase1Row {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          // Deadlocks if triggered while the outer writer mutex is still held.
          let tx = db.write();
          tx.abort();
        }
        self.total_drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    struct Phase1Pk;
    impl PrimaryKey<Phase1Row> for Phase1Pk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &Phase1Row) -> Self::Ref<'_> {
        if row.panic_pk {
          panic!("phase1-pk-boom");
        }
        &row.id
      }
    }

    #[derive(Default, Clone)]
    struct Phase1Index;

    impl radex::TableIndex<Phase1Row, Phase1Pk> for Phase1Index {
      type Txn = ();
      const SUPPORTS_CLEAN_VALIDATION: bool = true;

      fn begin(&self) -> Self::Txn {}

      fn validate_insert_clean(&self, _pk: &[u8], row: &Phase1Row) -> Result<(), radex::Error> {
        if row.panic_validate {
          panic!("phase1-validate-clean-boom");
        }
        Ok(())
      }

      fn validate_insert(
        _txn: &Self::Txn,
        _pk: &[u8],
        row: &Phase1Row,
      ) -> Result<(), radex::Error> {
        if row.panic_validate {
          panic!("phase1-validate-dirty-boom");
        }
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[u8],
        _old: &Phase1Row,
        _new: &Phase1Row,
      ) -> Result<(), radex::Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[u8], _row: &Phase1Row) {}

      fn apply_update(_txn: &mut Self::Txn, _pk: &[u8], _old: &Phase1Row, _new: &Phase1Row) {}

      fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &Phase1Row) {}

      fn commit(_txn: &mut Self::Txn) -> Self {
        Self
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct Phase1Schema {
      rows: Table<Phase1Row, Phase1Pk, Phase1Index>,
    }

    impl Default for Phase1Schema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct Phase1Txn {
      rows: radex::TableTxn<Phase1Row, Phase1Pk, Phase1Index>,
    }

    impl Schema for Phase1Schema {
      type Txn = Phase1Txn;

      fn begin(&self) -> Self::Txn {
        Phase1Txn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<Phase1Schema>::default());
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_under_lock = Arc::new(AtomicUsize::new(0));
    let total_drops = Arc::new(AtomicUsize::new(0));
    let mk = |id: u64, panic_pk: bool, panic_validate: bool| Phase1Row {
      id,
      panic_pk,
      panic_validate,
      db: Arc::downgrade(&db),
      mutating_under_lock: Arc::clone(&mutating_under_lock),
      dropped_under_lock: Arc::clone(&dropped_under_lock),
      total_drops: Arc::clone(&total_drops),
    };

    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);

      let res_pk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(1, true, false));
      }));
      assert_eq!(
        res_pk.unwrap_err().downcast_ref::<&str>(),
        Some(&"phase1-pk-boom")
      );
      assert!(!tx.rows.is_dirty());
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      let res_clean_val = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(2, false, true));
      }));
      assert_eq!(
        res_clean_val.unwrap_err().downcast_ref::<&str>(),
        Some(&"phase1-validate-clean-boom")
      );
      assert!(!tx.rows.is_dirty());
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      assert!(tx.rows.insert(mk(3, false, false)).unwrap().is_none());
      assert!(tx.rows.is_dirty());
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      let res_dirty_val = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(4, false, true));
      }));
      assert_eq!(
        res_dirty_val.unwrap_err().downcast_ref::<&str>(),
        Some(&"phase1-validate-dirty-boom")
      );
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      assert!(tx.rows.insert(mk(5, false, false)).unwrap().is_none());
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.commit();
    }

    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
    assert_eq!(total_drops.load(Ordering::SeqCst), 3);
    assert_eq!(db.read().rows.len(), 2);

    {
      let mut tx = db.write();
      assert_eq!(tx.rows.clear(), 2);
      tx.commit();
    }
    assert_eq!(total_drops.load(Ordering::SeqCst), 5);
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("phase-1 incoming row drop deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn final_snapshot_release_isolates_primary_and_index_drop_panics_subprocess() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

  const CHILD_ENV: &str = "RADEX_TEST_SNAPSHOT_DROP_CHILD";

  if let Ok(mode) = std::env::var(CHILD_ENV) {
    struct ArmedRow {
      id: u64,
      code: u64,
      code2: u64,
      copy_id: usize,
      next_copy_id: Arc<AtomicUsize>,
      armed_a: Arc<AtomicUsize>,
      armed_b: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for ArmedRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArmedRow")
          .field("id", &self.id)
          .field("code", &self.code)
          .field("code2", &self.code2)
          .field("copy_id", &self.copy_id)
          .finish()
      }
    }

    impl Clone for ArmedRow {
      fn clone(&self) -> Self {
        let copy_id = self.next_copy_id.fetch_add(1, Ordering::SeqCst);
        Self {
          id: self.id,
          code: self.code,
          code2: self.code2,
          copy_id,
          next_copy_id: Arc::clone(&self.next_copy_id),
          armed_a: Arc::clone(&self.armed_a),
          armed_b: Arc::clone(&self.armed_b),
        }
      }
    }

    impl CheapClone for ArmedRow {}

    impl Drop for ArmedRow {
      fn drop(&mut self) {
        let id = self.copy_id;
        if id != 0
          && (id == self.armed_a.load(Ordering::SeqCst)
            || id == self.armed_b.load(Ordering::SeqCst))
        {
          panic!("armed-snapshot-copy-{id}");
        }
      }
    }

    struct ArmedPk;
    impl PrimaryKey<ArmedRow> for ArmedPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &ArmedRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct ArmedCode;
    impl KeyExtractor<ArmedRow> for ArmedCode {
      const NAME: &'static str = "armed.code";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &ArmedRow) -> Option<Self::Ref<'_>> {
        Some(&row.code)
      }
    }

    struct ArmedCode2;
    impl KeyExtractor<ArmedRow> for ArmedCode2 {
      const NAME: &'static str = "armed.code2";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &ArmedRow) -> Option<Self::Ref<'_>> {
        Some(&row.code2)
      }
    }

    let next_copy_id = Arc::new(AtomicUsize::new(1));
    let armed_a = Arc::new(AtomicUsize::new(0));
    let armed_b = Arc::new(AtomicUsize::new(0));
    let mk_row = || ArmedRow {
      id: 1,
      code: 10,
      code2: 20,
      copy_id: next_copy_id.fetch_add(1, Ordering::SeqCst),
      next_copy_id: Arc::clone(&next_copy_id),
      armed_a: Arc::clone(&armed_a),
      armed_b: Arc::clone(&armed_b),
    };

    match mode.as_str() {
      "sync" => {
        struct SyncArmedSchema {
          rows: Table<ArmedRow, ArmedPk, radex::UniqueIndex<ArmedRow, ArmedCode>>,
        }

        impl Default for SyncArmedSchema {
          fn default() -> Self {
            Self { rows: Table::new() }
          }
        }

        struct SyncArmedTxn {
          rows: radex::TableTxn<ArmedRow, ArmedPk, radex::UniqueIndex<ArmedRow, ArmedCode>>,
        }

        impl Schema for SyncArmedSchema {
          type Txn = SyncArmedTxn;

          fn begin(&self) -> Self::Txn {
            SyncArmedTxn {
              rows: self.rows.begin_table(),
            }
          }

          fn commit(txn: &mut Self::Txn) -> Self {
            Self {
              rows: Table::commit_table(&mut txn.rows),
            }
          }

          #[cfg(feature = "watch")]
          fn notify_changes_since(&self, old: &Self) {
            self.rows.notify_table_changes_since(&old.rows);
          }
        }

        let db = radex::sync::Radex::<SyncArmedSchema>::default();
        {
          let mut tx = db.write();
          assert!(tx.rows.insert(mk_row()).unwrap().is_none());
          tx.commit();
        }
        let (primary_copy, index_copy) = {
          let snap = db.read();
          (
            snap.rows.get(&1u64).unwrap().copy_id,
            snap.rows.indexes().get(&10u64).unwrap().copy_id,
          )
        };
        assert_ne!(primary_copy, index_copy);
        armed_a.store(primary_copy, Ordering::SeqCst);
        armed_b.store(index_copy, Ordering::SeqCst);

        let deferred_ran = Arc::new(AtomicBool::new(false));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          assert_eq!(tx.rows.clear(), 1);
          let flag = Arc::clone(&deferred_ran);
          tx.defer(move || flag.store(true, Ordering::SeqCst));
          let _ = tx.commit();
        }));
        assert!(res.is_err());
        assert!(deferred_ran.load(Ordering::SeqCst));
        assert!(db.read().rows.is_empty());
      }
      "unsync" => {
        struct UnsyncArmedSchema {
          rows: unsync::Table<ArmedRow, ArmedPk, unsync::UniqueIndex<ArmedRow, ArmedCode>>,
        }

        impl Default for UnsyncArmedSchema {
          fn default() -> Self {
            Self {
              rows: unsync::Table::new(),
            }
          }
        }

        impl Clone for UnsyncArmedSchema {
          fn clone(&self) -> Self {
            Self {
              rows: self.rows.clone(),
            }
          }
        }

        struct UnsyncArmedTxn {
          rows: unsync::TableTxn<ArmedRow, ArmedPk, unsync::UniqueIndex<ArmedRow, ArmedCode>>,
        }

        impl Schema for UnsyncArmedSchema {
          type Txn = UnsyncArmedTxn;

          fn begin(&self) -> Self::Txn {
            UnsyncArmedTxn {
              rows: self.rows.begin_table(),
            }
          }

          fn commit(txn: &mut Self::Txn) -> Self {
            Self {
              rows: unsync::Table::commit_table(&mut txn.rows),
            }
          }

          #[cfg(feature = "watch")]
          fn notify_changes_since(&self, old: &Self) {
            self.rows.notify_table_changes_since(&old.rows);
          }
        }

        let db = unsync::Radex::<UnsyncArmedSchema>::default();
        {
          let mut tx = db.write();
          assert!(tx.rows.insert(mk_row()).unwrap().is_none());
          tx.commit();
        }
        let (primary_copy, index_copy) = {
          let snap = db.snapshot();
          (
            snap.rows.get(&1u64).unwrap().copy_id,
            snap.rows.indexes().get(&10u64).unwrap().copy_id,
          )
        };
        assert_ne!(primary_copy, index_copy);
        armed_a.store(primary_copy, Ordering::SeqCst);
        armed_b.store(index_copy, Ordering::SeqCst);

        let deferred_ran = Arc::new(AtomicBool::new(false));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          assert_eq!(tx.rows.clear(), 1);
          let flag = Arc::clone(&deferred_ran);
          tx.defer(move || flag.store(true, Ordering::SeqCst));
          let _ = tx.commit();
        }));
        assert!(res.is_err());
        assert!(deferred_ran.load(Ordering::SeqCst));
        assert!(db.snapshot().rows.is_empty());
      }
      "sync-two-indexes" => {
        type TwoSyncIdx = (
          radex::UniqueIndex<ArmedRow, ArmedCode>,
          radex::UniqueIndex<ArmedRow, ArmedCode2>,
        );

        struct TwoSyncSchema {
          rows: Table<ArmedRow, ArmedPk, TwoSyncIdx>,
        }

        impl Default for TwoSyncSchema {
          fn default() -> Self {
            Self { rows: Table::new() }
          }
        }

        struct TwoSyncTxn {
          rows: radex::TableTxn<ArmedRow, ArmedPk, TwoSyncIdx>,
        }

        impl Schema for TwoSyncSchema {
          type Txn = TwoSyncTxn;

          fn begin(&self) -> Self::Txn {
            TwoSyncTxn {
              rows: self.rows.begin_table(),
            }
          }

          fn commit(txn: &mut Self::Txn) -> Self {
            Self {
              rows: Table::commit_table(&mut txn.rows),
            }
          }

          #[cfg(feature = "watch")]
          fn notify_changes_since(&self, old: &Self) {
            self.rows.notify_table_changes_since(&old.rows);
          }
        }

        let db = radex::sync::Radex::<TwoSyncSchema>::default();
        {
          let mut tx = db.write();
          assert!(tx.rows.insert(mk_row()).unwrap().is_none());
          tx.commit();
        }
        let (idx0_copy, idx1_copy) = {
          let snap = db.read();
          (
            snap.rows.indexes().0.get(&10u64).unwrap().copy_id,
            snap.rows.indexes().1.get(&20u64).unwrap().copy_id,
          )
        };
        assert_ne!(idx0_copy, idx1_copy);
        armed_a.store(idx0_copy, Ordering::SeqCst);
        armed_b.store(idx1_copy, Ordering::SeqCst);

        let deferred_ran = Arc::new(AtomicBool::new(false));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          assert_eq!(tx.rows.clear(), 1);
          let flag = Arc::clone(&deferred_ran);
          tx.defer(move || flag.store(true, Ordering::SeqCst));
          let _ = tx.commit();
        }));
        assert!(res.is_err());
        assert!(deferred_ran.load(Ordering::SeqCst));
        assert!(db.read().rows.is_empty());
      }
      "unsync-two-indexes" => {
        type TwoUnsyncIdx = (
          unsync::UniqueIndex<ArmedRow, ArmedCode>,
          unsync::UniqueIndex<ArmedRow, ArmedCode2>,
        );

        struct TwoUnsyncSchema {
          rows: unsync::Table<ArmedRow, ArmedPk, TwoUnsyncIdx>,
        }

        impl Default for TwoUnsyncSchema {
          fn default() -> Self {
            Self {
              rows: unsync::Table::new(),
            }
          }
        }

        impl Clone for TwoUnsyncSchema {
          fn clone(&self) -> Self {
            Self {
              rows: self.rows.clone(),
            }
          }
        }

        struct TwoUnsyncTxn {
          rows: unsync::TableTxn<ArmedRow, ArmedPk, TwoUnsyncIdx>,
        }

        impl Schema for TwoUnsyncSchema {
          type Txn = TwoUnsyncTxn;

          fn begin(&self) -> Self::Txn {
            TwoUnsyncTxn {
              rows: self.rows.begin_table(),
            }
          }

          fn commit(txn: &mut Self::Txn) -> Self {
            Self {
              rows: unsync::Table::commit_table(&mut txn.rows),
            }
          }

          #[cfg(feature = "watch")]
          fn notify_changes_since(&self, old: &Self) {
            self.rows.notify_table_changes_since(&old.rows);
          }
        }

        let db = unsync::Radex::<TwoUnsyncSchema>::default();
        {
          let mut tx = db.write();
          assert!(tx.rows.insert(mk_row()).unwrap().is_none());
          tx.commit();
        }
        let (idx0_copy, idx1_copy) = {
          let snap = db.snapshot();
          (
            snap.rows.indexes().0.get(&10u64).unwrap().copy_id,
            snap.rows.indexes().1.get(&20u64).unwrap().copy_id,
          )
        };
        assert_ne!(idx0_copy, idx1_copy);
        armed_a.store(idx0_copy, Ordering::SeqCst);
        armed_b.store(idx1_copy, Ordering::SeqCst);

        let deferred_ran = Arc::new(AtomicBool::new(false));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          assert_eq!(tx.rows.clear(), 1);
          let flag = Arc::clone(&deferred_ran);
          tx.defer(move || flag.store(true, Ordering::SeqCst));
          let _ = tx.commit();
        }));
        assert!(res.is_err());
        assert!(deferred_ran.load(Ordering::SeqCst));
        assert!(db.snapshot().rows.is_empty());
      }
      other => panic!("unexpected mode: {other}"),
    }
    return;
  }

  let exe = std::env::current_exe().expect("test binary path");
  for mode in ["sync", "unsync", "sync-two-indexes", "unsync-two-indexes"] {
    let output = std::process::Command::new(&exe)
      .arg("--exact")
      .arg("final_snapshot_release_isolates_primary_and_index_drop_panics_subprocess")
      .env(CHILD_ENV, mode)
      .output()
      .expect("spawn snapshot drop isolation subprocess");
    assert!(
      output.status.success(),
      "mode={mode} failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
      output.status,
      String::from_utf8_lossy(&output.stdout),
      String::from_utf8_lossy(&output.stderr),
    );
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_panicking_owned_key_drop_on_rejection_retains_row_until_unlock() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
  };
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    #[derive(Clone)]
    struct FlakyComp {
      val: u8,
      panic_drop: Arc<AtomicBool>,
    }

    impl PartialEq for FlakyComp {
      fn eq(&self, other: &Self) -> bool {
        self.val == other.val
      }
    }
    impl Eq for FlakyComp {}
    impl PartialOrd for FlakyComp {
      fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
        Some(self.cmp(other))
      }
    }
    impl Ord for FlakyComp {
      fn cmp(&self, other: &Self) -> CmpOrd {
        self.val.cmp(&other.val)
      }
    }

    impl Drop for FlakyComp {
      fn drop(&mut self) {
        if self.panic_drop.swap(false, Ordering::SeqCst) {
          panic!("flaky-key-drop-boom");
        }
      }
    }

    struct KeyRow {
      key: [FlakyComp; 1],
      code: u64,
      db: Weak<radex::sync::Radex<KeyRowSchema>>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      row_drops: Arc<AtomicUsize>,
    }

    impl core::fmt::Debug for KeyRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KeyRow")
          .field("val", &self.key[0].val)
          .field("code", &self.code)
          .finish()
      }
    }

    impl Clone for KeyRow {
      fn clone(&self) -> Self {
        Self {
          key: self.key.clone(),
          code: self.code,
          db: Weak::clone(&self.db),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
          row_drops: Arc::clone(&self.row_drops),
        }
      }
    }

    impl CheapClone for KeyRow {}

    impl Drop for KeyRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(db) = self.db.upgrade() {
          let tx = db.write();
          tx.abort();
        }
        self.row_drops.fetch_add(1, Ordering::SeqCst);
      }
    }

    struct KeyRowPk;
    impl PrimaryKey<KeyRow> for KeyRowPk {
      type Key = [FlakyComp];
      type Ref<'a> = &'a [FlakyComp];
      fn extract(row: &KeyRow) -> Self::Ref<'_> {
        &row.key
      }
    }

    struct KeyRowCode;
    impl KeyExtractor<KeyRow> for KeyRowCode {
      const NAME: &'static str = "keyrow.code";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &KeyRow) -> Option<Self::Ref<'_>> {
        Some(&row.code)
      }
    }

    struct KeyRowSchema {
      rows: Table<KeyRow, KeyRowPk, radex::UniqueIndex<KeyRow, KeyRowCode>>,
    }

    impl Default for KeyRowSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct KeyRowTxn {
      rows: radex::TableTxn<KeyRow, KeyRowPk, radex::UniqueIndex<KeyRow, KeyRowCode>>,
    }

    impl Schema for KeyRowSchema {
      type Txn = KeyRowTxn;

      fn begin(&self) -> Self::Txn {
        KeyRowTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    let db = Arc::new(radex::sync::Radex::<KeyRowSchema>::default());
    let mutating_under_lock = Arc::new(AtomicBool::new(false));
    let dropped_under_lock = Arc::new(AtomicUsize::new(0));
    let row_drops = Arc::new(AtomicUsize::new(0));
    let panic_drop = Arc::new(AtomicBool::new(false));
    let mk = |val: u8, code: u64, panic_flag: Arc<AtomicBool>| KeyRow {
      key: [FlakyComp {
        val,
        panic_drop: panic_flag,
      }],
      code,
      db: Arc::downgrade(&db),
      mutating_under_lock: Arc::clone(&mutating_under_lock),
      dropped_under_lock: Arc::clone(&dropped_under_lock),
      row_drops: Arc::clone(&row_drops),
    };

    {
      let mut tx = db.write();
      assert!(
        tx.rows
          .insert(mk(1, 100, Arc::new(AtomicBool::new(false))))
          .unwrap()
          .is_none()
      );
      tx.commit();
    }
    assert_eq!(row_drops.load(Ordering::SeqCst), 0);

    {
      let mut tx = db.write();
      mutating_under_lock.store(true, Ordering::SeqCst);
      panic_drop.store(true, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.rows.insert(mk(2, 100, Arc::clone(&panic_drop)));
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"flaky-key-drop-boom")
      );
      // Rejected row stays owned by `tx` rather than leaking or dropping under the writer lock.
      assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
      assert_eq!(row_drops.load(Ordering::SeqCst), 0);
      mutating_under_lock.store(false, Ordering::SeqCst);
      tx.abort();
    }
    assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
    assert_eq!(row_drops.load(Ordering::SeqCst), 1);

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("panicking owned-key drop deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn standalone_builtin_index_txn_invalidates_after_mid_mutation_panic() {
  use core::sync::atomic::{AtomicBool, Ordering};
  use radex::{TableIndex, UniqueIndex};

  const EXPECTED_INVALIDATED: &str =
    "index transaction was invalidated by a panic during a previous mutation";

  #[derive(Debug)]
  struct FlakyCloneRow {
    id: u64,
    key: u64,
    tags: [u64; 2],
    panic_clone: Arc<AtomicBool>,
  }

  impl Clone for FlakyCloneRow {
    fn clone(&self) -> Self {
      if self.panic_clone.load(Ordering::SeqCst) {
        panic!("idx-cheap-clone-boom");
      }
      Self {
        id: self.id,
        key: self.key,
        tags: self.tags,
        panic_clone: Arc::clone(&self.panic_clone),
      }
    }
  }
  impl CheapClone for FlakyCloneRow {}

  struct FlakyPk;
  impl PrimaryKey<FlakyCloneRow> for FlakyPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &FlakyCloneRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct FlakyKey;
  impl KeyExtractor<FlakyCloneRow> for FlakyKey {
    const NAME: &'static str = "flaky.key";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &FlakyCloneRow) -> Option<Self::Ref<'_>> {
      Some(&row.key)
    }
  }

  struct FlakyTags;
  impl MultiKeyExtractor<FlakyCloneRow> for FlakyTags {
    const NAME: &'static str = "flaky.tags";
    type Key = u64;
    type Ref<'a> = &'a u64;
    type Iter<'a> = core::slice::Iter<'a, u64>;
    fn extract(row: &FlakyCloneRow) -> Self::Iter<'_> {
      row.tags.iter()
    }
  }

  let mk_row = |id: u64, key: u64, tags: [u64; 2], panic_clone: &Arc<AtomicBool>| FlakyCloneRow {
    id,
    key,
    tags,
    panic_clone: Arc::clone(panic_clone),
  };

  let assert_panic_msg = |res: std::thread::Result<()>, expected: &str| {
    let msg = res
      .err()
      .and_then(|p| p.downcast_ref::<&str>().copied())
      .expect("expected &str panic payload");
    assert_eq!(msg, expected);
  };

  macro_rules! assert_all_index_txn_ops_invalidated {
    ($idx_ty:ty, $txn:expr, $pk:expr, $probe:expr) => {{
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = $txn.trie();
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ =
            <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::validate_insert(&$txn, $pk, $probe);
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::validate_update(
            &$txn, $pk, $probe, $probe,
          );
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(&mut $txn, $pk, $probe);
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::apply_update(
            &mut $txn, $pk, $probe, $probe,
          );
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::remove(&mut $txn, $pk, $probe);
        })),
        EXPECTED_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<FlakyCloneRow, FlakyPk>>::commit(&mut $txn);
        })),
        EXPECTED_INVALIDATED,
      );
      drop($txn);
    }};
  }

  let pk1 = 1u64.to_be_bytes();
  let pk2 = 2u64.to_be_bytes();
  let safe_flag = Arc::new(AtomicBool::new(false));
  let probe = mk_row(99, 99, [99, 100], &safe_flag);

  // 1. Sync SecondaryIndex: detach existing bucket before cheap_clone panics on apply_insert.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = SecondaryIndex::<FlakyCloneRow, FlakyKey>::new();
    let mut txn =
      <SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    // Normal same-key apply_update keeps txn valid.
    let r1_same = mk_row(1, 7, [7, 8], &flag);
    <SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_update(
      &mut txn, &pk1, &r1, &r1_same,
    );
    assert!(txn.trie().get(&7u64).is_some());

    let r2 = mk_row(2, 7, [7, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
          &mut txn, &pk2, &r2,
        );
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      SecondaryIndex<FlakyCloneRow, FlakyKey>,
      txn,
      &pk2,
      &probe
    );
  }

  // 2. Unsync SecondaryIndex: same bucket-detach clone panic on apply_insert & apply_update.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = unsync::SecondaryIndex::<FlakyCloneRow, FlakyKey>::new();
    let mut txn = <unsync::SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<
      FlakyCloneRow,
      FlakyPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <unsync::SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    let r1_same = mk_row(1, 7, [7, 8], &flag);
    <unsync::SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_update(
      &mut txn, &pk1, &r1, &r1_same,
    );
    assert!(txn.trie().get(&7u64).is_some());

    let r2 = mk_row(2, 7, [7, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::SecondaryIndex<FlakyCloneRow, FlakyKey> as TableIndex<
          FlakyCloneRow,
          FlakyPk,
        >>::apply_insert(&mut txn, &pk2, &r2);
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      unsync::SecondaryIndex<FlakyCloneRow, FlakyKey>,
      txn,
      &pk2,
      &probe
    );
  }

  // 3. Sync MultiIndex: detach existing bucket before cheap_clone panics on apply_insert.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = MultiIndex::<FlakyCloneRow, FlakyTags>::new();
    let mut txn =
      <MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<FlakyCloneRow, FlakyPk>>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    let r2 = mk_row(2, 7, [7, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
          &mut txn, &pk2, &r2,
        );
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      MultiIndex<FlakyCloneRow, FlakyTags>,
      txn,
      &pk2,
      &probe
    );
  }

  // 4. Unsync MultiIndex: detach existing bucket before cheap_clone panics on apply_insert.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = unsync::MultiIndex::<FlakyCloneRow, FlakyTags>::new();
    let mut txn = <unsync::MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<
      FlakyCloneRow,
      FlakyPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <unsync::MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<
      FlakyCloneRow,
      FlakyPk,
    >>::apply_insert(&mut txn, &pk1, &r1);
    let r2 = mk_row(2, 7, [7, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::MultiIndex<FlakyCloneRow, FlakyTags> as TableIndex<
          FlakyCloneRow,
          FlakyPk,
        >>::apply_insert(&mut txn, &pk2, &r2);
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      unsync::MultiIndex<FlakyCloneRow, FlakyTags>,
      txn,
      &pk2,
      &probe
    );
  }

  // 5. Sync UniqueIndex: remove old key before new.cheap_clone panics on apply_update.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = UniqueIndex::<FlakyCloneRow, FlakyKey>::new();
    let mut txn =
      <UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    let r1_new = mk_row(1, 8, [8, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<FlakyCloneRow, FlakyPk>>::apply_update(
          &mut txn, &pk1, &r1, &r1_new,
        );
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      UniqueIndex<FlakyCloneRow, FlakyKey>,
      txn,
      &pk1,
      &probe
    );
  }

  // 6. Unsync UniqueIndex: remove old key before new.cheap_clone panics on apply_update.
  {
    let flag = Arc::new(AtomicBool::new(false));
    let idx = unsync::UniqueIndex::<FlakyCloneRow, FlakyKey>::new();
    let mut txn = <unsync::UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<
      FlakyCloneRow,
      FlakyPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 7, [7, 8], &flag);
    <unsync::UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<
      FlakyCloneRow,
      FlakyPk,
    >>::apply_insert(&mut txn, &pk1, &r1);
    let r1_new = mk_row(1, 8, [8, 9], &flag);
    flag.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::UniqueIndex<FlakyCloneRow, FlakyKey> as TableIndex<
          FlakyCloneRow,
          FlakyPk,
        >>::apply_update(&mut txn, &pk1, &r1, &r1_new);
      })),
      "idx-cheap-clone-boom",
    );
    flag.store(false, Ordering::SeqCst);
    assert_all_index_txn_ops_invalidated!(
      unsync::UniqueIndex<FlakyCloneRow, FlakyKey>,
      txn,
      &pk1,
      &probe
    );
  }
}

#[cfg(feature = "std")]
#[test]
fn indexed_remove_where_defers_selected_leaf_on_ancestor_clone_panic_and_keeps_indexes_consistent()
{
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct PrefixRow {
      id: &'static str,
      code: u64,
      clone_panic: Arc<AtomicBool>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      total_drops: Arc<AtomicUsize>,
      db: Option<Weak<radex::sync::Radex<PrefixSyncSchema>>>,
      panic_on_drop: Arc<AtomicBool>,
    }

    impl core::fmt::Debug for PrefixRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PrefixRow")
          .field("id", &self.id)
          .field("code", &self.code)
          .finish()
      }
    }

    impl Clone for PrefixRow {
      fn clone(&self) -> Self {
        if self.id == "a" && self.clone_panic.load(Ordering::SeqCst) {
          panic!("ancestor-clone-boom");
        }
        Self {
          id: self.id,
          code: self.code,
          clone_panic: Arc::clone(&self.clone_panic),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
          total_drops: Arc::clone(&self.total_drops),
          db: self.db.clone(),
          panic_on_drop: Arc::clone(&self.panic_on_drop),
        }
      }
    }
    impl CheapClone for PrefixRow {}

    impl Drop for PrefixRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        self.total_drops.fetch_add(1, Ordering::SeqCst);
        if self.id == "ab" {
          if let Some(db) = self.db.as_ref().and_then(Weak::upgrade) {
            let tx = db.write();
            tx.abort();
          }
          if self.panic_on_drop.load(Ordering::SeqCst) {
            panic!("leaf-drop-boom");
          }
        }
      }
    }

    struct PrefixPk;
    impl PrimaryKey<PrefixRow> for PrefixPk {
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &PrefixRow) -> Self::Ref<'_> {
        row.id
      }
    }

    struct PrefixCode;
    impl KeyExtractor<PrefixRow> for PrefixCode {
      const NAME: &'static str = "prefix.code";
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &PrefixRow) -> Option<Self::Ref<'_>> {
        Some(&row.code)
      }
    }

    struct PrefixSyncSchema {
      rows: Table<PrefixRow, PrefixPk, radex::UniqueIndex<PrefixRow, PrefixCode>>,
    }

    impl Default for PrefixSyncSchema {
      fn default() -> Self {
        Self { rows: Table::new() }
      }
    }

    struct PrefixSyncTxn {
      rows: radex::TableTxn<PrefixRow, PrefixPk, radex::UniqueIndex<PrefixRow, PrefixCode>>,
    }

    impl Schema for PrefixSyncSchema {
      type Txn = PrefixSyncTxn;

      fn begin(&self) -> Self::Txn {
        PrefixSyncTxn {
          rows: self.rows.begin_table(),
        }
      }

      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          rows: Table::commit_table(&mut txn.rows),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.rows.notify_table_changes_since(&old.rows);
      }
    }

    // 1. Sync: ancestor `a`'s Clone panics while indexed remove_where deletes wholly-selected `ab`.
    {
      let db = Arc::new(radex::sync::Radex::<PrefixSyncSchema>::default());
      let clone_panic = Arc::new(AtomicBool::new(false));
      let mutating_under_lock = Arc::new(AtomicBool::new(false));
      let dropped_under_lock = Arc::new(AtomicUsize::new(0));
      let total_drops = Arc::new(AtomicUsize::new(0));
      let panic_on_drop = Arc::new(AtomicBool::new(false));
      let mk = |id: &'static str, code: u64| PrefixRow {
        id,
        code,
        clone_panic: Arc::clone(&clone_panic),
        mutating_under_lock: Arc::clone(&mutating_under_lock),
        dropped_under_lock: Arc::clone(&dropped_under_lock),
        total_drops: Arc::clone(&total_drops),
        db: Some(Arc::downgrade(&db)),
        panic_on_drop: Arc::clone(&panic_on_drop),
      };

      {
        let mut tx = db.write();
        assert!(tx.rows.insert(mk("a", 1)).unwrap().is_none());
        assert!(tx.rows.insert(mk("ab", 2)).unwrap().is_none());
        assert!(tx.rows.insert(mk("c", 3)).unwrap().is_none());
        let _ = tx.commit();
      }
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      let abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);

        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.rows.remove_where(|r| r.id == "ab");
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("ancestor-clone-boom")
        );
        // Zero rows dropped while writer mutex is held.
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);

        // TableTxn stays invalidated after mid-mutation panic.
        let inv_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.rows.is_dirty();
        }));
        assert!(inv_res.is_err());

        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
      }));
      // `UniqueIndex::remove` uses `delete_prefix` backed by its retained base snapshot, so zero
      // clones or drops of `ab` occur across the panicked `remove_where` and subsequent `abort()`.
      assert!(abort_res.is_ok(), "unexpected abort panic: {abort_res:?}");
      assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);
      assert_eq!(db.read().rows.len(), 3);
      assert!(db.read().rows.indexes().get(&1u64).is_some());
      assert!(db.read().rows.indexes().get(&2u64).is_some());
      assert!(db.read().rows.indexes().get(&3u64).is_some());

      panic_on_drop.store(false, Ordering::SeqCst);
      // Clear while `db` is dropped so Drop doesn't re-enter `db.write()` during Arc teardown.
      {
        let mut tx = db.write();
        assert_eq!(tx.rows.remove_where(|_| true), 3);
        let _ = tx.commit();
      }
      assert!(db.read().rows.is_empty());
      assert!(db.read().rows.indexes().is_empty());
    }

    // 2. Unsync: same ancestor Clone panic during indexed remove_where does not drop `ab` mid-op.
    {
      #[derive(Clone)]
      struct PrefixUnsyncSchema {
        rows: unsync::Table<PrefixRow, PrefixPk, unsync::UniqueIndex<PrefixRow, PrefixCode>>,
      }

      impl Default for PrefixUnsyncSchema {
        fn default() -> Self {
          Self {
            rows: unsync::Table::new(),
          }
        }
      }

      struct PrefixUnsyncTxn {
        rows: unsync::TableTxn<PrefixRow, PrefixPk, unsync::UniqueIndex<PrefixRow, PrefixCode>>,
      }

      impl Schema for PrefixUnsyncSchema {
        type Txn = PrefixUnsyncTxn;

        fn begin(&self) -> Self::Txn {
          PrefixUnsyncTxn {
            rows: self.rows.begin_table(),
          }
        }

        fn commit(txn: &mut Self::Txn) -> Self {
          Self {
            rows: unsync::Table::commit_table(&mut txn.rows),
          }
        }

        #[cfg(feature = "watch")]
        fn notify_changes_since(&self, old: &Self) {
          self.rows.notify_table_changes_since(&old.rows);
        }
      }

      let db = unsync::Radex::<PrefixUnsyncSchema>::default();
      let clone_panic = Arc::new(AtomicBool::new(false));
      let mutating_under_lock = Arc::new(AtomicBool::new(false));
      let dropped_under_lock = Arc::new(AtomicUsize::new(0));
      let total_drops = Arc::new(AtomicUsize::new(0));
      let panic_on_drop = Arc::new(AtomicBool::new(false));
      let mk = |id: &'static str, code: u64| PrefixRow {
        id,
        code,
        clone_panic: Arc::clone(&clone_panic),
        mutating_under_lock: Arc::clone(&mutating_under_lock),
        dropped_under_lock: Arc::clone(&dropped_under_lock),
        total_drops: Arc::clone(&total_drops),
        db: None,
        panic_on_drop: Arc::clone(&panic_on_drop),
      };

      {
        let mut tx = db.write();
        assert!(tx.rows.insert(mk("a", 1)).unwrap().is_none());
        assert!(tx.rows.insert(mk("ab", 2)).unwrap().is_none());
        assert!(tx.rows.insert(mk("c", 3)).unwrap().is_none());
        let _ = tx.commit();
      }

      let abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);

        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.rows.remove_where(|r| r.id == "ab");
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("ancestor-clone-boom")
        );
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);

        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
      }));
      assert!(abort_res.is_ok(), "unexpected abort panic: {abort_res:?}");
      assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);
      assert_eq!(db.snapshot().rows.len(), 3);
      panic_on_drop.store(false, Ordering::SeqCst);
    }

    // 3. Functional consistency across RemoveAll, wholly-selected subtrees, mixed ancestors,
    //    no-match clean preservation, and Copy rows (`!needs_drop`) on both sync and unsync.
    {
      #[derive(Debug, Clone, Copy, PartialEq, Eq)]
      struct CopyPrefixRow {
        id: &'static str,
        code: u64,
        group: &'static str,
      }
      impl CheapClone for CopyPrefixRow {}

      struct CopyPk;
      impl PrimaryKey<CopyPrefixRow> for CopyPk {
        type Key = str;
        type Ref<'a> = &'a str;
        fn extract(row: &CopyPrefixRow) -> Self::Ref<'_> {
          row.id
        }
      }

      struct CopyCode;
      impl KeyExtractor<CopyPrefixRow> for CopyCode {
        const NAME: &'static str = "copy.code";
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &CopyPrefixRow) -> Option<Self::Ref<'_>> {
          Some(&row.code)
        }
      }

      struct CopyGroup;
      impl KeyExtractor<CopyPrefixRow> for CopyGroup {
        const NAME: &'static str = "copy.group";
        type Key = str;
        type Ref<'a> = &'a str;
        fn extract(row: &CopyPrefixRow) -> Option<Self::Ref<'_>> {
          Some(row.group)
        }
      }

      let rows = [
        CopyPrefixRow {
          id: "a",
          code: 1,
          group: "g1",
        },
        CopyPrefixRow {
          id: "ab",
          code: 2,
          group: "g1",
        },
        CopyPrefixRow {
          id: "ac",
          code: 3,
          group: "g2",
        },
        CopyPrefixRow {
          id: "b",
          code: 4,
          group: "g2",
        },
        CopyPrefixRow {
          id: "ba",
          code: 5,
          group: "g2",
        },
      ];

      // Sync Copy indexed table (`needs_root_defer == false`, `NEEDS_PER_ROW_REMOVE == true`).
      type SyncCopyIdx = (
        radex::UniqueIndex<CopyPrefixRow, CopyCode>,
        SecondaryIndex<CopyPrefixRow, CopyGroup>,
      );
      let st = Table::<CopyPrefixRow, CopyPk, SyncCopyIdx>::new();
      let mut stx = st.txn();
      for r in rows {
        assert!(stx.insert(r).unwrap().is_none());
      }
      let st = stx.commit();

      let mut stx = st.txn();
      assert_eq!(stx.remove_where(|_| false), 0);
      assert!(!stx.is_dirty());
      assert_eq!(
        stx.remove_where(|r| r.id == "a" || r.id == "ac" || r.id.starts_with('b')),
        4
      );
      let st = stx.commit();
      assert_eq!(st.len(), 1);
      assert_eq!(st.get("ab").unwrap().code, 2);
      assert!(st.indexes().0.get(&1u64).is_none());
      assert_eq!(st.indexes().0.get(&2u64).unwrap().id, "ab");
      assert!(st.indexes().0.get(&3u64).is_none());
      assert!(st.indexes().0.get(&4u64).is_none());
      assert!(st.indexes().0.get(&5u64).is_none());
      assert_eq!(st.indexes().1.count_exact("g1"), 1);
      assert_eq!(st.indexes().1.count_exact("g2"), 0);

      let mut stx = st.txn();
      assert_eq!(stx.remove_where(|_| true), 1);
      let st = stx.commit();
      assert!(st.is_empty());
      assert!(st.indexes().0.is_empty());
      assert!(st.indexes().1.is_empty());

      // Unsync Copy indexed table (`needs_root_defer == false`, `NEEDS_PER_ROW_REMOVE == true`).
      type UnsyncCopyIdx = (
        unsync::UniqueIndex<CopyPrefixRow, CopyCode>,
        unsync::SecondaryIndex<CopyPrefixRow, CopyGroup>,
      );
      let ut = unsync::Table::<CopyPrefixRow, CopyPk, UnsyncCopyIdx>::new();
      let mut utx = ut.txn();
      for r in rows {
        assert!(utx.insert(r).unwrap().is_none());
      }
      let ut = utx.commit();

      let mut utx = ut.txn();
      assert_eq!(utx.remove_where(|_| false), 0);
      assert!(!utx.is_dirty());
      assert_eq!(
        utx.remove_where(|r| r.id == "a" || r.id == "ac" || r.id.starts_with('b')),
        4
      );
      let ut = utx.commit();
      assert_eq!(ut.len(), 1);
      assert_eq!(ut.get("ab").unwrap().code, 2);
      assert!(ut.indexes().0.get(&1u64).is_none());
      assert_eq!(ut.indexes().0.get(&2u64).unwrap().id, "ab");
      assert!(ut.indexes().0.get(&3u64).is_none());
      assert!(ut.indexes().0.get(&4u64).is_none());
      assert!(ut.indexes().0.get(&5u64).is_none());
      assert_eq!(ut.indexes().1.count_exact("g1"), 1);
      assert_eq!(ut.indexes().1.count_exact("g2"), 0);

      let mut utx = ut.txn();
      assert_eq!(utx.remove_where(|_| true), 1);
      let ut = utx.commit();
      assert!(ut.is_empty());
      assert!(ut.indexes().0.is_empty());
      assert!(ut.indexes().1.is_empty());
    }

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("indexed remove_where deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn index_prefix_ancestor_clone_panic_during_removal_never_drops_leaf_under_lock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::Weak;

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct IdxPrefixRow {
      id: u64,
      pk_str: &'static str,
      idx_key: &'static str,
      clone_panic: Arc<AtomicBool>,
      mutating_under_lock: Arc<AtomicBool>,
      dropped_under_lock: Arc<AtomicUsize>,
      total_drops: Arc<AtomicUsize>,
      db: Option<Weak<radex::sync::Radex<IdxPrefixSyncSchema>>>,
      panic_on_drop: Arc<AtomicBool>,
    }

    impl core::fmt::Debug for IdxPrefixRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IdxPrefixRow")
          .field("id", &self.id)
          .field("idx_key", &self.idx_key)
          .finish()
      }
    }

    impl Clone for IdxPrefixRow {
      fn clone(&self) -> Self {
        if self.idx_key == "a" && self.clone_panic.load(Ordering::SeqCst) {
          panic!("idx-ancestor-clone-boom");
        }
        Self {
          id: self.id,
          pk_str: self.pk_str,
          idx_key: self.idx_key,
          clone_panic: Arc::clone(&self.clone_panic),
          mutating_under_lock: Arc::clone(&self.mutating_under_lock),
          dropped_under_lock: Arc::clone(&self.dropped_under_lock),
          total_drops: Arc::clone(&self.total_drops),
          db: self.db.clone(),
          panic_on_drop: Arc::clone(&self.panic_on_drop),
        }
      }
    }
    impl CheapClone for IdxPrefixRow {}

    impl Drop for IdxPrefixRow {
      fn drop(&mut self) {
        if self.mutating_under_lock.load(Ordering::SeqCst) {
          self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
        }
        self.total_drops.fetch_add(1, Ordering::SeqCst);
        if self.idx_key == "ab" {
          if let Some(db) = self.db.as_ref().and_then(Weak::upgrade) {
            let tx = db.write();
            tx.abort();
          }
          if self.panic_on_drop.load(Ordering::SeqCst) {
            panic!("idx-leaf-drop-boom");
          }
        }
      }
    }

    struct IdxPrefixPk;
    impl PrimaryKey<IdxPrefixRow> for IdxPrefixPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &IdxPrefixRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct IdxPrefixStrPk;
    impl PrimaryKey<IdxPrefixRow> for IdxPrefixStrPk {
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &IdxPrefixRow) -> Self::Ref<'_> {
        row.pk_str
      }
    }

    struct IdxPrefixKey;
    impl KeyExtractor<IdxPrefixRow> for IdxPrefixKey {
      const NAME: &'static str = "idx_prefix.key";
      type Key = str;
      type Ref<'a> = &'a str;
      fn extract(row: &IdxPrefixRow) -> Option<Self::Ref<'_>> {
        Some(row.idx_key)
      }
    }

    struct IdxPrefixMultiKey;
    impl MultiKeyExtractor<IdxPrefixRow> for IdxPrefixMultiKey {
      const NAME: &'static str = "idx_prefix.multi";
      type Key = str;
      type Ref<'a> = &'a str;
      type Iter<'a> = core::iter::Once<&'a str>;
      fn extract(row: &IdxPrefixRow) -> Self::Iter<'_> {
        core::iter::once(row.idx_key)
      }
    }

    type SyncIdxTriple = (
      radex::UniqueIndex<IdxPrefixRow, IdxPrefixKey>,
      SecondaryIndex<IdxPrefixRow, IdxPrefixKey>,
      MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>,
    );

    struct IdxPrefixSyncSchema {
      uniq_only: Table<IdxPrefixRow, IdxPrefixPk, radex::UniqueIndex<IdxPrefixRow, IdxPrefixKey>>,
      sec_only: Table<IdxPrefixRow, IdxPrefixPk, SecondaryIndex<IdxPrefixRow, IdxPrefixKey>>,
      multi_only: Table<IdxPrefixRow, IdxPrefixPk, MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>>,
      primary_str: Table<IdxPrefixRow, IdxPrefixStrPk, SyncIdxTriple>,
    }

    impl Default for IdxPrefixSyncSchema {
      fn default() -> Self {
        Self {
          uniq_only: Table::new(),
          sec_only: Table::new(),
          multi_only: Table::new(),
          primary_str: Table::new(),
        }
      }
    }

    struct IdxPrefixSyncTxn {
      uniq_only:
        radex::TableTxn<IdxPrefixRow, IdxPrefixPk, radex::UniqueIndex<IdxPrefixRow, IdxPrefixKey>>,
      sec_only:
        radex::TableTxn<IdxPrefixRow, IdxPrefixPk, SecondaryIndex<IdxPrefixRow, IdxPrefixKey>>,
      multi_only:
        radex::TableTxn<IdxPrefixRow, IdxPrefixPk, MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>>,
      primary_str: radex::TableTxn<IdxPrefixRow, IdxPrefixStrPk, SyncIdxTriple>,
    }

    impl Schema for IdxPrefixSyncSchema {
      type Txn = IdxPrefixSyncTxn;
      fn begin(&self) -> Self::Txn {
        IdxPrefixSyncTxn {
          uniq_only: self.uniq_only.begin_table(),
          sec_only: self.sec_only.begin_table(),
          multi_only: self.multi_only.begin_table(),
          primary_str: self.primary_str.begin_table(),
        }
      }
      fn commit(txn: &mut Self::Txn) -> Self {
        Self {
          uniq_only: Table::commit_table(&mut txn.uniq_only),
          sec_only: Table::commit_table(&mut txn.sec_only),
          multi_only: Table::commit_table(&mut txn.multi_only),
          primary_str: Table::commit_table(&mut txn.primary_str),
        }
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, old: &Self) {
        self.uniq_only.notify_table_changes_since(&old.uniq_only);
        self.sec_only.notify_table_changes_since(&old.sec_only);
        self.multi_only.notify_table_changes_since(&old.multi_only);
        self
          .primary_str
          .notify_table_changes_since(&old.primary_str);
      }
    }

    // 1. Sync: UniqueIndex, SecondaryIndex, MultiIndex (via remove_where) + primary TableTxn::remove.
    {
      let db = Arc::new(radex::sync::Radex::<IdxPrefixSyncSchema>::default());
      let clone_panic = Arc::new(AtomicBool::new(false));
      let mutating_under_lock = Arc::new(AtomicBool::new(false));
      let dropped_under_lock = Arc::new(AtomicUsize::new(0));
      let total_drops = Arc::new(AtomicUsize::new(0));
      let panic_on_drop = Arc::new(AtomicBool::new(false));
      let mk = |id: u64, key: &'static str| IdxPrefixRow {
        id,
        pk_str: key,
        idx_key: key,
        clone_panic: Arc::clone(&clone_panic),
        mutating_under_lock: Arc::clone(&mutating_under_lock),
        dropped_under_lock: Arc::clone(&dropped_under_lock),
        total_drops: Arc::clone(&total_drops),
        db: Some(Arc::downgrade(&db)),
        panic_on_drop: Arc::clone(&panic_on_drop),
      };

      {
        let mut tx = db.write();
        assert!(tx.uniq_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.uniq_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.sec_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.sec_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.multi_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.multi_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.primary_str.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.primary_str.insert(mk(2, "ab")).unwrap().is_none());
        let _ = tx.commit();
      }
      assert_eq!(total_drops.load(Ordering::SeqCst), 0);

      // UniqueIndex, SecondaryIndex, MultiIndex: removing secondary key "ab" when "a" panics on clone.
      for case in 0..3 {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);
        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match case {
          0 => {
            let _ = tx.uniq_only.remove_where(|r| r.id == 2);
          }
          1 => {
            let _ = tx.sec_only.remove_where(|r| r.id == 2);
          }
          _ => {
            let _ = tx.multi_only.remove_where(|r| r.id == 2);
          }
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("idx-ancestor-clone-boom")
        );
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);
        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
        panic_on_drop.store(false, Ordering::SeqCst);
      }

      // TableTxn::remove("ab") when primary ancestor "a" panics on clone: staged clone of "ab"
      // drops only after writer unlock and propagates cleanly without deadlocking.
      let remove_abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);
        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.primary_str.remove("ab");
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("idx-ancestor-clone-boom")
        );
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);
        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
      }));
      assert_eq!(
        remove_abort_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("idx-leaf-drop-boom")
      );
      assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);

      panic_on_drop.store(false, Ordering::SeqCst);
      {
        let mut tx = db.write();
        assert_eq!(tx.uniq_only.clear(), 2);
        assert_eq!(tx.sec_only.clear(), 2);
        assert_eq!(tx.multi_only.clear(), 2);
        assert_eq!(tx.primary_str.clear(), 2);
        let _ = tx.commit();
      }
    }

    // 2. Unsync: same UniqueIndex, SecondaryIndex, MultiIndex + TableTxn::remove verification.
    {
      type UnsyncIdxTriple = (
        unsync::UniqueIndex<IdxPrefixRow, IdxPrefixKey>,
        unsync::SecondaryIndex<IdxPrefixRow, IdxPrefixKey>,
        unsync::MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>,
      );

      #[derive(Clone)]
      struct IdxPrefixUnsyncSchema {
        uniq_only:
          unsync::Table<IdxPrefixRow, IdxPrefixPk, unsync::UniqueIndex<IdxPrefixRow, IdxPrefixKey>>,
        sec_only: unsync::Table<
          IdxPrefixRow,
          IdxPrefixPk,
          unsync::SecondaryIndex<IdxPrefixRow, IdxPrefixKey>,
        >,
        multi_only: unsync::Table<
          IdxPrefixRow,
          IdxPrefixPk,
          unsync::MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>,
        >,
        primary_str: unsync::Table<IdxPrefixRow, IdxPrefixStrPk, UnsyncIdxTriple>,
      }

      impl Default for IdxPrefixUnsyncSchema {
        fn default() -> Self {
          Self {
            uniq_only: unsync::Table::new(),
            sec_only: unsync::Table::new(),
            multi_only: unsync::Table::new(),
            primary_str: unsync::Table::new(),
          }
        }
      }

      struct IdxPrefixUnsyncTxn {
        uniq_only: unsync::TableTxn<
          IdxPrefixRow,
          IdxPrefixPk,
          unsync::UniqueIndex<IdxPrefixRow, IdxPrefixKey>,
        >,
        sec_only: unsync::TableTxn<
          IdxPrefixRow,
          IdxPrefixPk,
          unsync::SecondaryIndex<IdxPrefixRow, IdxPrefixKey>,
        >,
        multi_only: unsync::TableTxn<
          IdxPrefixRow,
          IdxPrefixPk,
          unsync::MultiIndex<IdxPrefixRow, IdxPrefixMultiKey>,
        >,
        primary_str: unsync::TableTxn<IdxPrefixRow, IdxPrefixStrPk, UnsyncIdxTriple>,
      }

      impl Schema for IdxPrefixUnsyncSchema {
        type Txn = IdxPrefixUnsyncTxn;
        fn begin(&self) -> Self::Txn {
          IdxPrefixUnsyncTxn {
            uniq_only: self.uniq_only.begin_table(),
            sec_only: self.sec_only.begin_table(),
            multi_only: self.multi_only.begin_table(),
            primary_str: self.primary_str.begin_table(),
          }
        }
        fn commit(txn: &mut Self::Txn) -> Self {
          Self {
            uniq_only: unsync::Table::commit_table(&mut txn.uniq_only),
            sec_only: unsync::Table::commit_table(&mut txn.sec_only),
            multi_only: unsync::Table::commit_table(&mut txn.multi_only),
            primary_str: unsync::Table::commit_table(&mut txn.primary_str),
          }
        }
        #[cfg(feature = "watch")]
        fn notify_changes_since(&self, old: &Self) {
          self.uniq_only.notify_table_changes_since(&old.uniq_only);
          self.sec_only.notify_table_changes_since(&old.sec_only);
          self.multi_only.notify_table_changes_since(&old.multi_only);
          self
            .primary_str
            .notify_table_changes_since(&old.primary_str);
        }
      }

      let db = unsync::Radex::<IdxPrefixUnsyncSchema>::default();
      let clone_panic = Arc::new(AtomicBool::new(false));
      let mutating_under_lock = Arc::new(AtomicBool::new(false));
      let dropped_under_lock = Arc::new(AtomicUsize::new(0));
      let total_drops = Arc::new(AtomicUsize::new(0));
      let panic_on_drop = Arc::new(AtomicBool::new(false));
      let mk = |id: u64, key: &'static str| IdxPrefixRow {
        id,
        pk_str: key,
        idx_key: key,
        clone_panic: Arc::clone(&clone_panic),
        mutating_under_lock: Arc::clone(&mutating_under_lock),
        dropped_under_lock: Arc::clone(&dropped_under_lock),
        total_drops: Arc::clone(&total_drops),
        db: None,
        panic_on_drop: Arc::clone(&panic_on_drop),
      };

      {
        let mut tx = db.write();
        assert!(tx.uniq_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.uniq_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.sec_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.sec_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.multi_only.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.multi_only.insert(mk(2, "ab")).unwrap().is_none());
        assert!(tx.primary_str.insert(mk(1, "a")).unwrap().is_none());
        assert!(tx.primary_str.insert(mk(2, "ab")).unwrap().is_none());
        let _ = tx.commit();
      }

      for case in 0..3 {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);
        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match case {
          0 => {
            let _ = tx.uniq_only.remove_where(|r| r.id == 2);
          }
          1 => {
            let _ = tx.sec_only.remove_where(|r| r.id == 2);
          }
          _ => {
            let _ = tx.multi_only.remove_where(|r| r.id == 2);
          }
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("idx-ancestor-clone-boom")
        );
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);
        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
        panic_on_drop.store(false, Ordering::SeqCst);
      }

      let remove_abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        mutating_under_lock.store(true, Ordering::SeqCst);
        clone_panic.store(true, Ordering::SeqCst);
        panic_on_drop.store(true, Ordering::SeqCst);
        let rm_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.primary_str.remove("ab");
        }));
        assert_eq!(
          rm_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("idx-ancestor-clone-boom")
        );
        assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
        assert_eq!(total_drops.load(Ordering::SeqCst), 0);
        mutating_under_lock.store(false, Ordering::SeqCst);
        clone_panic.store(false, Ordering::SeqCst);
        tx.abort();
      }));
      assert_eq!(
        remove_abort_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("idx-leaf-drop-boom")
      );
      assert_eq!(dropped_under_lock.load(Ordering::SeqCst), 0);
      panic_on_drop.store(false, Ordering::SeqCst);
    }

    let _ = done_tx.send(());
  });

  done_rx
    .recv_timeout(deadlock_timeout())
    .expect("index prefix removal deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn standalone_bucket_insert_and_remove_isolate_scratch_teardown_on_extract_or_drop_panic() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

  struct BombBucketRow {
    id: u64,
    panic_extract: Arc<AtomicBool>,
    panic_drop: bool,
    drop_count: Arc<AtomicUsize>,
  }

  impl Clone for BombBucketRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        panic_extract: Arc::clone(&self.panic_extract),
        panic_drop: self.panic_drop,
        drop_count: Arc::clone(&self.drop_count),
      }
    }
  }
  impl CheapClone for BombBucketRow {}

  impl Drop for BombBucketRow {
    fn drop(&mut self) {
      self.drop_count.fetch_add(1, Ordering::SeqCst);
      if self.panic_drop {
        panic!("bucket-row-drop-boom");
      }
    }
  }

  struct BombBucketPk;
  impl PrimaryKey<BombBucketRow> for BombBucketPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &BombBucketRow) -> Self::Ref<'_> {
      if row.panic_extract.load(Ordering::SeqCst) {
        panic!("bucket-pk-extract-boom");
      }
      &row.id
    }
  }

  struct PanicQueryKey;
  impl radex::QueryKey<u64> for PanicQueryKey {
    type Key = u64;
    fn as_query_key(&self) -> &Self::Key {
      panic!("bucket-query-key-boom");
    }
  }

  struct PanicBorrowKey;
  impl core::borrow::Borrow<u64> for PanicBorrowKey {
    fn borrow(&self) -> &u64 {
      panic!("bucket-borrow-key-boom");
    }
  }

  macro_rules! verify_bucket_scratch_isolation {
    ($bucket_ty:ty) => {{
      let panic_extract = Arc::new(AtomicBool::new(true));
      let drops = Arc::new(AtomicUsize::new(0));
      let existing = BombBucketRow {
        id: 1,
        panic_extract: Arc::clone(&panic_extract),
        panic_drop: true,
        drop_count: Arc::clone(&drops),
      };
      let incoming = BombBucketRow {
        id: 2,
        panic_extract: Arc::clone(&panic_extract),
        panic_drop: true,
        drop_count: Arc::clone(&drops),
      };
      let bucket = <$bucket_ty>::single(existing);
      let res_ins = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bucket.insert::<BombBucketPk, _>(&2u64, incoming);
      }));
      assert_eq!(
        res_ins
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("bucket-pk-extract-boom")
      );
      assert_eq!(drops.load(Ordering::SeqCst), 2);

      let drops_rm = Arc::new(AtomicUsize::new(0));
      let existing_rm = BombBucketRow {
        id: 1,
        panic_extract: Arc::clone(&panic_extract),
        panic_drop: true,
        drop_count: Arc::clone(&drops_rm),
      };
      let bucket_rm = <$bucket_ty>::single(existing_rm);
      let res_rm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bucket_rm.remove::<BombBucketPk, _>(&1u64);
      }));
      assert_eq!(
        res_rm.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("bucket-pk-extract-boom")
      );
      assert_eq!(drops_rm.load(Ordering::SeqCst), 1);

      // Panicking `QueryKey::as_query_key` (direct and via blanket `Borrow`) must unwind only
      // after `BucketScratchCore` owns both the bucket and incoming row.
      panic_extract.store(false, Ordering::SeqCst);
      for use_borrow in [false, true] {
        let expected = if use_borrow {
          "bucket-borrow-key-boom"
        } else {
          "bucket-query-key-boom"
        };
        let drops_qk_ins = Arc::new(AtomicUsize::new(0));
        let existing_qk = BombBucketRow {
          id: 1,
          panic_extract: Arc::clone(&panic_extract),
          panic_drop: true,
          drop_count: Arc::clone(&drops_qk_ins),
        };
        let incoming_qk = BombBucketRow {
          id: 2,
          panic_extract: Arc::clone(&panic_extract),
          panic_drop: true,
          drop_count: Arc::clone(&drops_qk_ins),
        };
        let bucket_qk = <$bucket_ty>::single(existing_qk);
        let res_qk_ins = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          if use_borrow {
            let _ = bucket_qk.insert::<BombBucketPk, _>(&PanicBorrowKey, incoming_qk);
          } else {
            let _ = bucket_qk.insert::<BombBucketPk, _>(&PanicQueryKey, incoming_qk);
          }
        }));
        assert_eq!(
          res_qk_ins
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
          Some(expected)
        );
        assert_eq!(drops_qk_ins.load(Ordering::SeqCst), 2);

        let drops_qk_rm = Arc::new(AtomicUsize::new(0));
        let existing_qk_rm = BombBucketRow {
          id: 1,
          panic_extract: Arc::clone(&panic_extract),
          panic_drop: true,
          drop_count: Arc::clone(&drops_qk_rm),
        };
        let bucket_qk_rm = <$bucket_ty>::single(existing_qk_rm);
        let res_qk_rm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          if use_borrow {
            let _ = bucket_qk_rm.remove::<BombBucketPk, _>(&PanicBorrowKey);
          } else {
            let _ = bucket_qk_rm.remove::<BombBucketPk, _>(&PanicQueryKey);
          }
        }));
        assert_eq!(
          res_qk_rm
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied()),
          Some(expected)
        );
        assert_eq!(drops_qk_rm.load(Ordering::SeqCst), 1);
      }

      // Replacing a Single row when both displaced and replacement rows panic on drop.
      panic_extract.store(false, Ordering::SeqCst);
      let drops_rep = Arc::new(AtomicUsize::new(0));
      let old_row = BombBucketRow {
        id: 1,
        panic_extract: Arc::clone(&panic_extract),
        panic_drop: true,
        drop_count: Arc::clone(&drops_rep),
      };
      let new_row = BombBucketRow {
        id: 1,
        panic_extract: Arc::clone(&panic_extract),
        panic_drop: true,
        drop_count: Arc::clone(&drops_rep),
      };
      let bucket_rep = <$bucket_ty>::single(old_row);
      let res_rep = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bucket_rep.insert::<BombBucketPk, _>(&1u64, new_row);
      }));
      assert_eq!(
        res_rep
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("bucket-row-drop-boom")
      );
      assert_eq!(drops_rep.load(Ordering::SeqCst), 2);
    }};
  }

  verify_bucket_scratch_isolation!(radex::Bucket<BombBucketRow>);
  verify_bucket_scratch_isolation!(unsync::Bucket<BombBucketRow>);
}

#[cfg(feature = "std")]
#[test]
fn owned_key_drop_panic_after_mutation_keeps_index_and_table_txns_invalidated() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, Ordering},
  };
  use radex::{TableIndex, UniqueIndex};

  const EXPECTED_IDX_INVALIDATED: &str =
    "index transaction was invalidated by a panic during a previous mutation";
  const EXPECTED_TBL_INVALIDATED: &str =
    "table transaction was invalidated by an earlier panic during mutation";

  struct OwnedDropComp {
    val: u8,
    is_owned_copy: bool,
    panic_on_drop: Arc<AtomicBool>,
  }

  impl Clone for OwnedDropComp {
    fn clone(&self) -> Self {
      Self {
        val: self.val,
        is_owned_copy: true,
        panic_on_drop: Arc::clone(&self.panic_on_drop),
      }
    }
  }

  impl PartialEq for OwnedDropComp {
    fn eq(&self, other: &Self) -> bool {
      self.val == other.val
    }
  }
  impl Eq for OwnedDropComp {}
  impl PartialOrd for OwnedDropComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for OwnedDropComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      self.val.cmp(&other.val)
    }
  }

  impl Drop for OwnedDropComp {
    fn drop(&mut self) {
      if self.is_owned_copy && self.panic_on_drop.swap(false, Ordering::SeqCst) {
        panic!("owned-key-drop-boom");
      }
    }
  }

  #[derive(Clone)]
  struct KeyDropRow {
    id: [OwnedDropComp; 1],
    key: [OwnedDropComp; 1],
    tags: [[OwnedDropComp; 1]; 2],
  }
  impl core::fmt::Debug for KeyDropRow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
      f.debug_struct("KeyDropRow")
        .field("id", &self.id[0].val)
        .field("key", &self.key[0].val)
        .finish()
    }
  }
  impl CheapClone for KeyDropRow {}

  struct KeyDropPk;
  impl PrimaryKey<KeyDropRow> for KeyDropPk {
    type Key = [OwnedDropComp];
    type Ref<'a> = &'a [OwnedDropComp];
    fn extract(row: &KeyDropRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct KeyDropKey;
  impl KeyExtractor<KeyDropRow> for KeyDropKey {
    const NAME: &'static str = "key_drop.key";
    type Key = [OwnedDropComp];
    type Ref<'a> = &'a [OwnedDropComp];
    fn extract(row: &KeyDropRow) -> Option<Self::Ref<'_>> {
      Some(&row.key)
    }
  }

  struct KeyDropTags;
  impl MultiKeyExtractor<KeyDropRow> for KeyDropTags {
    const NAME: &'static str = "key_drop.tags";
    type Key = [OwnedDropComp];
    type Ref<'a> = &'a [OwnedDropComp];
    type Iter<'a> = core::iter::Map<
      core::slice::Iter<'a, [OwnedDropComp; 1]>,
      fn(&'a [OwnedDropComp; 1]) -> &'a [OwnedDropComp],
    >;
    fn extract(row: &KeyDropRow) -> Self::Iter<'_> {
      row
        .tags
        .iter()
        .map((|a: &[OwnedDropComp; 1]| a.as_slice()) as fn(&[OwnedDropComp; 1]) -> &[OwnedDropComp])
    }
  }

  let mk_comp = |val: u8, arm: &Arc<AtomicBool>| OwnedDropComp {
    val,
    is_owned_copy: false,
    panic_on_drop: Arc::clone(arm),
  };
  let mk_row = |id: u8, key: u8, t0: u8, t1: u8, arm: &Arc<AtomicBool>| KeyDropRow {
    id: [mk_comp(id, arm)],
    key: [mk_comp(key, arm)],
    tags: [[mk_comp(t0, arm)], [mk_comp(t1, arm)]],
  };

  let assert_panic_msg = |res: std::thread::Result<()>, expected: &str| {
    let msg = res
      .err()
      .and_then(|p| p.downcast_ref::<&str>().copied())
      .expect("expected &str panic payload");
    assert_eq!(msg, expected);
  };

  let inert = Arc::new(AtomicBool::new(false));
  let probe = mk_row(99, 99, 99, 100, &inert);
  let pk1 = [mk_comp(1, &inert)];
  let pk2 = [mk_comp(2, &inert)];

  macro_rules! check_idx_invalidated {
    ($idx_ty:ty, $txn:expr) => {{
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = $txn.trie();
        })),
        EXPECTED_IDX_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ =
            <$idx_ty as TableIndex<KeyDropRow, KeyDropPk>>::validate_insert(&$txn, &pk2, &probe);
        })),
        EXPECTED_IDX_INVALIDATED,
      );
      assert_panic_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<KeyDropRow, KeyDropPk>>::commit(&mut $txn);
        })),
        EXPECTED_IDX_INVALIDATED,
      );
      drop($txn);
    }};
  }

  // 1. All 6 built-in index txns remain invalidated when owned key buffers panic on drop.
  {
    // Sync & Unsync MultiIndex apply_insert + remove.
    let arm = Arc::new(AtomicBool::new(true));
    let idx = MultiIndex::<KeyDropRow, KeyDropTags>::new();
    let mut txn =
      <MultiIndex<KeyDropRow, KeyDropTags> as TableIndex<KeyDropRow, KeyDropPk>>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <MultiIndex<KeyDropRow, KeyDropTags> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
          &mut txn, &pk1, &r1,
        );
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(MultiIndex<KeyDropRow, KeyDropTags>, txn);

    let arm = Arc::new(AtomicBool::new(true));
    let idx = unsync::MultiIndex::<KeyDropRow, KeyDropTags>::new();
    let mut txn = <unsync::MultiIndex<KeyDropRow, KeyDropTags> as TableIndex<
      KeyDropRow,
      KeyDropPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::MultiIndex<KeyDropRow, KeyDropTags> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
          &mut txn, &pk1, &r1,
        );
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(unsync::MultiIndex<KeyDropRow, KeyDropTags>, txn);

    // Sync & Unsync UniqueIndex apply_update.
    let arm = Arc::new(AtomicBool::new(false));
    let idx = UniqueIndex::<KeyDropRow, KeyDropKey>::new();
    let mut txn =
      <UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    let r1_new = mk_row(1, 11, 20, 21, &arm);
    <UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    arm.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_update(
          &mut txn, &pk1, &r1, &r1_new,
        );
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(UniqueIndex<KeyDropRow, KeyDropKey>, txn);

    let arm = Arc::new(AtomicBool::new(false));
    let idx = unsync::UniqueIndex::<KeyDropRow, KeyDropKey>::new();
    let mut txn = <unsync::UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<
      KeyDropRow,
      KeyDropPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    let r1_new = mk_row(1, 11, 20, 21, &arm);
    <unsync::UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    arm.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::UniqueIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_update(
          &mut txn, &pk1, &r1, &r1_new,
        );
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(unsync::UniqueIndex<KeyDropRow, KeyDropKey>, txn);

    // Sync & Unsync SecondaryIndex apply_update.
    let arm = Arc::new(AtomicBool::new(false));
    let idx = SecondaryIndex::<KeyDropRow, KeyDropKey>::new();
    let mut txn =
      <SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    let r1_new = mk_row(1, 11, 20, 21, &arm);
    <SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    arm.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_update(
          &mut txn, &pk1, &r1, &r1_new,
        );
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(SecondaryIndex<KeyDropRow, KeyDropKey>, txn);

    let arm = Arc::new(AtomicBool::new(false));
    let idx = unsync::SecondaryIndex::<KeyDropRow, KeyDropKey>::new();
    let mut txn = <unsync::SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<
      KeyDropRow,
      KeyDropPk,
    >>::begin(&idx);
    let r1 = mk_row(1, 10, 20, 21, &arm);
    let r1_new = mk_row(1, 11, 20, 21, &arm);
    <unsync::SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<KeyDropRow, KeyDropPk>>::apply_insert(
      &mut txn, &pk1, &r1,
    );
    arm.store(true, Ordering::SeqCst);
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <unsync::SecondaryIndex<KeyDropRow, KeyDropKey> as TableIndex<
          KeyDropRow,
          KeyDropPk,
        >>::apply_update(&mut txn, &pk1, &r1, &r1_new);
      })),
      "owned-key-drop-boom",
    );
    check_idx_invalidated!(unsync::SecondaryIndex<KeyDropRow, KeyDropKey>, txn);
  }

  // 2. Sync & Unsync TableTxn::remove_where remains invalidated when RemovalOps key drops panic.
  {
    use core::sync::atomic::AtomicUsize;

    struct CountdownComp {
      val: u8,
      is_owned_copy: bool,
      drops_until_panic: Arc<AtomicUsize>,
    }

    impl Clone for CountdownComp {
      fn clone(&self) -> Self {
        Self {
          val: self.val,
          is_owned_copy: true,
          drops_until_panic: Arc::clone(&self.drops_until_panic),
        }
      }
    }

    impl PartialEq for CountdownComp {
      fn eq(&self, other: &Self) -> bool {
        self.val == other.val
      }
    }
    impl Eq for CountdownComp {}
    impl PartialOrd for CountdownComp {
      fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
        Some(self.cmp(other))
      }
    }
    impl Ord for CountdownComp {
      fn cmp(&self, other: &Self) -> CmpOrd {
        self.val.cmp(&other.val)
      }
    }

    impl Drop for CountdownComp {
      fn drop(&mut self) {
        if self.is_owned_copy {
          let cur = self.drops_until_panic.load(Ordering::SeqCst);
          if cur > 0 {
            self.drops_until_panic.store(cur - 1, Ordering::SeqCst);
            if cur == 1 {
              panic!("removal-ops-key-drop-boom");
            }
          }
        }
      }
    }

    #[derive(Clone)]
    struct CountdownRow {
      id: [CountdownComp; 1],
      key: u8,
      arm_gate: Arc<AtomicBool>,
    }
    impl core::fmt::Debug for CountdownRow {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CountdownRow")
          .field("id", &self.id[0].val)
          .field("key", &self.key)
          .finish()
      }
    }
    impl CheapClone for CountdownRow {}

    struct CountdownPk;
    impl PrimaryKey<CountdownRow> for CountdownPk {
      type Key = [CountdownComp];
      type Ref<'a> = &'a [CountdownComp];
      fn extract(row: &CountdownRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    struct ArmOnRemoveExtractor;
    impl KeyExtractor<CountdownRow> for ArmOnRemoveExtractor {
      const NAME: &'static str = "countdown.arm_on_remove";
      type Key = u8;
      type Ref<'a> = &'a u8;
      fn extract(row: &CountdownRow) -> Option<Self::Ref<'_>> {
        if row.arm_gate.load(Ordering::SeqCst) {
          // 1st drop is `pk_buf` in `remove_selected_from_indexes`; 2nd drop is `drop(ops)`.
          row.id[0].drops_until_panic.store(2, Ordering::SeqCst);
        }
        Some(&row.key)
      }
    }

    let mk_cd = |id: u8, key: u8, cd: &Arc<AtomicUsize>, gate: &Arc<AtomicBool>| CountdownRow {
      id: [CountdownComp {
        val: id,
        is_owned_copy: false,
        drops_until_panic: Arc::clone(cd),
      }],
      key,
      arm_gate: Arc::clone(gate),
    };

    let cd = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(AtomicBool::new(false));
    let tbl =
      Table::<CountdownRow, CountdownPk, SecondaryIndex<CountdownRow, ArmOnRemoveExtractor>>::new();
    let mut ttx = tbl.txn();
    assert!(ttx.insert(mk_cd(1, 10, &cd, &gate)).unwrap().is_none());
    assert!(ttx.insert(mk_cd(2, 11, &cd, &gate)).unwrap().is_none());
    let tbl = ttx.commit();

    gate.store(true, Ordering::SeqCst);
    let mut ttx = tbl.txn();
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ttx.remove_where(|r| r.id[0].val == 1);
      })),
      "removal-ops-key-drop-boom",
    );
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ttx.is_dirty();
      })),
      EXPECTED_TBL_INVALIDATED,
    );
    drop(ttx);

    let cd = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(AtomicBool::new(false));
    let utbl = unsync::Table::<
      CountdownRow,
      CountdownPk,
      unsync::SecondaryIndex<CountdownRow, ArmOnRemoveExtractor>,
    >::new();
    let mut uttx = utbl.txn();
    assert!(uttx.insert(mk_cd(1, 10, &cd, &gate)).unwrap().is_none());
    assert!(uttx.insert(mk_cd(2, 11, &cd, &gate)).unwrap().is_none());
    let utbl = uttx.commit();

    gate.store(true, Ordering::SeqCst);
    let mut uttx = utbl.txn();
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = uttx.remove_where(|r| r.id[0].val == 1);
      })),
      "removal-ops-key-drop-boom",
    );
    assert_panic_msg(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = uttx.is_dirty();
      })),
      EXPECTED_TBL_INVALIDATED,
    );
    drop(uttx);
  }
}

#[cfg(feature = "std")]
#[test]
fn non_singleton_bucket_mutation_with_panicking_key_drop_defers_bucket_teardown() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
  };

  struct DropKeyComp {
    val: u8,
    is_owned_copy: bool,
    panic_on_drop: Arc<AtomicBool>,
  }

  impl Clone for DropKeyComp {
    fn clone(&self) -> Self {
      Self {
        val: self.val,
        is_owned_copy: true,
        panic_on_drop: Arc::clone(&self.panic_on_drop),
      }
    }
  }

  impl PartialEq for DropKeyComp {
    fn eq(&self, other: &Self) -> bool {
      self.val == other.val
    }
  }
  impl Eq for DropKeyComp {}
  impl PartialOrd for DropKeyComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for DropKeyComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      self.val.cmp(&other.val)
    }
  }

  impl Drop for DropKeyComp {
    fn drop(&mut self) {
      if self.is_owned_copy && self.panic_on_drop.swap(false, Ordering::SeqCst) {
        panic!("bucket-key-drop-boom");
      }
    }
  }

  struct BucketDropRow {
    id: u64,
    key: [DropKeyComp; 1],
    tags: [[DropKeyComp; 1]; 1],
    mutating_under_lock: Arc<AtomicBool>,
    dropped_under_lock: Arc<AtomicUsize>,
    total_drops: Arc<AtomicUsize>,
    panic_this_row: bool,
    panic_on_drop: Arc<AtomicBool>,
  }

  impl Clone for BucketDropRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        key: self.key.clone(),
        tags: self.tags.clone(),
        mutating_under_lock: Arc::clone(&self.mutating_under_lock),
        dropped_under_lock: Arc::clone(&self.dropped_under_lock),
        total_drops: Arc::clone(&self.total_drops),
        panic_this_row: self.panic_this_row,
        panic_on_drop: Arc::clone(&self.panic_on_drop),
      }
    }
  }
  impl CheapClone for BucketDropRow {}

  impl core::fmt::Debug for BucketDropRow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
      f.debug_struct("BucketDropRow")
        .field("id", &self.id)
        .field("key", &self.key[0].val)
        .finish()
    }
  }

  impl Drop for BucketDropRow {
    fn drop(&mut self) {
      self.total_drops.fetch_add(1, Ordering::SeqCst);
      if self.mutating_under_lock.load(Ordering::SeqCst) {
        self.dropped_under_lock.fetch_add(1, Ordering::SeqCst);
      }
      if self.panic_this_row && self.panic_on_drop.load(Ordering::SeqCst) {
        panic!("bucket-row-drop-boom");
      }
    }
  }

  struct BucketDropPk;
  impl PrimaryKey<BucketDropRow> for BucketDropPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &BucketDropRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct BucketDropSecKey;
  impl KeyExtractor<BucketDropRow> for BucketDropSecKey {
    const NAME: &'static str = "bucket_drop.sec";
    type Key = [DropKeyComp];
    type Ref<'a> = &'a [DropKeyComp];
    fn extract(row: &BucketDropRow) -> Option<Self::Ref<'_>> {
      Some(&row.key)
    }
  }

  struct BucketDropMultiKey;
  impl MultiKeyExtractor<BucketDropRow> for BucketDropMultiKey {
    const NAME: &'static str = "bucket_drop.multi";
    type Key = [DropKeyComp];
    type Ref<'a> = &'a [DropKeyComp];
    type Iter<'a> = core::iter::Map<
      core::slice::Iter<'a, [DropKeyComp; 1]>,
      fn(&'a [DropKeyComp; 1]) -> &'a [DropKeyComp],
    >;
    fn extract(row: &BucketDropRow) -> Self::Iter<'_> {
      row
        .tags
        .iter()
        .map((|a: &[DropKeyComp; 1]| a.as_slice()) as fn(&[DropKeyComp; 1]) -> &[DropKeyComp])
    }
  }

  let mk_row = |id: u64,
                key_val: u8,
                panic_this_row: bool,
                key_arm: &Arc<AtomicBool>,
                under_lock: &Arc<AtomicBool>,
                dropped_lock: &Arc<AtomicUsize>,
                total_drops: &Arc<AtomicUsize>,
                row_arm: &Arc<AtomicBool>| BucketDropRow {
    id,
    key: [DropKeyComp {
      val: key_val,
      is_owned_copy: false,
      panic_on_drop: Arc::clone(key_arm),
    }],
    tags: [[DropKeyComp {
      val: key_val,
      is_owned_copy: false,
      panic_on_drop: Arc::clone(key_arm),
    }]],
    mutating_under_lock: Arc::clone(under_lock),
    dropped_under_lock: Arc::clone(dropped_lock),
    total_drops: Arc::clone(total_drops),
    panic_this_row,
    panic_on_drop: Arc::clone(row_arm),
  };

  #[derive(Clone, Default)]
  struct SyncBucketDropSchema {
    sec: Table<BucketDropRow, BucketDropPk, SecondaryIndex<BucketDropRow, BucketDropSecKey>>,
    multi: Table<BucketDropRow, BucketDropPk, MultiIndex<BucketDropRow, BucketDropMultiKey>>,
  }

  struct SyncBucketDropTxn {
    sec:
      radex::TableTxn<BucketDropRow, BucketDropPk, SecondaryIndex<BucketDropRow, BucketDropSecKey>>,
    multi:
      radex::TableTxn<BucketDropRow, BucketDropPk, MultiIndex<BucketDropRow, BucketDropMultiKey>>,
  }

  impl Schema for SyncBucketDropSchema {
    type Txn = SyncBucketDropTxn;
    fn begin(&self) -> Self::Txn {
      SyncBucketDropTxn {
        sec: self.sec.begin_table(),
        multi: self.multi.begin_table(),
      }
    }
    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        sec: Table::commit_table(&mut txn.sec),
        multi: Table::commit_table(&mut txn.multi),
      }
    }
    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.sec.notify_table_changes_since(&old.sec);
      self.multi.notify_table_changes_since(&old.multi);
    }
  }

  #[derive(Clone, Default)]
  struct UnsyncBucketDropSchema {
    sec: unsync::Table<
      BucketDropRow,
      BucketDropPk,
      unsync::SecondaryIndex<BucketDropRow, BucketDropSecKey>,
    >,
    multi: unsync::Table<
      BucketDropRow,
      BucketDropPk,
      unsync::MultiIndex<BucketDropRow, BucketDropMultiKey>,
    >,
  }

  struct UnsyncBucketDropTxn {
    sec: unsync::TableTxn<
      BucketDropRow,
      BucketDropPk,
      unsync::SecondaryIndex<BucketDropRow, BucketDropSecKey>,
    >,
    multi: unsync::TableTxn<
      BucketDropRow,
      BucketDropPk,
      unsync::MultiIndex<BucketDropRow, BucketDropMultiKey>,
    >,
  }

  impl Schema for UnsyncBucketDropSchema {
    type Txn = UnsyncBucketDropTxn;
    fn begin(&self) -> Self::Txn {
      UnsyncBucketDropTxn {
        sec: self.sec.begin_table(),
        multi: self.multi.begin_table(),
      }
    }
    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        sec: unsync::Table::commit_table(&mut txn.sec),
        multi: unsync::Table::commit_table(&mut txn.multi),
      }
    }
    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.sec.notify_table_changes_since(&old.sec);
      self.multi.notify_table_changes_since(&old.multi);
    }
  }

  // Test all 8 combinations: {sync, unsync} x {SecondaryIndex, MultiIndex} x {remove, insert}
  // on a freshly created 2-row bucket (absent from base) with panicking key & row destructors.
  for is_multi in [false, true] {
    for is_insert in [false, true] {
      // 1. Sync backend.
      {
        let db = radex::sync::Radex::<SyncBucketDropSchema>::default();
        let key_arm = Arc::new(AtomicBool::new(false));
        let under_lock = Arc::new(AtomicBool::new(false));
        let dropped_lock = Arc::new(AtomicUsize::new(0));
        let total_drops = Arc::new(AtomicUsize::new(0));
        let row_arm = Arc::new(AtomicBool::new(false));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          let r1 = mk_row(
            1,
            7,
            true,
            &key_arm,
            &under_lock,
            &dropped_lock,
            &total_drops,
            &row_arm,
          );
          let r2 = mk_row(
            2,
            7,
            false,
            &key_arm,
            &under_lock,
            &dropped_lock,
            &total_drops,
            &row_arm,
          );
          if is_multi {
            tx.multi.insert(r1).unwrap();
            tx.multi.insert(r2).unwrap();
          } else {
            tx.sec.insert(r1).unwrap();
            tx.sec.insert(r2).unwrap();
          }
          // Stage an optional 3rd row outside the catch_unwind closure so a remove-path unwind
          // never drops an unused local row while already unwinding.
          let mut r3_opt = is_insert.then(|| {
            mk_row(
              3,
              7,
              false,
              &key_arm,
              &under_lock,
              &dropped_lock,
              &total_drops,
              &row_arm,
            )
          });
          under_lock.store(true, Ordering::SeqCst);
          row_arm.store(true, Ordering::SeqCst);
          key_arm.store(true, Ordering::SeqCst);
          let op_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if is_multi {
              if is_insert {
                let _ = tx.multi.insert(r3_opt.take().unwrap());
              } else {
                let _ = tx.multi.remove(&1u64);
              }
            } else if is_insert {
              let _ = tx.sec.insert(r3_opt.take().unwrap());
            } else {
              let _ = tx.sec.remove(&1u64);
            }
          }));
          assert_eq!(
            op_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
            Some("bucket-key-drop-boom")
          );
          // Zero rows may drop while the writer lock is still held.
          assert_eq!(dropped_lock.load(Ordering::SeqCst), 0);
          under_lock.store(false, Ordering::SeqCst);
          tx.abort();
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("bucket-row-drop-boom")
        );
        assert_eq!(dropped_lock.load(Ordering::SeqCst), 0);
        assert!(total_drops.load(Ordering::SeqCst) >= 2);
      }

      // 2. Unsync backend.
      {
        let db = unsync::Radex::<UnsyncBucketDropSchema>::default();
        let key_arm = Arc::new(AtomicBool::new(false));
        let under_lock = Arc::new(AtomicBool::new(false));
        let dropped_lock = Arc::new(AtomicUsize::new(0));
        let total_drops = Arc::new(AtomicUsize::new(0));
        let row_arm = Arc::new(AtomicBool::new(false));

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          let r1 = mk_row(
            1,
            7,
            true,
            &key_arm,
            &under_lock,
            &dropped_lock,
            &total_drops,
            &row_arm,
          );
          let r2 = mk_row(
            2,
            7,
            false,
            &key_arm,
            &under_lock,
            &dropped_lock,
            &total_drops,
            &row_arm,
          );
          if is_multi {
            tx.multi.insert(r1).unwrap();
            tx.multi.insert(r2).unwrap();
          } else {
            tx.sec.insert(r1).unwrap();
            tx.sec.insert(r2).unwrap();
          }
          let mut r3_opt = is_insert.then(|| {
            mk_row(
              3,
              7,
              false,
              &key_arm,
              &under_lock,
              &dropped_lock,
              &total_drops,
              &row_arm,
            )
          });
          under_lock.store(true, Ordering::SeqCst);
          row_arm.store(true, Ordering::SeqCst);
          key_arm.store(true, Ordering::SeqCst);
          let op_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if is_multi {
              if is_insert {
                let _ = tx.multi.insert(r3_opt.take().unwrap());
              } else {
                let _ = tx.multi.remove(&1u64);
              }
            } else if is_insert {
              let _ = tx.sec.insert(r3_opt.take().unwrap());
            } else {
              let _ = tx.sec.remove(&1u64);
            }
          }));
          assert_eq!(
            op_res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
            Some("bucket-key-drop-boom")
          );
          assert_eq!(dropped_lock.load(Ordering::SeqCst), 0);
          under_lock.store(false, Ordering::SeqCst);
          tx.abort();
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("bucket-row-drop-boom")
        );
        assert_eq!(dropped_lock.load(Ordering::SeqCst), 0);
        assert!(total_drops.load(Ordering::SeqCst) >= 2);
      }
    }
  }
}

#[cfg(feature = "std")]
#[test]
fn panicking_validation_or_extractor_isolates_materialized_key_buffer_drop() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
  };
  use radex::{TableIndex, UniqueIndex};

  // `panic_drop_mode`:
  //   0 = disabled
  //   1 = panic only on `clone_depth == 1 && val == 4` (targets `radex`'s `pk_owned` buffer
  //       without triggering inside `iradix::Node::insert`'s deeper internal label/first clones)
  //   2 = panic on any owned copy (`clone_depth >= 1`)
  struct GuardComp {
    val: u8,
    clone_depth: u8,
    panic_on_clone: Arc<AtomicBool>,
    panic_drop_mode: Arc<AtomicU8>,
    drop_count: Arc<AtomicUsize>,
  }

  impl Clone for GuardComp {
    fn clone(&self) -> Self {
      if self.val == 2 && self.panic_on_clone.load(Ordering::SeqCst) {
        panic!("second-comp-clone-boom");
      }
      Self {
        val: self.val,
        clone_depth: self.clone_depth.saturating_add(1),
        panic_on_clone: Arc::clone(&self.panic_on_clone),
        panic_drop_mode: Arc::clone(&self.panic_drop_mode),
        drop_count: Arc::clone(&self.drop_count),
      }
    }
  }

  impl PartialEq for GuardComp {
    fn eq(&self, other: &Self) -> bool {
      self.val == other.val
    }
  }
  impl Eq for GuardComp {}
  impl PartialOrd for GuardComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for GuardComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      self.val.cmp(&other.val)
    }
  }

  impl Drop for GuardComp {
    fn drop(&mut self) {
      if self.clone_depth >= 1 {
        self.drop_count.fetch_add(1, Ordering::SeqCst);
        let mode = self.panic_drop_mode.load(Ordering::SeqCst);
        if mode == 2 || (mode == 1 && self.clone_depth == 1 && self.val == 4) {
          panic!("materialized-key-drop-boom");
        }
      }
    }
  }

  struct GuardRowInner {
    pk: Vec<GuardComp>,
    sec: [GuardComp; 1],
    tags: [[GuardComp; 1]; 1],
    panic_sec_extract: Arc<AtomicBool>,
    panic_multi_extract: Arc<AtomicBool>,
  }

  #[derive(Clone)]
  struct GuardRow(Arc<GuardRowInner>);
  impl CheapClone for GuardRow {}
  impl core::fmt::Debug for GuardRow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
      f.debug_struct("GuardRow")
        .field("pk_len", &self.0.pk.len())
        .finish()
    }
  }

  struct GuardPk;
  impl PrimaryKey<GuardRow> for GuardPk {
    type Key = [GuardComp];
    type Ref<'a> = &'a [GuardComp];
    fn extract(row: &GuardRow) -> Self::Ref<'_> {
      row.0.pk.as_slice()
    }
  }

  struct GuardSecKey;
  impl KeyExtractor<GuardRow> for GuardSecKey {
    const NAME: &'static str = "guard.sec";
    type Key = [GuardComp];
    type Ref<'a> = &'a [GuardComp];
    fn extract(row: &GuardRow) -> Option<Self::Ref<'_>> {
      if row.0.panic_sec_extract.load(Ordering::SeqCst) {
        panic!("validator-extractor-boom");
      }
      Some(row.0.sec.as_slice())
    }
  }

  struct GuardMultiKey;
  impl MultiKeyExtractor<GuardRow> for GuardMultiKey {
    const NAME: &'static str = "guard.multi";
    type Key = [GuardComp];
    type Ref<'a> = &'a [GuardComp];
    type Iter<'a> = core::iter::Map<
      core::slice::Iter<'a, [GuardComp; 1]>,
      fn(&'a [GuardComp; 1]) -> &'a [GuardComp],
    >;
    fn extract(row: &GuardRow) -> Self::Iter<'_> {
      if row.0.panic_multi_extract.load(Ordering::SeqCst) {
        panic!("multi-extractor-boom");
      }
      row
        .0
        .tags
        .iter()
        .map((|a: &[GuardComp; 1]| a.as_slice()) as fn(&[GuardComp; 1]) -> &[GuardComp])
    }
  }

  let assert_msg = |res: std::thread::Result<()>, expected: &str| {
    assert_eq!(
      res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
      Some(expected)
    );
  };

  let mk_comp = |val: u8,
                 clone_arm: &Arc<AtomicBool>,
                 drop_mode: &Arc<AtomicU8>,
                 drops: &Arc<AtomicUsize>| GuardComp {
    val,
    clone_depth: 0,
    panic_on_clone: Arc::clone(clone_arm),
    panic_drop_mode: Arc::clone(drop_mode),
    drop_count: Arc::clone(drops),
  };

  let mk_row = |pk: Vec<GuardComp>,
                sec: GuardComp,
                tag: GuardComp,
                sec_arm: &Arc<AtomicBool>,
                multi_arm: &Arc<AtomicBool>| {
    GuardRow(Arc::new(GuardRowInner {
      pk,
      sec: [sec],
      tags: [[tag]],
      panic_sec_extract: Arc::clone(sec_arm),
      panic_multi_extract: Arc::clone(multi_arm),
    }))
  };

  // 1. Clean and dirty TableTxn::insert where validator panics while pk_owned has multiple
  //    panicking Drop components, plus mid-materialization panic, normal-path pk_owned.drop_now()
  //    propagation, and remove_where predicate panic across multi-row RemovalPlanner buffers.
  macro_rules! verify_table_key_guard {
    ($table_ty:ty) => {{
      for pre_dirty in [false, true] {
        let clone_arm = Arc::new(AtomicBool::new(false));
        let drop_mode = Arc::new(AtomicU8::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let sec_arm = Arc::new(AtomicBool::new(false));
        let multi_arm = Arc::new(AtomicBool::new(false));

        let tbl = <$table_ty>::new();
        let mut tx = tbl.txn();
        if pre_dirty {
          let seed = mk_row(
            alloc::vec![mk_comp(9, &clone_arm, &drop_mode, &drops)],
            mk_comp(90, &clone_arm, &drop_mode, &drops),
            mk_comp(90, &clone_arm, &drop_mode, &drops),
            &sec_arm,
            &multi_arm,
          );
          tx.insert(seed).unwrap();
        }
        let incoming = mk_row(
          alloc::vec![
            mk_comp(1, &clone_arm, &drop_mode, &drops),
            mk_comp(3, &clone_arm, &drop_mode, &drops),
          ],
          mk_comp(10, &clone_arm, &drop_mode, &drops),
          mk_comp(10, &clone_arm, &drop_mode, &drops),
          &sec_arm,
          &multi_arm,
        );
        drops.store(0, Ordering::SeqCst);
        drop_mode.store(2, Ordering::SeqCst);
        sec_arm.store(true, Ordering::SeqCst);
        assert_msg(
          std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = tx.insert(incoming);
          })),
          "validator-extractor-boom",
        );
        assert!(drops.load(Ordering::SeqCst) >= 2);
        drop_mode.store(0, Ordering::SeqCst);
        sec_arm.store(false, Ordering::SeqCst);

        // Mid-materialization panic on 3rd PK component while 1st & 2nd both panic on drop.
        let three_comp = mk_row(
          alloc::vec![
            mk_comp(1, &clone_arm, &drop_mode, &drops),
            mk_comp(3, &clone_arm, &drop_mode, &drops),
            mk_comp(2, &clone_arm, &drop_mode, &drops),
          ],
          mk_comp(30, &clone_arm, &drop_mode, &drops),
          mk_comp(30, &clone_arm, &drop_mode, &drops),
          &sec_arm,
          &multi_arm,
        );
        drops.store(0, Ordering::SeqCst);
        clone_arm.store(true, Ordering::SeqCst);
        drop_mode.store(2, Ordering::SeqCst);
        assert_msg(
          std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = tx.insert(three_comp);
          })),
          "second-comp-clone-boom",
        );
        assert!(drops.load(Ordering::SeqCst) >= 2);
        clone_arm.store(false, Ordering::SeqCst);
        drop_mode.store(0, Ordering::SeqCst);

        // Normal-path pk_owned.drop_now() panic still propagates when validation and trie inserts
        // succeed (even with two panicking PK components), leaving tx invalidated.
        let ok_row = mk_row(
          alloc::vec![
            mk_comp(4, &clone_arm, &drop_mode, &drops),
            mk_comp(4, &clone_arm, &drop_mode, &drops),
          ],
          mk_comp(40, &clone_arm, &drop_mode, &drops),
          mk_comp(40, &clone_arm, &drop_mode, &drops),
          &sec_arm,
          &multi_arm,
        );
        drops.store(0, Ordering::SeqCst);
        drop_mode.store(1, Ordering::SeqCst);
        assert_msg(
          std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = tx.insert(ok_row);
          })),
          "materialized-key-drop-boom",
        );
        assert!(drops.load(Ordering::SeqCst) >= 2);
        drop_mode.store(0, Ordering::SeqCst);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.len())).is_err());
        drop(tx);
      }

      // remove_where predicate panic after rows 1 & 2 materialized multi-component PKs into
      // RemovalPlanner.data and RemovalPlanner.tip.
      {
        let clone_arm = Arc::new(AtomicBool::new(false));
        let drop_mode = Arc::new(AtomicU8::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let sec_arm = Arc::new(AtomicBool::new(false));
        let multi_arm = Arc::new(AtomicBool::new(false));
        let tbl = <$table_ty>::new();
        let mut tx = tbl.txn();
        for v in [1u8, 2u8, 3u8] {
          let r = mk_row(
            alloc::vec![
              mk_comp(v, &clone_arm, &drop_mode, &drops),
              mk_comp(v + 10, &clone_arm, &drop_mode, &drops),
            ],
            mk_comp(v + 40, &clone_arm, &drop_mode, &drops),
            mk_comp(v + 40, &clone_arm, &drop_mode, &drops),
            &sec_arm,
            &multi_arm,
          );
          tx.insert(r).unwrap();
        }
        let tbl = tx.commit();
        let mut tx = tbl.txn();
        let mut seen = 0usize;
        assert_msg(
          std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = tx.remove_where(|_| {
              seen += 1;
              if seen == 3 {
                drops.store(0, Ordering::SeqCst);
                drop_mode.store(2, Ordering::SeqCst);
                panic!("predicate-boom");
              }
              true
            });
          })),
          "predicate-boom",
        );
        assert_eq!(drops.load(Ordering::SeqCst), 7);
        drop_mode.store(0, Ordering::SeqCst);
        drop(tx);
      }
    }};
  }

  verify_table_key_guard!(Table<GuardRow, GuardPk, SecondaryIndex<GuardRow, GuardSecKey>>);
  verify_table_key_guard!(
    unsync::Table<GuardRow, GuardPk, unsync::SecondaryIndex<GuardRow, GuardSecKey>>
  );

  // 2. Standalone UniqueIndex, SecondaryIndex, and MultiIndex update buffers isolate secondary
  //    key-drop panics when the second extractor panics.
  macro_rules! verify_index_update_guard {
    ($uniq_ty:ty, $sec_ty:ty, $multi_ty:ty) => {{
      let clone_arm = Arc::new(AtomicBool::new(false));
      let drop_mode = Arc::new(AtomicU8::new(0));
      let drops = Arc::new(AtomicUsize::new(0));
      let old_sec_arm = Arc::new(AtomicBool::new(false));
      let new_sec_arm = Arc::new(AtomicBool::new(false));
      let old_multi_arm = Arc::new(AtomicBool::new(false));
      let new_multi_arm = Arc::new(AtomicBool::new(false));

      let old_row = mk_row(
        alloc::vec![mk_comp(1, &clone_arm, &drop_mode, &drops)],
        mk_comp(10, &clone_arm, &drop_mode, &drops),
        mk_comp(10, &clone_arm, &drop_mode, &drops),
        &old_sec_arm,
        &old_multi_arm,
      );
      let new_row = mk_row(
        alloc::vec![mk_comp(1, &clone_arm, &drop_mode, &drops)],
        mk_comp(11, &clone_arm, &drop_mode, &drops),
        mk_comp(11, &clone_arm, &drop_mode, &drops),
        &new_sec_arm,
        &new_multi_arm,
      );
      let pk = [mk_comp(1, &clone_arm, &drop_mode, &drops)];

      // UniqueIndex validate_update_clean, validate_update, and apply_update.
      let uidx = <$uniq_ty>::new();
      let mut utx = <$uniq_ty as TableIndex<GuardRow, GuardPk>>::begin(&uidx);
      drop_mode.store(2, Ordering::SeqCst);
      new_sec_arm.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$uniq_ty as TableIndex<GuardRow, GuardPk>>::validate_update_clean(
            &uidx, &pk, &old_row, &new_row,
          );
        })),
        "validator-extractor-boom",
      );
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$uniq_ty as TableIndex<GuardRow, GuardPk>>::validate_update(
            &utx, &pk, &old_row, &new_row,
          );
        })),
        "validator-extractor-boom",
      );
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$uniq_ty as TableIndex<GuardRow, GuardPk>>::apply_update(
            &mut utx, &pk, &old_row, &new_row,
          );
        })),
        "validator-extractor-boom",
      );

      // SecondaryIndex apply_update.
      let sidx = <$sec_ty>::new();
      let mut stx = <$sec_ty as TableIndex<GuardRow, GuardPk>>::begin(&sidx);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$sec_ty as TableIndex<GuardRow, GuardPk>>::apply_update(
            &mut stx, &pk, &old_row, &new_row,
          );
        })),
        "validator-extractor-boom",
      );
      new_sec_arm.store(false, Ordering::SeqCst);

      // MultiIndex apply_update (diff_multi_keys: new_set materialized, then old extractor panics).
      let midx = <$multi_ty>::new();
      let mut mtx = <$multi_ty as TableIndex<GuardRow, GuardPk>>::begin(&midx);
      old_multi_arm.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$multi_ty as TableIndex<GuardRow, GuardPk>>::apply_update(
            &mut mtx, &pk, &old_row, &new_row,
          );
        })),
        "multi-extractor-boom",
      );
      old_multi_arm.store(false, Ordering::SeqCst);
      drop_mode.store(0, Ordering::SeqCst);
      drop(utx);
      drop(stx);
      drop(mtx);
    }};
  }

  verify_index_update_guard!(
    UniqueIndex<GuardRow, GuardSecKey>,
    SecondaryIndex<GuardRow, GuardSecKey>,
    MultiIndex<GuardRow, GuardMultiKey>
  );
  verify_index_update_guard!(
    unsync::UniqueIndex<GuardRow, GuardSecKey>,
    unsync::SecondaryIndex<GuardRow, GuardSecKey>,
    unsync::MultiIndex<GuardRow, GuardMultiKey>
  );
}

#[cfg(feature = "std")]
#[test]
fn key_buf_guard_extend_reserves_before_obtaining_element() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, Ordering},
  };

  struct HintComp {
    val: u8,
    is_owned: bool,
    panic_on_drop: Arc<AtomicBool>,
  }
  impl Clone for HintComp {
    fn clone(&self) -> Self {
      Self {
        val: self.val,
        is_owned: true,
        panic_on_drop: Arc::clone(&self.panic_on_drop),
      }
    }
  }
  impl PartialEq for HintComp {
    fn eq(&self, other: &Self) -> bool {
      self.val == other.val
    }
  }
  impl Eq for HintComp {}
  impl PartialOrd for HintComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for HintComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      self.val.cmp(&other.val)
    }
  }
  impl Drop for HintComp {
    fn drop(&mut self) {
      if self.is_owned && self.panic_on_drop.load(Ordering::SeqCst) {
        panic!("hint-comp-drop-boom");
      }
    }
  }

  struct HintKey {
    comps: Vec<HintComp>,
    panic_first_hint: Arc<AtomicBool>,
    panic_after_yield_hint: Arc<AtomicBool>,
    panic_second_next: Arc<AtomicBool>,
  }

  struct HintIter<'a> {
    slice: &'a [HintComp],
    idx: usize,
    panic_first_hint: &'a AtomicBool,
    panic_after_yield_hint: &'a AtomicBool,
    panic_second_next: &'a AtomicBool,
  }

  impl<'a> Iterator for HintIter<'a> {
    type Item = &'a HintComp;

    fn next(&mut self) -> Option<Self::Item> {
      if self.idx == 1 && self.panic_second_next.load(Ordering::SeqCst) {
        panic!("second-next-boom");
      }
      let item = self.slice.get(self.idx)?;
      self.idx += 1;
      Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      if self.idx == 0 && self.panic_first_hint.load(Ordering::SeqCst) {
        panic!("initial-size-hint-boom");
      }
      if self.idx > 0 && self.panic_after_yield_hint.load(Ordering::SeqCst) {
        panic!("post-yield-size-hint-boom");
      }
      (0, None)
    }
  }

  impl radex::RadixKey for HintKey {
    type Component<'a> = &'a HintComp;
    type Owned = HintComp;
    type Iter<'a> = HintIter<'a>;

    fn components(&self) -> Self::Iter<'_> {
      HintIter {
        slice: self.comps.as_slice(),
        idx: 0,
        panic_first_hint: &self.panic_first_hint,
        panic_after_yield_hint: &self.panic_after_yield_hint,
        panic_second_next: &self.panic_second_next,
      }
    }

    fn to_owned(c: Self::Component<'_>) -> Self::Owned {
      c.clone()
    }

    fn compare(owned: &Self::Owned, walked: Self::Component<'_>) -> CmpOrd {
      owned.cmp(walked)
    }
  }

  #[derive(Clone)]
  struct HintRow(Arc<HintKey>);
  impl CheapClone for HintRow {}

  struct HintPk;
  impl PrimaryKey<HintRow> for HintPk {
    type Key = HintKey;
    type Ref<'a> = &'a HintKey;
    fn extract(row: &HintRow) -> Self::Ref<'_> {
      &row.0
    }
  }

  let assert_msg = |res: std::thread::Result<()>, expected: &str| {
    assert_eq!(
      res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
      Some(expected)
    );
  };

  macro_rules! verify_hint_extend {
    ($table_ty:ty) => {{
      let drop_arm = Arc::new(AtomicBool::new(false));
      let first_hint = Arc::new(AtomicBool::new(false));
      let after_yield_hint = Arc::new(AtomicBool::new(true));
      let second_next = Arc::new(AtomicBool::new(false));
      let mk = |vals: &[u8]| {
        HintRow(Arc::new(HintKey {
          comps: vals
            .iter()
            .map(|&val| HintComp {
              val,
              is_owned: false,
              panic_on_drop: Arc::clone(&drop_arm),
            })
            .collect(),
          panic_first_hint: Arc::clone(&first_hint),
          panic_after_yield_hint: Arc::clone(&after_yield_hint),
          panic_second_next: Arc::clone(&second_next),
        }))
      };

      // 1. `KeyBufGuard::extend` calls `size_hint` only before obtaining any element, so an
      //    iterator whose `size_hint` would panic if polled after `next()` succeeds cleanly.
      let tbl = <$table_ty>::new();
      let mut tx = tbl.txn();
      assert!(tx.insert(mk(&[1, 2, 3])).is_ok());
      assert_eq!(tx.len(), 1);

      // 2. A panic in the initial `size_hint()` runs before any owned component is produced.
      drop_arm.store(true, Ordering::SeqCst);
      first_hint.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.insert(mk(&[4, 5]));
        })),
        "initial-size-hint-boom",
      );
      first_hint.store(false, Ordering::SeqCst);

      // 3. A panic in `next()` on the 2nd component isolates dropping the 1st owned component.
      second_next.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = tx.insert(mk(&[6, 7]));
        })),
        "second-next-boom",
      );
      second_next.store(false, Ordering::SeqCst);
      drop_arm.store(false, Ordering::SeqCst);
      drop(tx);
    }};
  }

  verify_hint_extend!(Table<HintRow, HintPk>);
  verify_hint_extend!(unsync::Table<HintRow, HintPk>);
}

#[cfg(feature = "std")]
#[test]
fn bucket_comparisons_guard_temporary_and_avoid_internal_clones() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
  };

  struct CmpComp {
    val: u8,
    is_owned: bool,
    clones: Arc<AtomicUsize>,
    panic_on_cmp: Arc<AtomicBool>,
    panic_on_drop: Arc<AtomicBool>,
  }
  impl Clone for CmpComp {
    fn clone(&self) -> Self {
      self.clones.fetch_add(1, Ordering::SeqCst);
      Self {
        val: self.val,
        is_owned: true,
        clones: Arc::clone(&self.clones),
        panic_on_cmp: Arc::clone(&self.panic_on_cmp),
        panic_on_drop: Arc::clone(&self.panic_on_drop),
      }
    }
  }
  impl PartialEq for CmpComp {
    fn eq(&self, other: &Self) -> bool {
      self.cmp(other) == CmpOrd::Equal
    }
  }
  impl Eq for CmpComp {}
  impl PartialOrd for CmpComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for CmpComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      if self.panic_on_cmp.load(Ordering::SeqCst) {
        panic!("cmp-boom");
      }
      self.val.cmp(&other.val)
    }
  }
  impl Drop for CmpComp {
    fn drop(&mut self) {
      if self.is_owned && self.panic_on_drop.load(Ordering::SeqCst) {
        panic!("cmp-comp-drop-boom");
      }
    }
  }

  struct CmpRowInner {
    pk: [CmpComp; 1],
    sec: u64,
  }
  #[derive(Clone)]
  struct CmpRow(Arc<CmpRowInner>);
  impl CheapClone for CmpRow {}
  impl core::fmt::Debug for CmpRow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
      f.debug_struct("CmpRow").field("sec", &self.0.sec).finish()
    }
  }

  struct CmpPk;
  impl PrimaryKey<CmpRow> for CmpPk {
    type Key = [CmpComp];
    type Ref<'a> = &'a [CmpComp];
    fn extract(row: &CmpRow) -> Self::Ref<'_> {
      row.0.pk.as_slice()
    }
  }
  struct CmpSec;
  impl KeyExtractor<CmpRow> for CmpSec {
    const NAME: &'static str = "cmp.sec";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &CmpRow) -> Option<Self::Ref<'_>> {
      Some(&row.0.sec)
    }
  }

  let mk_comp = |val: u8,
                 clones: &Arc<AtomicUsize>,
                 cmp_arm: &Arc<AtomicBool>,
                 drop_arm: &Arc<AtomicBool>| CmpComp {
    val,
    is_owned: false,
    clones: Arc::clone(clones),
    panic_on_cmp: Arc::clone(cmp_arm),
    panic_on_drop: Arc::clone(drop_arm),
  };
  let mk_row = |val: u8,
                sec: u64,
                clones: &Arc<AtomicUsize>,
                cmp_arm: &Arc<AtomicBool>,
                drop_arm: &Arc<AtomicBool>| {
    CmpRow(Arc::new(CmpRowInner {
      pk: [mk_comp(val, clones, cmp_arm, drop_arm)],
      sec,
    }))
  };

  let assert_msg = |res: std::thread::Result<()>, expected: &str| {
    assert_eq!(
      res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
      Some(expected)
    );
  };

  // 1. Public Bucket::{get, insert, remove} guard the temporary owned component during `cmp`.
  macro_rules! verify_public_bucket {
    ($bucket_ty:ty) => {{
      let clones = Arc::new(AtomicUsize::new(0));
      let cmp_arm = Arc::new(AtomicBool::new(false));
      let drop_arm = Arc::new(AtomicBool::new(false));
      let r1 = mk_row(1, 7, &clones, &cmp_arm, &drop_arm);
      let r2 = mk_row(2, 7, &clones, &cmp_arm, &drop_arm);
      let q = [mk_comp(2, &clones, &cmp_arm, &drop_arm)];
      let b = <$bucket_ty>::single(r1);

      cmp_arm.store(true, Ordering::SeqCst);
      drop_arm.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = b.get::<CmpPk, _>(q.as_slice());
        })),
        "cmp-boom",
      );
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = b.clone().insert::<CmpPk, _>(q.as_slice(), r2.clone());
        })),
        "cmp-boom",
      );
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = b.clone().remove::<CmpPk, _>(q.as_slice());
        })),
        "cmp-boom",
      );
      cmp_arm.store(false, Ordering::SeqCst);
      drop_arm.store(false, Ordering::SeqCst);
    }};
  }

  verify_public_bucket!(radex::Bucket<CmpRow>);
  verify_public_bucket!(unsync::Bucket<CmpRow>);

  // 2. Internal SecondaryIndex bucket insertion & batch removal use `cmp_owned_to_key` (no extra
  //    temporary component clones) and isolate unwinds when `cmp` + `drop` both panic.
  macro_rules! verify_table_bucket_cmp {
    ($table_ty:ty, $idx_ty:ty) => {{
      let clones = Arc::new(AtomicUsize::new(0));
      let cmp_arm = Arc::new(AtomicBool::new(false));
      let drop_arm = Arc::new(AtomicBool::new(false));
      let tbl = <$table_ty>::new();
      let mut tx = tbl.txn();
      tx.insert(mk_row(1, 7, &clones, &cmp_arm, &drop_arm))
        .unwrap();
      let tbl = tx.commit();

      // Inserting a second row into the occupied bucket at sec=7 compares against row 1's PK.
      let mut tx2 = tbl.txn();
      let r2 = mk_row(2, 7, &clones, &cmp_arm, &drop_arm);
      tx2.insert(r2).unwrap();
      let tbl2 = tx2.commit();

      // `remove_prefix` invokes `bucket_txn_remove_group` -> `cur.contains_pk`.
      let mut tx3 = tbl2.txn();
      clones.store(0, Ordering::SeqCst);
      let empty_prefix: &[CmpComp] = &[];
      assert_eq!(tx3.remove_prefix(empty_prefix), 2);
      // Only `pk_buf` materialization clones occur (1 per row = 2), ZERO clones inside `contains_pk`!
      assert_eq!(clones.load(Ordering::SeqCst), 2);
      let done = tx3.commit();
      assert!(done.is_empty());
      assert!(done.indexes().is_empty());

      // Panicking `cmp` + panicking `drop` during occupied-bucket `apply_insert` does not abort.
      let mut stx = <$idx_ty as radex::TableIndex<CmpRow, CmpPk>>::begin(tbl.indexes());
      let r3 = mk_row(3, 7, &clones, &cmp_arm, &drop_arm);
      let pk3 = [mk_comp(3, &clones, &cmp_arm, &drop_arm)];
      cmp_arm.store(true, Ordering::SeqCst);
      drop_arm.store(true, Ordering::SeqCst);
      assert_msg(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$idx_ty as radex::TableIndex<CmpRow, CmpPk>>::apply_insert(&mut stx, pk3.as_slice(), &r3);
        })),
        "cmp-boom",
      );
      cmp_arm.store(false, Ordering::SeqCst);
      drop_arm.store(false, Ordering::SeqCst);
      drop(stx);
    }};
  }

  verify_table_bucket_cmp!(
    Table<CmpRow, CmpPk, SecondaryIndex<CmpRow, CmpSec>>,
    SecondaryIndex<CmpRow, CmpSec>
  );
  verify_table_bucket_cmp!(
    unsync::Table<CmpRow, CmpPk, unsync::SecondaryIndex<CmpRow, CmpSec>>,
    unsync::SecondaryIndex<CmpRow, CmpSec>
  );
}

#[cfg(feature = "std")]
#[test]
fn removal_planner_finish_propagates_drop_panic_during_outer_unwind() {
  use core::{
    cmp::Ordering as CmpOrd,
    sync::atomic::{AtomicBool, Ordering},
  };

  // Panics only when `clone_depth == 2` (the copies owned by `RemovalPlanner::{data, tip}`),
  // letting `key_buf` (`clone_depth == 1`) drop cleanly so the panic fires inside
  // `RemovalPlanner::finish()` itself.
  struct PlanComp {
    val: u8,
    clone_depth: u8,
    panic_depth2: Arc<AtomicBool>,
  }
  impl Clone for PlanComp {
    fn clone(&self) -> Self {
      Self {
        val: self.val,
        clone_depth: self.clone_depth.saturating_add(1),
        panic_depth2: Arc::clone(&self.panic_depth2),
      }
    }
  }
  impl PartialEq for PlanComp {
    fn eq(&self, other: &Self) -> bool {
      self.val == other.val
    }
  }
  impl Eq for PlanComp {}
  impl PartialOrd for PlanComp {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
      Some(self.cmp(other))
    }
  }
  impl Ord for PlanComp {
    fn cmp(&self, other: &Self) -> CmpOrd {
      self.val.cmp(&other.val)
    }
  }
  impl Drop for PlanComp {
    fn drop(&mut self) {
      if self.clone_depth == 2 && self.panic_depth2.load(Ordering::SeqCst) {
        panic!("planner-key-drop-boom");
      }
    }
  }

  struct PlanRowInner {
    id: u8,
    pk: [PlanComp; 1],
  }
  #[derive(Clone)]
  struct PlanRow(Arc<PlanRowInner>);
  impl CheapClone for PlanRow {}

  struct PlanPk;
  impl PrimaryKey<PlanRow> for PlanPk {
    type Key = [PlanComp];
    type Ref<'a> = &'a [PlanComp];
    fn extract(row: &PlanRow) -> Self::Ref<'_> {
      row.0.pk.as_slice()
    }
  }

  struct OnUnwind<F: FnOnce()>(Option<F>);
  impl<F: FnOnce()> Drop for OnUnwind<F> {
    fn drop(&mut self) {
      if let Some(f) = self.0.take() {
        f();
      }
    }
  }

  macro_rules! verify_planner_finish {
    ($table_ty:ty) => {{
      for remove_all in [true, false] {
        let panic_depth2 = Arc::new(AtomicBool::new(false));
        let mk_row = |id: u8| {
          PlanRow(Arc::new(PlanRowInner {
            id,
            pk: [PlanComp {
              val: id,
              clone_depth: 0,
              panic_depth2: Arc::clone(&panic_depth2),
            }],
          }))
        };
        let tbl = <$table_ty>::new();
        let mut init = tbl.txn();
        assert!(init.insert(mk_row(1)).is_ok());
        if !remove_all {
          assert!(init.insert(mk_row(2)).is_ok());
        }
        let committed = init.commit();
        let expected_len = committed.len();

        let observed_msg = Arc::new(std::sync::Mutex::new(None::<&'static str>));
        let observed_len = Arc::new(core::sync::atomic::AtomicUsize::new(0));
        let observed_msg_c = Arc::clone(&observed_msg);
        let observed_len_c = Arc::clone(&observed_len);
        let panic_depth2_c = Arc::clone(&panic_depth2);

        let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
          let _guard = OnUnwind(Some(move || {
            assert!(std::thread::panicking());
            let mut tx = committed.txn();
            panic_depth2_c.store(true, Ordering::SeqCst);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
              if remove_all {
                tx.remove_where(|_| true)
              } else {
                tx.remove_where(|r| r.0.id == 1)
              }
            }));
            panic_depth2_c.store(false, Ordering::SeqCst);
            let msg = res
              .err()
              .and_then(|p| p.downcast_ref::<&'static str>().copied());
            *observed_msg_c.lock().unwrap() = msg;
            observed_len_c.store(tx.len(), Ordering::SeqCst);
            drop(tx);
          }));
          panic!("outer-unwind");
        }));
        assert_eq!(
          outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("outer-unwind")
        );
        assert_eq!(*observed_msg.lock().unwrap(), Some("planner-key-drop-boom"));
        assert_eq!(observed_len.load(Ordering::SeqCst), expected_len);
      }
    }};
  }

  verify_planner_finish!(Table<PlanRow, PlanPk>);
  verify_planner_finish!(unsync::Table<PlanRow, PlanPk>);
}
