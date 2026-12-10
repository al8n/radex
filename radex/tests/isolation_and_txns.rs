extern crate alloc;

use alloc::{rc::Rc, string::String, sync::Arc, vec::Vec};
use core::cell::RefCell;

use radex::{
  CheapClone, KeyExtractor, PrimaryKey, Schema, SchemaTable, SecondaryIndex, Table, unsync,
};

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

  fn commit(txn: Self::Txn) -> Self {
    Self {
      primary_tbl: Table::commit_table(txn.primary_tbl),
      audit_tbl: Table::commit_table(txn.audit_tbl),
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
    fn commit(txn: Self::Txn) -> Self {
      Self {
        users: unsync::Table::commit_table(txn.users),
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

    fn commit(txn: Self::Txn) -> Self {
      Self {
        arm: txn.arm,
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

    fn commit(_txn: Self::Txn) -> Self {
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
