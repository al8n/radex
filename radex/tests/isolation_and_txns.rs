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
      // Concurrent read while Writer 1 holds the mutex; must see v0 and not k2.
      let mut reader = rdb.reader();
      let snap = reader.read();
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
    assert_eq!(db.snapshot().primary_tbl.get("k1").unwrap().note, "v1");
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

    let sdb = radex::sync::Radex::<MultiTableSchema>::default();
    let slog = Mutex::new(String::new());
    let sres = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = sdb.write();
      tx.primary_tbl.insert(obj("s1", "t", "committed")).unwrap();
      tx.defer(|| slog.lock().unwrap().push('c'));
      tx.defer(|| {
        slog.lock().unwrap().push('b');
        panic!("second-boom");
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
    assert_eq!(sdb.snapshot().primary_tbl.len(), 1);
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
fn sync_commit_panic_releases_writer_lock_and_discards_deferred() {
  use core::sync::atomic::{AtomicBool, Ordering};

  #[derive(Clone, Default)]
  struct PanicCommitSchema {
    panic_next: Arc<AtomicBool>,
    version: u64,
  }

  struct PanicCommitTxn {
    panic_next: Arc<AtomicBool>,
    next_version: u64,
  }

  impl Schema for PanicCommitSchema {
    type Txn = PanicCommitTxn;

    fn begin(&self) -> Self::Txn {
      PanicCommitTxn {
        panic_next: Arc::clone(&self.panic_next),
        next_version: self.version + 1,
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      if txn.panic_next.swap(false, Ordering::SeqCst) {
        panic!("pre-publish-commit-boom");
      }
      Self {
        panic_next: txn.panic_next,
        version: txn.next_version,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  let db = radex::sync::Radex::<PanicCommitSchema>::default();
  db.snapshot().panic_next.store(true, Ordering::SeqCst);
  let ran = Arc::new(AtomicBool::new(false));
  let ran_cb = Arc::clone(&ran);
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    let _ = &mut *tx;
    tx.defer(move || ran_cb.store(true, Ordering::SeqCst));
    tx.commit();
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"pre-publish-commit-boom")
  );
  assert!(!ran.load(Ordering::SeqCst));
  assert_eq!(db.snapshot().version, 0);

  // Writer mutex was released on unwind; a subsequent commit succeeds cleanly.
  {
    let mut tx = db.write();
    let _ = &mut *tx;
    tx.commit();
  }
  assert_eq!(db.snapshot().version, 1);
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

    fn commit(mut txn: Self::Txn) -> Self {
      // Drop any held borrow before reentrantly committing another writer (for Case 2).
      txn._borrow = None;
      if let Some(other_db) = txn.commit_other.take() {
        let mut other = other_db.write();
        let _ = &mut *other;
        other.commit();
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
  let _ = &mut *older;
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
  {
    let mut newer = db.write();
    let _ = &mut *newer;
    newer.commit();
  }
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

    fn commit(txn: Self::Txn) -> Self {
      Self(txn)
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

  // Test both uncommitted cleanup paths (explicit abort and implicit drop).
  for mode in ["abort", "drop"] {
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
    assert_eq!(
      payload.downcast_ref::<&str>(),
      Some(&"capture-drop-boom"),
      "wrong panic payload in mode {mode}"
    );
  }
}

#[cfg(feature = "std")]
#[test]
fn sync_table_phase2_panic_invalidates_txn_and_preserves_committed_state() {
  use core::sync::atomic::{AtomicBool, Ordering};

  #[derive(Debug)]
  struct TrackedRow {
    id: u64,
    panic_on_extract: bool,
    dropped: Arc<AtomicBool>,
  }

  impl Drop for TrackedRow {
    fn drop(&mut self) {
      self.dropped.store(true, Ordering::SeqCst);
    }
  }

  type RowArc = Arc<TrackedRow>;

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

    fn commit(txn: Self::Txn) -> Self {
      Self {
        rows: Table::commit_table(txn.rows),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.rows.notify_table_changes_since(&old.rows);
    }
  }

  // Case 1: Catch Phase 2 panic while `tx` is held; verify invalidated reads/commit panic, and
  // aborting releases staged rows and the writer mutex without modifying committed state.
  let db = radex::sync::Radex::<Phase2Schema>::default();
  let row1_dropped = Arc::new(AtomicBool::new(false));
  let row2_dropped = Arc::new(AtomicBool::new(false));

  let mut tx = db.write();
  tx.rows
    .insert(Arc::new(TrackedRow {
      id: 1,
      panic_on_extract: false,
      dropped: Arc::clone(&row1_dropped),
    }))
    .unwrap();
  assert!(!row1_dropped.load(Ordering::SeqCst));

  let row2 = Arc::new(TrackedRow {
    id: 2,
    panic_on_extract: true,
    dropped: Arc::clone(&row2_dropped),
  });
  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = tx.rows.insert(row2);
  }));
  assert_eq!(
    panic_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"phase2-extractor-boom")
  );
  // Invalidated table rejects further reads and mutations.
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.rows.len())).is_err());

  tx.abort();
  assert!(row1_dropped.load(Ordering::SeqCst));
  assert!(row2_dropped.load(Ordering::SeqCst));
  assert!(db.snapshot().rows.is_empty());

  // Case 2: Uncaught Phase 2 panic unwinds `tx`, releases writer lock, and leaves db usable.
  let unwind_dropped = Arc::new(AtomicBool::new(false));
  let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    tx.rows
      .insert(Arc::new(TrackedRow {
        id: 10,
        panic_on_extract: false,
        dropped: Arc::clone(&unwind_dropped),
      }))
      .unwrap();
    let _ = tx.rows.insert(Arc::new(TrackedRow {
      id: 20,
      panic_on_extract: true,
      dropped: Arc::new(AtomicBool::new(false)),
    }));
  }));
  assert_eq!(
    unwind_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"phase2-extractor-boom")
  );
  assert!(unwind_dropped.load(Ordering::SeqCst));
  assert!(db.snapshot().rows.is_empty());

  // Follow-up write succeeds cleanly.
  let mut next_tx = db.write();
  next_tx
    .rows
    .insert(Arc::new(TrackedRow {
      id: 30,
      panic_on_extract: false,
      dropped: Arc::new(AtomicBool::new(false)),
    }))
    .unwrap();
  next_tx.commit();
  assert_eq!(db.snapshot().rows.len(), 1);
}

#[test]
fn unsync_table_phase2_panic_invalidates_txn_and_preserves_committed_state() {
  use core::cell::Cell;

  #[derive(Debug)]
  struct UnsyncTrackedRow {
    id: u64,
    panic_on_extract: bool,
    dropped: Rc<Cell<bool>>,
  }

  impl Drop for UnsyncTrackedRow {
    fn drop(&mut self) {
      self.dropped.set(true);
    }
  }

  type RowRc = Rc<UnsyncTrackedRow>;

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

    fn commit(txn: Self::Txn) -> Self {
      Self {
        rows: unsync::Table::commit_table(txn.rows),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.rows.notify_table_changes_since(&old.rows);
    }
  }

  let db = unsync::Radex::<UnsyncPhase2Schema>::default();
  let row1_dropped = Rc::new(Cell::new(false));
  let row2_dropped = Rc::new(Cell::new(false));

  let mut tx = db.write();
  tx.rows
    .insert(Rc::new(UnsyncTrackedRow {
      id: 1,
      panic_on_extract: false,
      dropped: Rc::clone(&row1_dropped),
    }))
    .unwrap();
  assert!(!row1_dropped.get());

  let row2 = Rc::new(UnsyncTrackedRow {
    id: 2,
    panic_on_extract: true,
    dropped: Rc::clone(&row2_dropped),
  });
  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _ = tx.rows.insert(row2);
  }));
  assert_eq!(
    panic_res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-phase2-extractor-boom")
  );
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.rows.len())).is_err());

  tx.abort();
  assert!(row1_dropped.get());
  assert!(row2_dropped.get());
  assert!(db.snapshot().rows.is_empty());
}

#[test]
fn standalone_builtin_index_txn_invalidates_after_mid_mutation_panic() {
  use radex::{MultiIndex, MultiKeyExtractor, TableIndex, UniqueIndex};

  #[derive(Debug, Clone)]
  struct PanicRow {
    id: u64,
    key: u64,
    panic_on_extract: bool,
  }
  impl CheapClone for PanicRow {}

  struct PanicRowPk;
  impl PrimaryKey<PanicRow> for PanicRowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &PanicRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct PanicSingleKey;
  impl KeyExtractor<PanicRow> for PanicSingleKey {
    const NAME: &'static str = "panic.single";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &PanicRow) -> Option<Self::Ref<'_>> {
      if row.panic_on_extract {
        panic!("index-extract-boom");
      }
      Some(&row.key)
    }
  }

  struct PanicMultiKey;
  impl MultiKeyExtractor<PanicRow> for PanicMultiKey {
    const NAME: &'static str = "panic.multi";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    type Iter<'a> = core::option::IntoIter<&'a u64>;
    fn extract(row: &PanicRow) -> Self::Iter<'_> {
      if row.panic_on_extract {
        panic!("multi-extract-boom");
      }
      Some(&row.key).into_iter()
    }
  }

  let ok_row = PanicRow {
    id: 1,
    key: 10,
    panic_on_extract: false,
  };
  let bad_row = PanicRow {
    id: 2,
    key: 20,
    panic_on_extract: true,
  };
  let pk1 = 1u64.to_be_bytes();
  let pk2 = 2u64.to_be_bytes();

  macro_rules! check_index_invalidation {
    ($ty:ty, $idx:expr) => {{
      let idx: $ty = $idx;
      let mut txn = <$ty as TableIndex<PanicRow, PanicRowPk>>::begin(&idx);
      <$ty as TableIndex<PanicRow, PanicRowPk>>::apply_insert(&mut txn, &pk1, &ok_row);
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$ty as TableIndex<PanicRow, PanicRowPk>>::apply_insert(&mut txn, &pk2, &bad_row);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = txn.trie();
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$ty as TableIndex<PanicRow, PanicRowPk>>::validate_insert(&txn, &pk1, &ok_row);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$ty as TableIndex<PanicRow, PanicRowPk>>::validate_update(
            &txn, &pk1, &ok_row, &ok_row,
          );
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          <$ty as TableIndex<PanicRow, PanicRowPk>>::remove(&mut txn, &pk1, &ok_row);
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$ty as TableIndex<PanicRow, PanicRowPk>>::commit(txn);
        }))
        .is_err()
      );
    }};
  }

  check_index_invalidation!(
    UniqueIndex<PanicRow, PanicSingleKey>,
    UniqueIndex::<PanicRow, PanicSingleKey>::new()
  );
  check_index_invalidation!(
    SecondaryIndex<PanicRow, PanicSingleKey>,
    SecondaryIndex::<PanicRow, PanicSingleKey>::new()
  );
  check_index_invalidation!(
    MultiIndex<PanicRow, PanicMultiKey>,
    MultiIndex::<PanicRow, PanicMultiKey>::new()
  );
  check_index_invalidation!(
    unsync::UniqueIndex<PanicRow, PanicSingleKey>,
    unsync::UniqueIndex::<PanicRow, PanicSingleKey>::new()
  );
  check_index_invalidation!(
    unsync::SecondaryIndex<PanicRow, PanicSingleKey>,
    unsync::SecondaryIndex::<PanicRow, PanicSingleKey>::new()
  );
  check_index_invalidation!(
    unsync::MultiIndex<PanicRow, PanicMultiKey>,
    unsync::MultiIndex::<PanicRow, PanicMultiKey>::new()
  );
}

#[test]
fn optional_unique_index_clone_drop_panic_invalidates_composite_txn() {
  use core::cell::Cell;
  use radex::{TableIndex, UniqueIndex};

  #[derive(Debug)]
  struct DropPanicCloneRow {
    id: u64,
    opt_unique: Option<u64>,
    sec_key: u64,
    arm_drop_panic: Rc<Cell<bool>>,
    is_clone: bool,
  }

  impl Clone for DropPanicCloneRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        opt_unique: self.opt_unique,
        sec_key: self.sec_key,
        arm_drop_panic: Rc::clone(&self.arm_drop_panic),
        is_clone: true,
      }
    }
  }

  impl CheapClone for DropPanicCloneRow {}

  impl Drop for DropPanicCloneRow {
    fn drop(&mut self) {
      if self.is_clone && self.arm_drop_panic.replace(false) {
        panic!("unused-clone-drop-boom");
      }
    }
  }

  struct RowPk;
  impl PrimaryKey<DropPanicCloneRow> for RowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &DropPanicCloneRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct OptUniqueKey;
  impl KeyExtractor<DropPanicCloneRow> for OptUniqueKey {
    const NAME: &'static str = "drop_panic.opt_unique";
    const ALLOW_MISSING: bool = true;
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &DropPanicCloneRow) -> Option<Self::Ref<'_>> {
      row.opt_unique.as_ref()
    }
  }

  struct SecKey;
  impl KeyExtractor<DropPanicCloneRow> for SecKey {
    const NAME: &'static str = "drop_panic.sec";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &DropPanicCloneRow) -> Option<Self::Ref<'_>> {
      Some(&row.sec_key)
    }
  }

  let pk1 = 1u64.to_be_bytes();

  macro_rules! check_composite {
    ($idx_ty:ty, $idx_val:expr) => {{
      let arm = Rc::new(Cell::new(false));
      let old_row = DropPanicCloneRow {
        id: 1,
        opt_unique: Some(10),
        sec_key: 100,
        arm_drop_panic: Rc::clone(&arm),
        is_clone: false,
      };
      let new_none_row = DropPanicCloneRow {
        id: 1,
        opt_unique: None,
        sec_key: 200,
        arm_drop_panic: Rc::clone(&arm),
        is_clone: false,
      };

      // Case 1: apply_update Some -> None panics while dropping unused clone; composite cannot commit.
      let idx: $idx_ty = $idx_val;
      let mut txn = <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::begin(&idx);
      <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::apply_insert(&mut txn, &pk1, &old_row);
      arm.set(true);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::apply_update(
          &mut txn,
          &pk1,
          &old_row,
          &new_none_row,
        );
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"unused-clone-drop-boom")
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = txn.0.trie();
        }))
        .is_err()
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::commit(txn);
        }))
        .is_err()
      );

      // Case 2a: apply_insert with None key does not clone or drop a row in UniqueIndex.
      let mut txn2 = <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::begin(&idx);
      arm.set(true);
      <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::apply_insert(
        &mut txn2,
        &pk1,
        &new_none_row,
      );
      assert!(arm.get());

      // Case 2b: apply_insert overwriting an existing key panics while dropping the displaced
      // clone before invalidated is cleared; composite cannot commit.
      arm.set(false);
      <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::apply_insert(&mut txn2, &pk1, &old_row);
      arm.set(true);
      let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::apply_insert(&mut txn2, &pk1, &old_row);
      }));
      assert_eq!(
        res2.unwrap_err().downcast_ref::<&str>(),
        Some(&"unused-clone-drop-boom")
      );
      assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let _ = <$idx_ty as TableIndex<DropPanicCloneRow, RowPk>>::commit(txn2);
        }))
        .is_err()
      );
    }};
  }

  check_composite!(
    (
      UniqueIndex<DropPanicCloneRow, OptUniqueKey>,
      SecondaryIndex<DropPanicCloneRow, SecKey>,
    ),
    (UniqueIndex::new(), SecondaryIndex::new())
  );
  check_composite!(
    (
      unsync::UniqueIndex<DropPanicCloneRow, OptUniqueKey>,
      unsync::SecondaryIndex<DropPanicCloneRow, SecKey>,
    ),
    (unsync::UniqueIndex::new(), unsync::SecondaryIndex::new())
  );
}

#[test]
fn unique_index_unchanged_key_update_drops_displaced_row_after_extractor_guard() {
  use radex::{TableIndex, UniqueIndex};

  #[derive(Debug)]
  struct SharedCellRow {
    id: u64,
    key: u64,
    rev: u64,
    shared: Rc<RefCell<u64>>,
  }

  impl Clone for SharedCellRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        key: self.key,
        rev: self.rev,
        shared: Rc::clone(&self.shared),
      }
    }
  }

  impl CheapClone for SharedCellRow {}

  impl Drop for SharedCellRow {
    fn drop(&mut self) {
      // Mutably borrows the exact RefCell borrowed by `SharedCellKey::extract`.
      *self.shared.borrow_mut() += 1;
    }
  }

  struct RowPk;
  impl PrimaryKey<SharedCellRow> for RowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &SharedCellRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct SharedCellKey;
  impl KeyExtractor<SharedCellRow> for SharedCellKey {
    const NAME: &'static str = "shared_cell.unique";
    type Key = u64;
    type Ref<'a> = core::cell::RefMut<'a, u64>;
    fn extract(row: &SharedCellRow) -> Option<Self::Ref<'_>> {
      let mut guard = row.shared.borrow_mut();
      *guard = row.key;
      Some(guard)
    }
  }

  let shared = Rc::new(RefCell::new(0u64));
  let mk = |rev: u64, key: u64| SharedCellRow {
    id: 1,
    key,
    rev,
    shared: Rc::clone(&shared),
  };

  // Sync Table + UniqueIndex: unchanged-key update and changed-key update must not borrow-conflict.
  let tbl = Table::<SharedCellRow, RowPk, UniqueIndex<SharedCellRow, SharedCellKey>>::new();
  let mut tx = tbl.txn();
  tx.insert(mk(1, 42)).unwrap();
  tx.insert(mk(2, 42)).unwrap();
  let snap1 = tx.commit();
  assert_eq!(snap1.indexes().get(&42u64).unwrap().rev, 2);

  let mut tx = snap1.txn();
  tx.insert(mk(3, 42)).unwrap();
  tx.insert(mk(4, 99)).unwrap();
  let snap2 = tx.commit();
  assert!(snap2.indexes().get(&42u64).is_none());
  assert_eq!(snap2.indexes().get(&99u64).unwrap().rev, 4);

  // Direct sync UniqueIndex::apply_insert overwrite must also drop displaced row after guard.
  let mut u_txn =
    <UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<SharedCellRow, RowPk>>::begin(
      snap2.indexes(),
    );
  let pk1 = 1u64.to_be_bytes();
  <UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<SharedCellRow, RowPk>>::apply_insert(
    &mut u_txn,
    &pk1,
    &mk(5, 99),
  );
  let u_idx =
    <UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<SharedCellRow, RowPk>>::commit(u_txn);
  assert_eq!(u_idx.get(&99u64).unwrap().rev, 5);

  // Unsync Table + unsync::UniqueIndex: exact same unchanged-key and overwrite checks.
  let utbl =
    unsync::Table::<SharedCellRow, RowPk, unsync::UniqueIndex<SharedCellRow, SharedCellKey>>::new();
  let mut utx = utbl.txn();
  utx.insert(mk(1, 42)).unwrap();
  utx.insert(mk(2, 42)).unwrap();
  let usnap1 = utx.commit();
  assert_eq!(usnap1.indexes().get(&42u64).unwrap().rev, 2);

  let mut utx = usnap1.txn();
  utx.insert(mk(3, 42)).unwrap();
  utx.insert(mk(4, 99)).unwrap();
  let usnap2 = utx.commit();
  assert!(usnap2.indexes().get(&42u64).is_none());
  assert_eq!(usnap2.indexes().get(&99u64).unwrap().rev, 4);

  let mut uu_txn = <unsync::UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<
    SharedCellRow,
    RowPk,
  >>::begin(usnap2.indexes());
  <unsync::UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<SharedCellRow, RowPk>>::apply_insert(
    &mut uu_txn,
    &pk1,
    &mk(5, 99),
  );
  let uu_idx = <unsync::UniqueIndex<SharedCellRow, SharedCellKey> as TableIndex<
    SharedCellRow,
    RowPk,
  >>::commit(uu_txn);
  assert_eq!(uu_idx.get(&99u64).unwrap().rev, 5);
}

#[test]
fn table_txn_insert_row_drop_panic_invalidates_txn() {
  use core::cell::Cell;
  use radex::{Error, RadixKey, TableIndex};

  #[derive(Debug)]
  struct OrigDropPanicRow {
    id: u64,
    arm: Rc<Cell<bool>>,
    is_clone: bool,
  }

  impl Clone for OrigDropPanicRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        arm: Rc::clone(&self.arm),
        is_clone: true,
      }
    }
  }

  impl CheapClone for OrigDropPanicRow {}

  impl Drop for OrigDropPanicRow {
    fn drop(&mut self) {
      if !self.is_clone && self.arm.replace(false) {
        panic!("input-row-drop-boom");
      }
    }
  }

  struct RowPk;
  impl PrimaryKey<OrigDropPanicRow> for RowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &OrigDropPanicRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  #[derive(Clone, Default)]
  struct NoCleanIndex;
  impl TableIndex<OrigDropPanicRow, RowPk> for NoCleanIndex {
    type Txn = ();
    const SUPPORTS_CLEAN_VALIDATION: bool = false;
    fn begin(&self) -> Self::Txn {}
    fn validate_insert(
      _txn: &Self::Txn,
      _pk: &[<u64 as RadixKey>::Owned],
      _row: &OrigDropPanicRow,
    ) -> Result<(), Error> {
      Ok(())
    }
    fn validate_update(
      _txn: &Self::Txn,
      _pk: &[<u64 as RadixKey>::Owned],
      _old: &OrigDropPanicRow,
      _new: &OrigDropPanicRow,
    ) -> Result<(), Error> {
      Ok(())
    }
    fn apply_insert(
      _txn: &mut Self::Txn,
      _pk: &[<u64 as RadixKey>::Owned],
      _row: &OrigDropPanicRow,
    ) {
    }
    fn apply_update(
      _txn: &mut Self::Txn,
      _pk: &[<u64 as RadixKey>::Owned],
      _old: &OrigDropPanicRow,
      _new: &OrigDropPanicRow,
    ) {
    }
    fn remove(_txn: &mut Self::Txn, _pk: &[<u64 as RadixKey>::Owned], _old: &OrigDropPanicRow) {}
    fn commit(_txn: Self::Txn) -> Self {
      Self
    }
    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  macro_rules! check_table_paths {
    ($tbl_fast:expr, $tbl_fallback:expr) => {{
      let arm = Rc::new(Cell::new(false));
      let mk = |id: u64| OrigDropPanicRow {
        id,
        arm: Rc::clone(&arm),
        is_clone: false,
      };

      // Clean fast path:
      let tbl = $tbl_fast;
      let mut tx = tbl.txn();
      arm.set(true);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx.insert(mk(1));
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"input-row-drop-boom")
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.commit())).is_err());

      // Clean fallback path (SUPPORTS_CLEAN_VALIDATION = false):
      let tbl2 = $tbl_fallback;
      let mut tx2 = tbl2.txn();
      arm.set(true);
      let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx2.insert(mk(1));
      }));
      assert_eq!(
        res2.unwrap_err().downcast_ref::<&str>(),
        Some(&"input-row-drop-boom")
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx2.commit())).is_err());

      // Dirty path:
      let mut tx3 = tbl.txn();
      arm.set(false);
      tx3.insert(mk(1)).unwrap();
      arm.set(true);
      let res3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = tx3.insert(mk(2));
      }));
      assert_eq!(
        res3.unwrap_err().downcast_ref::<&str>(),
        Some(&"input-row-drop-boom")
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx3.commit())).is_err());
    }};
  }

  check_table_paths!(
    Table::<OrigDropPanicRow, RowPk, ()>::new(),
    Table::<OrigDropPanicRow, RowPk, NoCleanIndex>::new()
  );
  check_table_paths!(
    unsync::Table::<OrigDropPanicRow, RowPk, ()>::new(),
    unsync::Table::<OrigDropPanicRow, RowPk, NoCleanIndex>::new()
  );
}

#[test]
fn table_txn_remove_where_ops_drop_panic_invalidates_txn() {
  use core::cell::Cell;

  #[derive(Debug)]
  struct PanicComp {
    byte: u8,
    arm: Rc<Cell<bool>>,
  }

  impl Clone for PanicComp {
    fn clone(&self) -> Self {
      Self {
        byte: self.byte,
        arm: Rc::clone(&self.arm),
      }
    }
  }

  impl PartialEq for PanicComp {
    fn eq(&self, other: &Self) -> bool {
      self.byte == other.byte
    }
  }
  impl Eq for PanicComp {}

  impl PartialOrd for PanicComp {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
      Some(self.cmp(other))
    }
  }
  impl Ord for PanicComp {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
      self.byte.cmp(&other.byte)
    }
  }

  impl Drop for PanicComp {
    fn drop(&mut self) {
      if self.byte == 1 && self.arm.replace(false) {
        panic!("ops-comp-drop-boom");
      }
    }
  }

  #[derive(Debug)]
  struct CompRow {
    key: [u8; 2],
    arm_stage: Rc<Cell<bool>>,
    arm: Rc<Cell<bool>>,
  }

  impl Clone for CompRow {
    fn clone(&self) -> Self {
      Self {
        key: self.key,
        arm_stage: Rc::clone(&self.arm_stage),
        arm: Rc::clone(&self.arm),
      }
    }
  }

  impl CheapClone for CompRow {}

  impl Drop for CompRow {
    fn drop(&mut self) {
      if self.key[1] == 0 && self.arm_stage.replace(false) {
        self.arm.set(true);
      }
    }
  }

  struct CompPk;
  impl PrimaryKey<CompRow> for CompPk {
    type Key = [PanicComp];
    type Ref<'a> = Vec<PanicComp>;
    fn extract(row: &CompRow) -> Self::Ref<'_> {
      alloc::vec![
        PanicComp {
          byte: row.key[0],
          arm: Rc::clone(&row.arm),
        },
        PanicComp {
          byte: row.key[1],
          arm: Rc::clone(&row.arm),
        },
      ]
    }
  }

  macro_rules! check_remove_where {
    ($tbl_expr:expr) => {{
      let arm_stage = Rc::new(Cell::new(false));
      let arm = Rc::new(Cell::new(false));
      let mk = |b1: u8| CompRow {
        key: [1, b1],
        arm_stage: Rc::clone(&arm_stage),
        arm: Rc::clone(&arm),
      };

      let tbl = $tbl_expr;
      let mut tx = tbl.txn();
      tx.insert(mk(0)).unwrap();
      tx.insert(mk(1)).unwrap();
      tx.insert(mk(2)).unwrap();

      // Deleting `[1, 0]` keeps two sibling leaves (`[1, 1]` and `[1, 2]`) under shared parent
      // prefix `[1]`, so the trie never drops or path-compresses `[1]`, while `ops` owns `[1, 0]`.
      // Dropping uniquely-owned removed row `[1, 0]` arms `arm` so `drop(ops)` triggers
      // `PanicComp::drop` on `byte == 1` strictly before `invalidated = false`.
      arm_stage.set(true);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tx.remove_where(|row| row.key[1] == 0)
      }));
      assert_eq!(
        res.unwrap_err().downcast_ref::<&str>(),
        Some(&"ops-comp-drop-boom")
      );
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.commit())).is_err());
    }};
  }

  check_remove_where!(Table::<CompRow, CompPk, ()>::new());
  check_remove_where!(unsync::Table::<CompRow, CompPk, ()>::new());
}
