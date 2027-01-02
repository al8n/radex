#[cfg(not(loom))]
mod unit {
  use core::{
    cell::{Cell, RefCell, UnsafeCell},
    marker::PhantomData,
    panic::{RefUnwindSafe, UnwindSafe},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
  };
  use std::{
    rc::Rc,
    string::{String, ToString},
    sync::{Arc, Barrier, Mutex, MutexGuard, mpsc},
    thread::{self, ThreadId},
    vec::Vec,
  };

  use cheap_clone::CheapClone;

  use super::super::{Radex, Reader, Snapshot, Txn};
  use crate::Schema;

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

  #[derive(Debug, Default)]
  struct Counter(u64);

  impl Schema for Counter {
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

  #[test]
  fn reader_sees_own_and_cross_thread_commits() {
    let db = Radex::new(Counter(0));
    let mut r = db.reader();
    assert_eq!(r.read().version(), 0);
    assert_eq!(r.read().0, 0);

    // Same-thread commit is visible immediately through the existing reader.
    {
      let mut tx = db.write();
      *tx = 11;
      let snap = tx.commit();
      assert_eq!(snap.version(), 1);
      assert_eq!(snap.0, 11);
    }
    assert_eq!(r.read().version(), 1);
    assert_eq!(r.read().0, 11);

    // Cross-thread commit is visible immediately after a channel message.
    let (ready_tx, ready_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let db_reader = db.clone();
    let handle = thread::spawn(move || {
      let mut reader = db_reader.reader();
      assert_eq!(reader.read().version(), 1);
      assert_eq!(reader.read().0, 11);
      ready_tx.send(()).unwrap();

      let expected: u64 = go_rx.recv().unwrap();
      let snap = reader.read();
      assert_eq!(snap.version(), 2);
      assert_eq!(snap.0, expected);
      done_tx.send(()).unwrap();

      let expected2: u64 = go_rx.recv().unwrap();
      reader.release();
      let snap2 = reader.read();
      assert_eq!(snap2.version(), 3);
      assert_eq!(snap2.0, expected2);
    });

    ready_rx.recv().unwrap();
    {
      let mut tx = db.write();
      *tx = 22;
      tx.commit();
    }
    go_tx.send(22).unwrap();
    done_rx.recv().unwrap();

    {
      let mut tx = db.write();
      *tx = 33;
      tx.commit();
    }
    go_tx.send(33).unwrap();
    handle.join().unwrap();
  }

  #[test]
  fn who_drops_old_versions_and_tls_teardown() {
    struct DropRow {
      tag: &'static str,
      log: Arc<Mutex<Vec<(&'static str, ThreadId)>>>,
    }

    impl Drop for DropRow {
      fn drop(&mut self) {
        self
          .log
          .lock()
          .unwrap()
          .push((self.tag, thread::current().id()));
      }
    }

    struct DropSchema(DropRow);

    struct DropTxn {
      next_tag: &'static str,
      log: Arc<Mutex<Vec<(&'static str, ThreadId)>>>,
    }

    impl Schema for DropSchema {
      type Txn = DropTxn;

      fn begin(&self) -> Self::Txn {
        DropTxn {
          next_tag: self.0.tag,
          log: Arc::clone(&self.0.log),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        Self(DropRow {
          tag: txn.next_tag,
          log: txn.log,
        })
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let log = Arc::new(Mutex::new(Vec::new()));
    let main_tid = thread::current().id();
    let db = Radex::new(DropSchema(DropRow {
      tag: "v0",
      log: Arc::clone(&log),
    }));

    // 1. Commit with no reader: old version drops on the committing thread.
    {
      let mut tx = db.write();
      tx.next_tag = "v1";
      tx.commit();
    }
    assert_eq!(*log.lock().unwrap(), std::vec![("v0", main_tid)]);

    // 2. Reader's next `read` drops the version it cached on the reader's thread.
    let (r_ready_tx, r_ready_rx) = mpsc::channel();
    let (r_step_tx, r_step_rx) = mpsc::channel();
    let (r_done_tx, r_done_rx) = mpsc::channel();
    let db_r = db.clone();
    let reader_handle = thread::spawn(move || {
      let tid = thread::current().id();
      let mut reader = db_r.reader();
      assert_eq!(reader.read().0.tag, "v1");
      r_ready_tx.send(tid).unwrap();

      // Wait for v2 commit, then call `read` -> drops v1 on reader thread.
      r_step_rx.recv().unwrap();
      assert_eq!(reader.read().0.tag, "v2");
      r_done_tx.send(()).unwrap();

      // Wait for v3 commit, then call `release` -> drops v2 on reader thread.
      r_step_rx.recv().unwrap();
      reader.release();
      r_done_tx.send(()).unwrap();
    });

    let reader_tid = r_ready_rx.recv().unwrap();
    {
      let mut tx = db.write();
      tx.next_tag = "v2";
      tx.commit();
    }
    // Reader still holds v1, so v1 has not dropped yet.
    assert_eq!(log.lock().unwrap().len(), 1);
    r_step_tx.send(()).unwrap();
    r_done_rx.recv().unwrap();
    assert_eq!(
      *log.lock().unwrap(),
      std::vec![("v0", main_tid), ("v1", reader_tid)]
    );

    // 3. `release` drops v2 on the reader's thread.
    {
      let mut tx = db.write();
      tx.next_tag = "v3";
      tx.commit();
    }
    assert_eq!(log.lock().unwrap().len(), 2);
    r_step_tx.send(()).unwrap();
    r_done_rx.recv().unwrap();
    reader_handle.join().unwrap();
    assert_eq!(
      *log.lock().unwrap(),
      std::vec![("v0", main_tid), ("v1", reader_tid), ("v2", reader_tid)]
    );

    // 4. Last `Snapshot` dropped on a third thread.
    let snap_v3 = db.snapshot();
    {
      let mut tx = db.write();
      tx.next_tag = "v4";
      tx.commit();
    }
    assert_eq!(log.lock().unwrap().len(), 3);
    let third_tid = thread::spawn(move || {
      assert_eq!(snap_v3.0.tag, "v3");
      drop(snap_v3);
      thread::current().id()
    })
    .join()
    .unwrap();
    assert_eq!(
      *log.lock().unwrap(),
      std::vec![
        ("v0", main_tid),
        ("v1", reader_tid),
        ("v2", reader_tid),
        ("v3", third_tid),
      ]
    );

    // 5. Snapshot kept in a thread local of a thread that ends.
    let (tls_ready_tx, tls_ready_rx) = mpsc::channel();
    let (tls_exit_tx, tls_exit_rx) = mpsc::channel();
    let db_tls = db.clone();
    let tls_handle = thread::spawn(move || {
      std::thread_local! {
        static CACHED: RefCell<Option<Snapshot<DropSchema>>> = const { RefCell::new(None) };
      }
      let snap = db_tls.snapshot();
      assert_eq!(snap.0.tag, "v4");
      CACHED.with(|cell| *cell.borrow_mut() = Some(snap));
      tls_ready_tx.send(thread::current().id()).unwrap();
      tls_exit_rx.recv().unwrap();
    });

    let tls_tid = tls_ready_rx.recv().unwrap();
    {
      let mut tx = db.write();
      tx.next_tag = "v5";
      tx.commit();
    }
    assert_eq!(log.lock().unwrap().len(), 4);
    tls_exit_tx.send(()).unwrap();
    tls_handle.join().unwrap();
    assert_eq!(
      *log.lock().unwrap(),
      std::vec![
        ("v0", main_tid),
        ("v1", reader_tid),
        ("v2", reader_tid),
        ("v3", third_tid),
        ("v4", tls_tid),
      ]
    );
  }

  #[test]
  fn thousand_commits_with_idle_reader_bounds_live_versions() {
    #[derive(Default)]
    struct LiveStats {
      live: AtomicUsize,
      max_live: AtomicUsize,
    }

    impl LiveStats {
      fn enter(&self) {
        let now = self.live.fetch_add(1, Ordering::Relaxed) + 1;
        self.max_live.fetch_max(now, Ordering::Relaxed);
      }

      fn leave(&self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
      }
    }

    struct LiveState {
      val: u64,
      stats: Arc<LiveStats>,
    }

    impl LiveState {
      fn new(val: u64, stats: Arc<LiveStats>) -> Self {
        stats.enter();
        Self { val, stats }
      }
    }

    impl Drop for LiveState {
      fn drop(&mut self) {
        self.stats.leave();
      }
    }

    struct LiveTxn {
      val: u64,
      stats: Arc<LiveStats>,
    }

    impl Schema for LiveState {
      type Txn = LiveTxn;

      fn begin(&self) -> Self::Txn {
        LiveTxn {
          val: self.val,
          stats: Arc::clone(&self.stats),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        Self::new(txn.val, txn.stats)
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let stats = Arc::new(LiveStats::default());
    let db = Radex::new(LiveState::new(0, Arc::clone(&stats)));
    let mut idle = db.reader();
    assert_eq!(idle.read().version(), 0);
    assert_eq!(stats.live.load(Ordering::Relaxed), 1);

    for i in 1..=1_000u64 {
      let mut tx = db.write();
      tx.val = i;
      let snap = tx.commit();
      assert_eq!(snap.version(), i);
      drop(snap);
      assert_eq!(stats.live.load(Ordering::Relaxed), 2);
    }

    assert!(
      stats.max_live.load(Ordering::Relaxed) <= 3,
      "max live versions exceeded 3: {}",
      stats.max_live.load(Ordering::Relaxed)
    );
    assert_eq!(stats.live.load(Ordering::Relaxed), 2);

    idle.release();
    assert_eq!(stats.live.load(Ordering::Relaxed), 1);

    drop(idle);
    drop(db);
    assert_eq!(stats.live.load(Ordering::Relaxed), 0);
  }

  #[test]
  fn no_version_is_dropped_under_a_lock() {
    type Hook = Arc<Mutex<Option<Radex<LockCheckSchema>>>>;

    struct LockCheckSchema {
      val: u64,
      hook: Hook,
      checks: Arc<AtomicUsize>,
    }

    impl Drop for LockCheckSchema {
      fn drop(&mut self) {
        let maybe_db = self.hook.lock().unwrap().clone();
        if let Some(db) = maybe_db {
          let snap = db.snapshot();
          assert!(snap.version() >= 1);
          let guard = db.try_write();
          assert!(
            guard.is_some(),
            "writer lock must not be held while dropping an old version"
          );
          drop(guard);
          self.checks.fetch_add(1, Ordering::Relaxed);
        }
      }
    }

    struct LockCheckTxn {
      val: u64,
      hook: Hook,
      checks: Arc<AtomicUsize>,
    }

    impl Schema for LockCheckSchema {
      type Txn = LockCheckTxn;

      fn begin(&self) -> Self::Txn {
        LockCheckTxn {
          val: self.val,
          hook: Arc::clone(&self.hook),
          checks: Arc::clone(&self.checks),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        Self {
          val: txn.val,
          hook: txn.hook,
          checks: txn.checks,
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let hook: Hook = Arc::new(Mutex::new(None));
    let checks = Arc::new(AtomicUsize::new(0));
    let db = Radex::new(LockCheckSchema {
      val: 0,
      hook: Arc::clone(&hook),
      checks: Arc::clone(&checks),
    });
    *hook.lock().unwrap() = Some(db.clone());

    // 1. Drop through `commit`.
    {
      let mut tx = db.write();
      tx.val = 1;
      tx.commit();
    }
    assert_eq!(checks.load(Ordering::Relaxed), 1);

    // 2. Drop through `Reader::read`.
    let mut reader = db.reader();
    assert_eq!(reader.read().val, 1);
    {
      let mut tx = db.write();
      tx.val = 2;
      tx.commit();
    }
    assert_eq!(checks.load(Ordering::Relaxed), 1);
    assert_eq!(reader.read().val, 2);
    assert_eq!(checks.load(Ordering::Relaxed), 2);

    // 3. Drop through `Reader::release`.
    {
      let mut tx = db.write();
      tx.val = 3;
      tx.commit();
    }
    assert_eq!(checks.load(Ordering::Relaxed), 2);
    reader.release();
    assert_eq!(checks.load(Ordering::Relaxed), 3);

    // Break reference cycle before dropping the database.
    *hook.lock().unwrap() = None;
  }

  #[test]
  fn write_twice_panics_and_try_write_behaves_in_both_cases() {
    let db = Radex::new(Counter(0));

    // Unlocked: `try_write` succeeds and commits.
    {
      let mut tx = db.try_write().expect("unlocked db must allow try_write");
      *tx = 1;
      let snap = tx.commit();
      assert_eq!(snap.version(), 1);
      assert_eq!(snap.0, 1);
    }

    // Hold a transaction on the main thread.
    let mut first = db.write();
    assert_eq!(first.base().version(), 1);
    assert_eq!(first.base().0, 1);

    // Same thread: `try_write` returns `None`.
    assert!(db.try_write().is_none());

    // Same thread: second `write` panics with the exact message.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let _ = db.write();
    }));
    let payload = panic_res.expect_err("second write on same thread must panic");
    let msg = payload
      .downcast_ref::<&str>()
      .copied()
      .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
      .expect("panic payload must be a string");
    assert_eq!(
      msg,
      "this thread already has an open transaction on this database; `write` would wait for itself"
    );

    // Another thread: `try_write` returns `None`, then `write` blocks until `first` commits.
    let (other_ready_tx, other_ready_rx) = mpsc::channel();
    let other_acquired = Arc::new(AtomicBool::new(false));
    let other_flag = Arc::clone(&other_acquired);
    let db_other = db.clone();
    let waiter = thread::spawn(move || {
      assert!(db_other.try_write().is_none());
      other_ready_tx.send(()).unwrap();
      let mut tx = db_other.write();
      other_flag.store(true, Ordering::SeqCst);
      assert_eq!(tx.base().version(), 2);
      assert_eq!(tx.base().0, 10);
      *tx = 20;
      tx.commit()
    });

    other_ready_rx.recv().unwrap();
    thread::yield_now();
    assert!(!other_acquired.load(Ordering::SeqCst));

    // First transaction still commits cleanly.
    *first = 10;
    let snap2 = first.commit();
    assert_eq!(snap2.version(), 2);
    assert_eq!(snap2.0, 10);

    let snap3 = waiter.join().unwrap();
    assert!(other_acquired.load(Ordering::SeqCst));
    assert_eq!(snap3.version(), 3);
    assert_eq!(snap3.0, 20);
    assert_eq!(db.snapshot().version(), 3);
    assert_eq!(db.snapshot().0, 20);
  }

  #[test]
  fn untouched_commit_keeps_version_and_runs_callbacks() {
    struct CountingSchema {
      val: u64,
      commits: Arc<AtomicUsize>,
    }

    struct CountingTxn {
      val: u64,
      commits: Arc<AtomicUsize>,
    }

    impl Schema for CountingSchema {
      type Txn = CountingTxn;

      fn begin(&self) -> Self::Txn {
        CountingTxn {
          val: self.val,
          commits: Arc::clone(&self.commits),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        txn.commits.fetch_add(1, Ordering::Relaxed);
        Self {
          val: txn.val,
          commits: txn.commits,
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let commits = Arc::new(AtomicUsize::new(0));
    let db = Radex::new(CountingSchema {
      val: 7,
      commits: Arc::clone(&commits),
    });
    let mut reader = db.reader();
    assert_eq!(reader.read().version(), 0);

    let log = Mutex::new(Vec::new());
    let snap = {
      let mut tx = db.write();
      // Reading via `Deref` and `base()` does not mark the transaction touched.
      assert_eq!(tx.val, 7);
      assert_eq!(tx.base().version(), 0);
      let log_ref = &log;
      tx.defer(|| log_ref.lock().unwrap().push(1));
      tx.defer(|| log_ref.lock().unwrap().push(2));
      tx.commit()
    };

    assert_eq!(snap.version(), 0);
    assert_eq!(db.snapshot().version(), 0);
    assert_eq!(commits.load(Ordering::Relaxed), 0);
    assert_eq!(*log.lock().unwrap(), std::vec![2, 1]);
    assert_eq!(reader.read().version(), 0);
  }

  #[test]
  fn panics_in_schema_commit_and_callbacks() {
    struct PanicSchema {
      val: u64,
      panic_on_commit: Arc<AtomicBool>,
    }

    struct PanicTxn {
      val: u64,
      panic_on_commit: Arc<AtomicBool>,
    }

    impl Schema for PanicSchema {
      type Txn = PanicTxn;

      fn begin(&self) -> Self::Txn {
        PanicTxn {
          val: self.val,
          panic_on_commit: Arc::clone(&self.panic_on_commit),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        if txn.panic_on_commit.swap(false, Ordering::SeqCst) {
          panic!("schema-commit-boom");
        }
        Self {
          val: txn.val,
          panic_on_commit: txn.panic_on_commit,
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let flag = Arc::new(AtomicBool::new(true));
    let db = Radex::new(PanicSchema {
      val: 0,
      panic_on_commit: Arc::clone(&flag),
    });

    // 1. Panic in `S::commit`: not published, lock is free, callbacks do NOT run.
    let cb_ran = Arc::new(AtomicBool::new(false));
    let cb_flag = Arc::clone(&cb_ran);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      tx.val = 1;
      tx.defer(move || cb_flag.store(true, Ordering::SeqCst));
      tx.commit();
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"schema-commit-boom")
    );
    assert_eq!(db.snapshot().version(), 0);
    assert_eq!(db.snapshot().val, 0);
    assert!(!cb_ran.load(Ordering::SeqCst));
    assert!(db.try_write().is_some());

    // 2. Panic in a deferred callback: published, lock is free, other callbacks still run.
    let log = Mutex::new(Vec::new());
    let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      tx.val = 2;
      let log_ref = &log;
      let db_ref = &db;
      tx.defer(move || {
        assert_eq!(db_ref.snapshot().version(), 1);
        assert!(db_ref.try_write().is_some());
        log_ref.lock().unwrap().push("last");
      });
      tx.defer(move || {
        log_ref.lock().unwrap().push("boom");
        panic!("callback-boom");
      });
      tx.defer(move || {
        log_ref.lock().unwrap().push("first");
      });
      tx.commit();
    }));
    assert_eq!(
      res2.unwrap_err().downcast_ref::<&str>(),
      Some(&"callback-boom")
    );
    assert_eq!(db.snapshot().version(), 1);
    assert_eq!(db.snapshot().val, 2);
    assert!(db.try_write().is_some());
    assert_eq!(*log.lock().unwrap(), std::vec!["first", "boom", "last"]);
  }

  #[test]
  fn no_send_or_static_bound_required_on_radex_or_commit() {
    struct LocalSchema<'a> {
      text: &'a str,
      local: Rc<u64>,
    }

    struct LocalTxn<'a> {
      text: &'a str,
      local: Rc<u64>,
    }

    impl<'a> Schema for LocalSchema<'a> {
      type Txn = LocalTxn<'a>;

      fn begin(&self) -> Self::Txn {
        LocalTxn {
          text: self.text,
          local: Rc::clone(&self.local),
        }
      }

      fn commit(txn: Self::Txn) -> Self {
        Self {
          text: txn.text,
          local: txn.local,
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let backing = String::from("borrowed");
    let db = Radex::new(LocalSchema {
      text: backing.as_str(),
      local: Rc::new(1),
    });
    let mut tx = db.write();
    tx.local = Rc::new(2);
    let snap = tx.commit();
    assert_eq!(snap.version(), 1);
    assert_eq!(snap.text, "borrowed");
    assert_eq!(*snap.local, 2);
  }

  #[test]
  fn concurrent_readers_observe_whole_snapshots() {
    let rounds: u64 = if cfg!(miri) { 8 } else { 2_000 };
    let readers = if cfg!(miri) { 2 } else { 4 };

    struct PairSchema(u64, String);

    impl Schema for PairSchema {
      type Txn = u64;

      fn begin(&self) -> Self::Txn {
        self.0
      }

      fn commit(txn: Self::Txn) -> Self {
        Self(txn, txn.to_string())
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let db = Radex::new(PairSchema(0, 0u64.to_string()));
    let start = Arc::new(Barrier::new(readers + 1));
    let done = Arc::new(AtomicBool::new(false));

    let handles: Vec<_> = (0..readers)
      .map(|i| {
        let db = db.clone();
        let start = Arc::clone(&start);
        let done = Arc::clone(&done);
        thread::spawn(move || {
          let mut reader = db.reader();
          start.wait();
          let mut last = 0;
          loop {
            let finished = done.load(Ordering::Acquire);
            let seen = if i % 2 == 0 {
              let snap = reader.read();
              assert_eq!(snap.version(), snap.0);
              assert_eq!(snap.1, snap.0.to_string());
              snap.0
            } else {
              let snap = db.snapshot();
              let clone = snap.cheap_clone();
              assert_eq!(snap.version(), clone.version());
              assert_eq!(snap.1, snap.0.to_string());
              snap.0
            };
            assert!(seen >= last);
            last = seen;
            if finished {
              return last;
            }
          }
        })
      })
      .collect();

    start.wait();
    for n in 1..=rounds {
      let mut tx = db.write();
      *tx = n;
      let snap = tx.commit();
      assert_eq!(snap.version(), n);
      assert_eq!(snap.0, n);
    }
    done.store(true, Ordering::Release);
    for handle in handles {
      assert_eq!(handle.join().unwrap(), rounds);
    }
  }

  #[test]
  fn send_sync_unwind_safety_and_variance_assertions() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    fn assert_unwind_safe<T: UnwindSafe>() {}
    fn assert_ref_unwind_safe<T: RefUnwindSafe>() {}

    type OnlyRef = PhantomData<&'static mut ()>;
    type OnlyUnwind = UnsafeCell<u8>;
    type Neither = (OnlyRef, OnlyUnwind);
    type NotSendSync = Rc<u8>;
    type SendNotSync = Cell<u8>;
    type SyncNotSend = MutexGuard<'static, ()>;

    // Witness self-checks.
    assert_send::<String>();
    assert_sync::<String>();
    assert_not_impl!(NotSendSync: Send);
    assert_not_impl!(NotSendSync: Sync);
    assert_send::<SendNotSync>();
    assert_not_impl!(SendNotSync: Sync);
    assert_not_impl!(SyncNotSend: Send);
    assert_sync::<SyncNotSend>();

    assert_unwind_safe::<String>();
    assert_ref_unwind_safe::<String>();
    assert_unwind_safe::<OnlyUnwind>();
    assert_not_impl!(OnlyUnwind: RefUnwindSafe);
    assert_ref_unwind_safe::<OnlyRef>();
    assert_not_impl!(OnlyRef: UnwindSafe);
    assert_not_impl!(Neither: UnwindSafe);
    assert_not_impl!(Neither: RefUnwindSafe);

    // Send / Sync for Radex, Reader, Snapshot (both positive and negative).
    macro_rules! check_send_sync_handle {
      ($ty:ident) => {
        assert_send::<$ty<String>>();
        assert_sync::<$ty<String>>();
        assert_not_impl!($ty<NotSendSync>: Send);
        assert_not_impl!($ty<NotSendSync>: Sync);
        assert_not_impl!($ty<SendNotSync>: Send);
        assert_not_impl!($ty<SendNotSync>: Sync);
        assert_not_impl!($ty<SyncNotSend>: Send);
        assert_not_impl!($ty<SyncNotSend>: Sync);
      };
    }

    check_send_sync_handle!(Radex);
    check_send_sync_handle!(Reader);
    check_send_sync_handle!(Snapshot);

    // UnwindSafe / RefUnwindSafe for Radex, Reader, Snapshot (matching Arc<S>).
    macro_rules! check_unwind_handle {
      ($ty:ident) => {
        assert_unwind_safe::<$ty<String>>();
        assert_ref_unwind_safe::<$ty<String>>();
        assert_unwind_safe::<$ty<OnlyRef>>();
        assert_ref_unwind_safe::<$ty<OnlyRef>>();
        assert_not_impl!($ty<OnlyUnwind>: UnwindSafe);
        assert_not_impl!($ty<OnlyUnwind>: RefUnwindSafe);
        assert_not_impl!($ty<Neither>: UnwindSafe);
        assert_not_impl!($ty<Neither>: RefUnwindSafe);
      };
    }

    check_unwind_handle!(Radex);
    check_unwind_handle!(Reader);
    check_unwind_handle!(Snapshot);

    // Txn Send / Sync / UnwindSafe / RefUnwindSafe.
    struct RefSafeSchema(OnlyRef);
    impl Schema for RefSafeSchema {
      type Txn = OnlyRef;
      fn begin(&self) -> Self::Txn {
        self.0
      }
      fn commit(txn: Self::Txn) -> Self {
        Self(txn)
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct NonRefStateSchema(Cell<u8>);
    impl Schema for NonRefStateSchema {
      type Txn = u8;
      fn begin(&self) -> Self::Txn {
        self.0.get()
      }
      fn commit(txn: Self::Txn) -> Self {
        Self(Cell::new(txn))
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    struct NonRefTxnSchema;
    impl Schema for NonRefTxnSchema {
      type Txn = OnlyUnwind;
      fn begin(&self) -> Self::Txn {
        UnsafeCell::new(0)
      }
      fn commit(_txn: Self::Txn) -> Self {
        Self
      }
      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    let _ = RefSafeSchema::commit(RefSafeSchema(PhantomData).begin());
    let _ = NonRefStateSchema::commit(NonRefStateSchema(Cell::new(0)).begin());
    let _ = NonRefTxnSchema::commit(NonRefTxnSchema.begin());

    assert_not_impl!(Txn<'static, Counter>: Send);
    assert_sync::<Txn<'static, Counter>>();
    assert_not_impl!(Txn<'static, NonRefStateSchema>: Send);
    assert_not_impl!(Txn<'static, NonRefStateSchema>: Sync);
    assert_not_impl!(Txn<'static, NonRefTxnSchema>: Send);
    assert_not_impl!(Txn<'static, NonRefTxnSchema>: Sync);

    assert_ref_unwind_safe::<Txn<'static, RefSafeSchema>>();
    assert_not_impl!(Txn<'static, RefSafeSchema>: UnwindSafe);
    assert_not_impl!(Txn<'static, NonRefStateSchema>: UnwindSafe);
    assert_not_impl!(Txn<'static, NonRefStateSchema>: RefUnwindSafe);
    assert_not_impl!(Txn<'static, NonRefTxnSchema>: UnwindSafe);
    assert_not_impl!(Txn<'static, NonRefTxnSchema>: RefUnwindSafe);

    // Positive variance assertions (negative directions are checked via `compile_fail` doctests).
    fn snapshot_covariant<'a>(s: Snapshot<&'static str>) -> Snapshot<&'a str> {
      s
    }
    fn txn_covariant<'a>(tx: Txn<'static, Counter>) -> Txn<'a, Counter> {
      tx
    }
    let _ = snapshot_covariant;
    let _ = txn_covariant;

    // Debug impls work on Snapshot, Reader, Radex.
    let db = Radex::new(Counter(5));
    let mut reader = db.reader();
    let snap = reader.read();
    assert_eq!(std::format!("{snap:?}"), "Counter(5)");
    assert!(!std::format!("{reader:?}").is_empty());
    assert!(!std::format!("{db:?}").is_empty());
  }
}

#[cfg(loom)]
mod loom_tests {
  use std::sync::Arc;

  use loom::sync::atomic::{AtomicUsize, Ordering};

  use super::super::Radex;
  use crate::Schema;

  struct Num(u64);

  impl Schema for Num {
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

  #[test]
  fn loom_writer_two_commits_two_readers_observe_flag() {
    loom::model(|| {
      let db = Radex::new(Num(0));
      let flag = Arc::new(AtomicUsize::new(0));

      // Prime both readers at version 0 before spawning so both exercise the relaxed version
      // comparison path as well as renewal under concurrency.
      let mut r1 = db.reader();
      let mut r2 = db.reader();
      assert_eq!(r1.read().version(), 0);
      assert_eq!(r2.read().version(), 0);

      let f1 = Arc::clone(&flag);
      let t1 = loom::thread::spawn(move || {
        let seen_flag = f1.load(Ordering::Acquire) as u64;
        let snap = r1.read();
        assert!(snap.version() >= seen_flag);
        assert_eq!(snap.0, snap.version());
      });

      let f2 = Arc::clone(&flag);
      let t2 = loom::thread::spawn(move || {
        let seen_flag = f2.load(Ordering::Acquire) as u64;
        let snap = r2.read();
        assert!(snap.version() >= seen_flag);
        assert_eq!(snap.0, snap.version());
      });

      {
        let mut tx = db.write();
        *tx = 1;
        tx.commit();
      }
      flag.store(1, Ordering::Release);

      {
        let mut tx = db.write();
        *tx = 2;
        tx.commit();
      }
      flag.store(2, Ordering::Release);

      t1.join().unwrap();
      t2.join().unwrap();

      let mut final_reader = db.reader();
      let snap = final_reader.read();
      assert_eq!(snap.version(), 2);
      assert_eq!(snap.0, 2);
    });
  }

  #[test]
  fn loom_two_writers_and_reader_no_deadlock() {
    loom::model(|| {
      let db = Radex::new(Num(0));
      let mut reader = db.reader();
      assert_eq!(reader.read().version(), 0);

      let db_w1 = db.clone();
      let w1 = loom::thread::spawn(move || {
        let mut tx = db_w1.write();
        *tx += 1;
        tx.commit();
      });

      let db_w2 = db.clone();
      let w2 = loom::thread::spawn(move || {
        let mut tx = db_w2.write();
        *tx += 1;
        tx.commit();
      });

      let v1 = reader.read().version();
      reader.release();
      let snap2 = reader.read();
      assert!(snap2.version() >= v1);
      assert_eq!(snap2.0, snap2.version());

      w1.join().unwrap();
      w2.join().unwrap();

      let final_snap = reader.read();
      assert_eq!(final_snap.version(), 2);
      assert_eq!(final_snap.0, 2);
    });
  }
}
