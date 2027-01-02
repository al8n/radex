use core::{
  cell::{Cell, RefCell, UnsafeCell},
  marker::PhantomData,
  panic::{RefUnwindSafe, UnwindSafe},
};
use std::{rc::Rc, string::String, vec::Vec};

use cheap_clone::CheapClone;

use super::{Radex, Reader, Snapshot, Stale, Txn};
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

// Intentionally does NOT implement `Clone` to verify the `S: Clone` bound is gone.
#[derive(Debug, Default)]
struct NonCloneCounter(u64);

impl Schema for NonCloneCounter {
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
fn unsync_reader_snapshot_and_non_clone_schema() {
  let db = Radex::new(NonCloneCounter(0));
  let db_clone = db.clone();
  let mut reader = db.reader();
  assert_eq!(reader.read().version(), 0);
  assert_eq!(reader.read().0, 0);

  {
    let mut tx = db_clone.write();
    assert_eq!(tx.base().version(), 0);
    *tx = 42;
    let snap = tx.commit();
    assert_eq!(snap.version(), 1);
    assert_eq!(snap.0, 42);
    let snap2 = snap.cheap_clone();
    assert_eq!(snap2.as_ref().0, 42);
    assert_eq!(std::format!("{snap2:?}"), "NonCloneCounter(42)");
  }

  assert_eq!(reader.read().version(), 1);
  assert_eq!(reader.read().0, 42);
  reader.release();
  assert_eq!(reader.read().version(), 1);
  assert!(!std::format!("{reader:?}").is_empty());
  assert!(!std::format!("{db:?}").is_empty());
}

#[test]
fn unsync_thousand_commits_with_idle_reader_bounds_live_versions() {
  #[derive(Default)]
  struct LiveStats {
    live: Cell<usize>,
    max_live: Cell<usize>,
  }

  impl LiveStats {
    fn enter(&self) {
      let now = self.live.get() + 1;
      self.live.set(now);
      if now > self.max_live.get() {
        self.max_live.set(now);
      }
    }

    fn leave(&self) {
      self.live.set(self.live.get() - 1);
    }
  }

  struct LiveState {
    val: u64,
    stats: Rc<LiveStats>,
  }

  impl LiveState {
    fn new(val: u64, stats: Rc<LiveStats>) -> Self {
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
    stats: Rc<LiveStats>,
  }

  impl Schema for LiveState {
    type Txn = LiveTxn;

    fn begin(&self) -> Self::Txn {
      LiveTxn {
        val: self.val,
        stats: Rc::clone(&self.stats),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self::new(txn.val, txn.stats)
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  let stats = Rc::new(LiveStats::default());
  let db = Radex::new(LiveState::new(0, Rc::clone(&stats)));
  let mut idle = db.reader();
  assert_eq!(idle.read().version(), 0);
  assert_eq!(stats.live.get(), 1);

  for i in 1..=1_000u64 {
    let mut tx = db.write();
    tx.val = i;
    let snap = tx.commit();
    assert_eq!(snap.version(), i);
    drop(snap);
    assert_eq!(stats.live.get(), 2);
  }

  assert!(stats.max_live.get() <= 3);
  assert_eq!(stats.live.get(), 2);

  idle.release();
  assert_eq!(stats.live.get(), 1);

  drop(idle);
  drop(db);
  assert_eq!(stats.live.get(), 0);
}

#[test]
fn unsync_no_version_is_dropped_while_refcell_borrowed() {
  type Hook = Rc<RefCell<Option<Radex<DropCheckSchema>>>>;

  struct DropCheckSchema {
    val: u64,
    hook: Hook,
    checks: Rc<Cell<usize>>,
  }

  impl Drop for DropCheckSchema {
    fn drop(&mut self) {
      let maybe_db = self.hook.borrow().clone();
      if let Some(db) = maybe_db {
        let snap = db.snapshot();
        assert!(snap.version() >= 1);
        db.write().abort();
        self.checks.set(self.checks.get() + 1);
      }
    }
  }

  struct DropCheckTxn {
    val: u64,
    hook: Hook,
    checks: Rc<Cell<usize>>,
  }

  impl Schema for DropCheckSchema {
    type Txn = DropCheckTxn;

    fn begin(&self) -> Self::Txn {
      DropCheckTxn {
        val: self.val,
        hook: Rc::clone(&self.hook),
        checks: Rc::clone(&self.checks),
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

  let hook: Hook = Rc::new(RefCell::new(None));
  let checks = Rc::new(Cell::new(0));
  let db = Radex::new(DropCheckSchema {
    val: 0,
    hook: Rc::clone(&hook),
    checks: Rc::clone(&checks),
  });
  *hook.borrow_mut() = Some(db.clone());

  // 1. Drop through `commit`.
  {
    let mut tx = db.write();
    tx.val = 1;
    tx.commit();
  }
  assert_eq!(checks.get(), 1);

  // 2. Drop through `Reader::read`.
  let mut reader = db.reader();
  assert_eq!(reader.read().val, 1);
  {
    let mut tx = db.write();
    tx.val = 2;
    tx.commit();
  }
  assert_eq!(checks.get(), 1);
  assert_eq!(reader.read().val, 2);
  assert_eq!(checks.get(), 2);

  // 3. Drop through `Reader::release`.
  {
    let mut tx = db.write();
    tx.val = 3;
    tx.commit();
  }
  assert_eq!(checks.get(), 2);
  reader.release();
  assert_eq!(checks.get(), 3);

  *hook.borrow_mut() = None;
}

#[test]
fn unsync_untouched_commit_and_try_commit_stale_checks() {
  let db = Radex::new(NonCloneCounter(0));
  let log = RefCell::new(Vec::new());

  // Untouched transaction makes nobody stale and runs its deferred callbacks.
  let mut touched = db.write();
  let mut untouched = db.write();
  *touched = 10;
  untouched.defer(|| log.borrow_mut().push("u1"));
  untouched.defer(|| log.borrow_mut().push("u2"));
  let base_snap = untouched.try_commit().expect("untouched is never stale");
  assert_eq!(base_snap.version(), 0);
  assert_eq!(*log.borrow(), std::vec!["u2", "u1"]);
  assert_eq!(db.snapshot().version(), 0);

  // Overlapping touched transaction still commits cleanly.
  let snap1 = touched.try_commit().expect("untouched made nobody stale");
  assert_eq!(snap1.version(), 1);
  assert_eq!(snap1.0, 10);

  // Untouched transactions opened before another commit are still never stale (`try_commit` and `commit`).
  let mut older_untouched_try = db.write();
  let mut older_untouched_commit = db.write();
  older_untouched_try.defer(|| log.borrow_mut().push("try"));
  older_untouched_commit.defer(|| log.borrow_mut().push("commit"));

  {
    let mut winner = db.write();
    *winner = 20;
    winner.commit();
  }
  assert_eq!(db.snapshot().version(), 2);

  assert_eq!(older_untouched_try.try_commit().unwrap().version(), 1);
  assert_eq!(older_untouched_commit.commit().version(), 1);
  assert_eq!(db.snapshot().version(), 2);
  assert_eq!(*log.borrow(), std::vec!["u2", "u1", "try", "commit"]);

  // Touched stale transaction returns `Err(Stale)` from `try_commit` and panics from `commit`.
  let mut stale_try = db.write();
  let mut stale_panic = db.write();
  *stale_try = 30;
  *stale_panic = 31;
  let stale_cb = Cell::new(false);
  stale_try.defer(|| stale_cb.set(true));

  {
    let mut winner = db.write();
    *winner = 25;
    winner.commit();
  }

  let err = stale_try.try_commit().expect_err("touched stale must fail");
  assert_eq!(err, Stale);
  assert_eq!(
    std::format!("{err}"),
    "cannot commit stale unsync transaction: database was modified since transaction began"
  );
  assert!(!stale_cb.get());

  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    stale_panic.commit();
  }));
  let payload = panic_res.expect_err("touched stale commit must panic");
  let msg = payload
    .downcast_ref::<&str>()
    .copied()
    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
    .expect("panic payload must be a string");
  assert_eq!(msg, std::format!("{Stale}"));
}

#[test]
fn unsync_try_commit_rechecks_after_reentrant_schema_commit() {
  struct ReentrantSchema {
    val: u64,
  }

  struct ReentrantTxn {
    val: u64,
    commit_other: Option<Radex<ReentrantSchema>>,
  }

  impl Schema for ReentrantSchema {
    type Txn = ReentrantTxn;

    fn begin(&self) -> Self::Txn {
      ReentrantTxn {
        val: self.val,
        commit_other: None,
      }
    }

    fn commit(mut txn: Self::Txn) -> Self {
      if let Some(other) = txn.commit_other.take() {
        let mut inner = other.write();
        inner.val = 99;
        inner.commit();
      }
      Self { val: txn.val }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  let db = Radex::new(ReentrantSchema { val: 0 });
  let mut tx = db.write();
  tx.val = 1;
  tx.commit_other = Some(db.clone());
  let cb_ran = Cell::new(false);
  tx.defer(|| cb_ran.set(true));

  assert_eq!(tx.try_commit().err(), Some(Stale));
  assert!(!cb_ran.get());
  assert_eq!(db.snapshot().version(), 1);
  assert_eq!(db.snapshot().val, 99);
}

#[test]
fn unsync_panics_in_schema_commit_and_callbacks() {
  struct PanicSchema {
    val: u64,
    panic_next: Rc<Cell<bool>>,
  }

  struct PanicTxn {
    val: u64,
    panic_next: Rc<Cell<bool>>,
  }

  impl Schema for PanicSchema {
    type Txn = PanicTxn;

    fn begin(&self) -> Self::Txn {
      PanicTxn {
        val: self.val,
        panic_next: Rc::clone(&self.panic_next),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      if txn.panic_next.replace(false) {
        panic!("unsync-schema-commit-boom");
      }
      Self {
        val: txn.val,
        panic_next: txn.panic_next,
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  let panic_next = Rc::new(Cell::new(true));
  let db = Radex::new(PanicSchema {
    val: 0,
    panic_next: Rc::clone(&panic_next),
  });

  // 1. Panic in `S::commit`: not published, callbacks discarded.
  let cb_ran = Cell::new(false);
  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    tx.val = 1;
    tx.defer(|| cb_ran.set(true));
    tx.commit();
  }));
  assert_eq!(
    res.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-schema-commit-boom")
  );
  assert_eq!(db.snapshot().version(), 0);
  assert_eq!(db.snapshot().val, 0);
  assert!(!cb_ran.get());

  // 2. Panic in a deferred callback: published, remaining callbacks still run.
  let log = RefCell::new(Vec::new());
  let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let mut tx = db.write();
    tx.val = 2;
    tx.defer(|| {
      assert_eq!(db.snapshot().version(), 1);
      log.borrow_mut().push("last");
    });
    tx.defer(|| {
      log.borrow_mut().push("boom");
      panic!("unsync-callback-boom");
    });
    tx.defer(|| log.borrow_mut().push("first"));
    tx.commit();
  }));
  assert_eq!(
    res2.unwrap_err().downcast_ref::<&str>(),
    Some(&"unsync-callback-boom")
  );
  assert_eq!(db.snapshot().version(), 1);
  assert_eq!(db.snapshot().val, 2);
  assert_eq!(*log.borrow(), std::vec!["first", "boom", "last"]);
}

#[test]
fn unsync_send_sync_unwind_safety_and_variance_assertions() {
  fn assert_send<T: Send>() {}
  fn assert_sync<T: Sync>() {}
  fn assert_unwind_safe<T: UnwindSafe>() {}
  fn assert_ref_unwind_safe<T: RefUnwindSafe>() {}

  type OnlyRef = PhantomData<&'static mut ()>;
  type OnlyUnwind = UnsafeCell<u8>;
  type Neither = (OnlyRef, OnlyUnwind);

  assert_not_impl!(Radex<String>: Send);
  assert_not_impl!(Radex<String>: Sync);
  assert_not_impl!(Reader<String>: Send);
  assert_not_impl!(Reader<String>: Sync);
  assert_not_impl!(Snapshot<String>: Send);
  assert_not_impl!(Snapshot<String>: Sync);
  assert_not_impl!(Txn<'static, NonCloneCounter>: Send);
  assert_not_impl!(Txn<'static, NonCloneCounter>: Sync);

  assert_send::<Stale>();
  assert_sync::<Stale>();
  assert_unwind_safe::<Stale>();
  assert_ref_unwind_safe::<Stale>();

  // `unsync::Snapshot<S>` matches `Rc<S>` unwind safety (`S: RefUnwindSafe`).
  assert_unwind_safe::<Snapshot<String>>();
  assert_ref_unwind_safe::<Snapshot<String>>();
  assert_unwind_safe::<Snapshot<OnlyRef>>();
  assert_ref_unwind_safe::<Snapshot<OnlyRef>>();
  assert_not_impl!(Snapshot<OnlyUnwind>: UnwindSafe);
  assert_not_impl!(Snapshot<OnlyUnwind>: RefUnwindSafe);
  assert_not_impl!(Snapshot<Neither>: UnwindSafe);
  assert_not_impl!(Snapshot<Neither>: RefUnwindSafe);

  // `Radex`, `Reader`, and `Txn` hold interior-mutable `RefCell`/`Cell` inside `Rc` / `&Shared`.
  assert_not_impl!(Radex<String>: UnwindSafe);
  assert_not_impl!(Radex<String>: RefUnwindSafe);
  assert_not_impl!(Reader<String>: UnwindSafe);
  assert_not_impl!(Reader<String>: RefUnwindSafe);
  assert_not_impl!(Txn<'static, NonCloneCounter>: UnwindSafe);
  assert_not_impl!(Txn<'static, NonCloneCounter>: RefUnwindSafe);

  // Positive variance assertions (negative directions are checked via `compile_fail` doctests).
  fn snapshot_covariant<'a>(s: Snapshot<&'static str>) -> Snapshot<&'a str> {
    s
  }
  fn txn_covariant<'a>(tx: Txn<'static, NonCloneCounter>) -> Txn<'a, NonCloneCounter> {
    tx
  }
  let _ = snapshot_covariant;
  let _ = txn_covariant;
}
