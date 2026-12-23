use core::{
  cell::{Cell, UnsafeCell},
  marker::PhantomData,
  panic::{RefUnwindSafe, UnwindSafe},
  sync::atomic::{AtomicBool, Ordering},
};
use std::{
  string::{String, ToString},
  sync::{Arc, Barrier},
  thread,
  vec::Vec,
};

use super::{
  super::{Radex, Txn},
  ReadGuard, Root, Snapshot,
};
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

#[test]
fn read_guard_pins_replaced_snapshot() {
  let root = Root::new(String::from("v0"));
  let guard = root.read();
  let (next, prev) = root.publish(String::from("v1"));
  assert_eq!(&*guard, "v0");
  assert_eq!(&*prev, "v0");
  assert_eq!(&*next, "v1");

  // Releasing every owned handle keeps the pinned value alive.
  drop(prev);
  assert_eq!(&*guard, "v0");
  assert_eq!(guard.as_ref().len(), 2);
  assert_eq!(&*root.read(), "v1");
  drop(guard);
  assert_eq!(&*root.read(), "v1");
}

#[test]
fn read_guard_moves_within_thread() {
  fn relay(guard: ReadGuard<'_, String>) -> ReadGuard<'_, String> {
    guard
  }

  let root = Root::new(String::from("v0"));
  let guards: Vec<_> = (0..4).map(|_| root.read()).collect();
  let boxed = std::boxed::Box::new(relay(root.read()));
  let (_, prev) = root.publish(String::from("v1"));
  drop(prev);
  assert!(guards.iter().all(|g| **g == "v0"));
  assert_eq!(&**boxed, "v0");
  assert_eq!(std::format!("{:?}", *boxed), "\"v0\"");
}

#[test]
fn snapshot_outlives_publish_and_crosses_threads() {
  let root = Root::new(1u64);
  let snap = root.snapshot();
  let clone = cheap_clone::CheapClone::cheap_clone(&snap);
  let (next, prev) = root.publish(2);
  drop(prev);
  assert_eq!(*next, 2);
  assert_eq!(std::format!("{next:?}"), "2");
  let joined = thread::spawn(move || *snap + *clone).join().unwrap();
  assert_eq!(joined, 2);
  assert_eq!(*root.snapshot(), 2);
}

#[test]
fn snapshot_is_send_and_sync() {
  fn assert_send_sync<T: Send + Sync>() {}
  assert_send_sync::<Snapshot<String>>();
  assert_send_sync::<Root<String>>();
  assert_not_impl!(ReadGuard<'static, String>: Send);
  assert_not_impl!(ReadGuard<'static, String>: Sync);
}

#[test]
fn unwind_safety_matches_arc_and_shared_ref() {
  fn assert_unwind_safe<T: UnwindSafe>() {}
  fn assert_ref_unwind_safe<T: RefUnwindSafe>() {}

  // `&mut ()` is `!UnwindSafe + RefUnwindSafe`; `UnsafeCell` is `UnwindSafe + !RefUnwindSafe`.
  type OnlyRef = PhantomData<&'static mut ()>;
  type OnlyUnwind = UnsafeCell<u8>;
  type Neither = (OnlyRef, OnlyUnwind);

  assert_unwind_safe::<String>();
  assert_ref_unwind_safe::<String>();
  assert_unwind_safe::<OnlyUnwind>();
  assert_not_impl!(OnlyUnwind: RefUnwindSafe);
  assert_ref_unwind_safe::<OnlyRef>();
  assert_not_impl!(OnlyRef: UnwindSafe);
  assert_not_impl!(Neither: UnwindSafe);
  assert_not_impl!(Neither: RefUnwindSafe);

  macro_rules! assert_both_unwind_safe {
    ($s:ty) => {
      assert_unwind_safe::<Root<$s>>();
      assert_ref_unwind_safe::<Root<$s>>();
      assert_unwind_safe::<Radex<$s>>();
      assert_ref_unwind_safe::<Radex<$s>>();
      assert_unwind_safe::<&'static Radex<$s>>();
      assert_ref_unwind_safe::<&'static Radex<$s>>();
      assert_unwind_safe::<ReadGuard<'static, $s>>();
      assert_ref_unwind_safe::<ReadGuard<'static, $s>>();
      assert_unwind_safe::<Snapshot<$s>>();
      assert_ref_unwind_safe::<Snapshot<$s>>();
    };
  }

  macro_rules! assert_neither_unwind_safe {
    ($s:ty) => {
      assert_not_impl!(Root<$s>: UnwindSafe);
      assert_not_impl!(Root<$s>: RefUnwindSafe);
      assert_not_impl!(Radex<$s>: UnwindSafe);
      assert_not_impl!(Radex<$s>: RefUnwindSafe);
      assert_not_impl!(&'static Radex<$s>: UnwindSafe);
      assert_not_impl!(&'static Radex<$s>: RefUnwindSafe);
      assert_not_impl!(ReadGuard<'static, $s>: UnwindSafe);
      assert_not_impl!(ReadGuard<'static, $s>: RefUnwindSafe);
      assert_not_impl!(Snapshot<$s>: UnwindSafe);
      assert_not_impl!(Snapshot<$s>: RefUnwindSafe);
    };
  }

  assert_both_unwind_safe!(String);
  assert_both_unwind_safe!(OnlyRef);
  assert_neither_unwind_safe!(OnlyUnwind);
  assert_neither_unwind_safe!(Neither);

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

  assert_unwind_safe::<Cell<u8>>();
  assert_not_impl!(Cell<u8>: RefUnwindSafe);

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

  assert_ref_unwind_safe::<Txn<'static, RefSafeSchema>>();
  assert_not_impl!(Txn<'static, RefSafeSchema>: UnwindSafe);
  assert_not_impl!(Txn<'static, NonRefStateSchema>: UnwindSafe);
  assert_not_impl!(Txn<'static, NonRefStateSchema>: RefUnwindSafe);
  assert_not_impl!(Txn<'static, NonRefTxnSchema>: UnwindSafe);
  assert_not_impl!(Txn<'static, NonRefTxnSchema>: RefUnwindSafe);
}

#[test]
fn concurrent_readers_observe_whole_snapshots() {
  let rounds: u64 = if cfg!(miri) { 8 } else { 2_000 };
  let readers = if cfg!(miri) { 2 } else { 4 };
  let root = Arc::new(Root::new((0u64, 0u64.to_string())));
  let start = Arc::new(Barrier::new(readers + 1));
  let done = Arc::new(AtomicBool::new(false));

  let handles: Vec<_> = (0..readers)
    .map(|i| {
      let root = Arc::clone(&root);
      let start = Arc::clone(&start);
      let done = Arc::clone(&done);
      thread::spawn(move || {
        start.wait();
        let mut last = 0;
        loop {
          let finished = done.load(Ordering::Acquire);
          let seen = if i % 2 == 0 {
            let guard = root.read();
            assert_eq!(guard.1, guard.0.to_string());
            guard.0
          } else {
            let snap = root.snapshot();
            assert_eq!(snap.1, (*snap).0.to_string());
            (*snap).0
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
    let (next, prev) = root.publish((n, n.to_string()));
    assert_eq!((*prev).0, n - 1);
    assert_eq!((*next).0, n);
  }
  done.store(true, Ordering::Release);
  for handle in handles {
    assert_eq!(handle.join().unwrap(), rounds);
  }
}

#[test]
fn replaced_snapshots_drop_exactly_once() {
  struct Tracked(Arc<core::sync::atomic::AtomicUsize>);

  impl Drop for Tracked {
    fn drop(&mut self) {
      self.0.fetch_add(1, Ordering::Relaxed);
    }
  }

  let drops = Arc::new(core::sync::atomic::AtomicUsize::new(0));
  let root = Root::new(Tracked(Arc::clone(&drops)));
  for _ in 0..4 {
    let guard = root.read();
    let (_, prev) = root.publish(Tracked(Arc::clone(&drops)));
    drop(prev);
    assert!(Arc::ptr_eq(&guard.0, &drops));
  }
  drop(root);

  // Reclamation is deferred, so drive the collector until all five values are retired.
  let max_spins = if cfg!(miri) { 1 << 12 } else { 1 << 20 };
  let mut spins = 0usize;
  while drops.load(Ordering::Relaxed) < 5 {
    let guard = sdd::Guard::new();
    guard.accelerate();
    drop(guard);
    thread::yield_now();
    spins += 1;
    assert!(spins < max_spins, "epoch reclamation did not finish");
  }
  assert_eq!(drops.load(Ordering::Relaxed), 5);
}
