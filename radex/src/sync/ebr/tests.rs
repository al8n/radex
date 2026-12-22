use core::sync::atomic::{AtomicBool, Ordering};
use std::{
  string::{String, ToString},
  sync::{Arc, Barrier},
  thread,
  vec::Vec,
};

use super::{ReadGuard, Root, Snapshot};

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
            assert_eq!((*snap).1, (*snap).0.to_string());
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
