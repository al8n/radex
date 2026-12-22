//! Epoch-based publication of database snapshots.
//!
//! Every use of `sdd` lives in this module, and no `sdd` type appears in a public signature.

use core::{
  fmt,
  marker::PhantomData,
  ops::Deref,
  panic::{RefUnwindSafe, UnwindSafe},
  ptr::NonNull,
  sync::atomic::Ordering,
};

use cheap_clone::CheapClone;
use sdd::{AtomicShared, Guard, Shared, Tag};

use super::Radex;

const NULL_ROOT: &str = "radex: published snapshot root is never null";

/// The published snapshot of a [`Radex`].
///
/// Invariant: the cell is non-null from construction until drop. It is created from a value by
/// [`Root::new`] and replaced only by [`Root::publish`], which always installs another value.
pub(super) struct Root<S> {
  cell: AtomicShared<S>,
}

// Published snapshots are immutable behind shared references, so `Root<S>` follows `Arc<S>`'s
// unwind-safety bounds rather than `sdd::AtomicShared<S>`'s `UnwindSafe` and unconditional
// `RefUnwindSafe` defaults.
impl<S: RefUnwindSafe> UnwindSafe for Root<S> {}
impl<S: RefUnwindSafe> RefUnwindSafe for Root<S> {}

impl<S: Send + 'static> Root<S> {
  /// Creates a root publishing `initial`.
  #[inline]
  pub(super) fn new(initial: S) -> Self {
    Self {
      cell: AtomicShared::new(initial),
    }
  }

  /// Publishes `next`, returning owned handles to the new and the replaced snapshot.
  ///
  /// Dropping the returned handles only releases references: the value itself is destroyed by the
  /// epoch collector once no guard pinned before the swap is still alive.
  #[inline]
  pub(super) fn publish(&self, next: S) -> (Snapshot<S>, Snapshot<S>) {
    let next = Shared::new(next);
    let new = (Some(next.clone()), Tag::None);
    let (prev, _) = self.cell.swap(new, Ordering::AcqRel);
    (Snapshot(next), Snapshot(prev.expect(NULL_ROOT)))
  }
}

impl<S> Root<S> {
  /// Pins the current thread and borrows the current snapshot without touching its refcount.
  ///
  /// # Panics
  ///
  /// Panics if the thread-local epoch collector is unavailable (during thread teardown) or if the
  /// thread already holds `u32::MAX` guards.
  #[inline]
  pub(super) fn read(&self) -> ReadGuard<'_, S> {
    let guard = Guard::new();
    let raw = self.cell.load(Ordering::Acquire, &guard).as_ptr();
    let ptr = NonNull::new(raw.cast_mut()).expect(NULL_ROOT);
    ReadGuard {
      ptr,
      _guard: guard,
      _db: PhantomData,
    }
  }

  /// Takes an owned reference to the current snapshot.
  ///
  /// # Panics
  ///
  /// Same as [`Root::read`].
  #[inline]
  pub(super) fn snapshot(&self) -> Snapshot<S> {
    let guard = Guard::new();
    let shared = self.cell.get_shared(Ordering::Acquire, &guard);
    Snapshot(shared.expect(NULL_ROOT))
  }
}

/// A pinned, borrowed view of one published snapshot of a [`Radex`].
///
/// Returned by [`Radex::read`]. It dereferences to the snapshot without changing any reference
/// count, which makes it the cheapest way to perform a short read. The snapshot it points at stays
/// alive, and unchanged, until the guard is dropped, even if writers publish newer snapshots in the
/// meantime.
///
/// While any `ReadGuard` is alive on a thread, snapshots replaced after it was created cannot be
/// reclaimed, so keep guards short-lived. Use [`Radex::snapshot`] for a snapshot that is held for a
/// long time or must cross threads or `.await` points.
///
/// A `ReadGuard` is neither `Send` nor `Sync`: it pins the epoch of the thread that created it and
/// must be dropped on that thread.
///
/// ```compile_fail
/// fn assert_send<T: Send>(_: T) {}
/// let db = radex::sync::Radex::new(0u64);
/// assert_send(db.read());
/// ```
///
/// ```compile_fail
/// fn assert_sync<T: Sync>(_: &T) {}
/// let db = radex::sync::Radex::new(0u64);
/// assert_sync(&db.read());
/// ```
pub struct ReadGuard<'a, S> {
  // Field order is drop order: `ptr` is dead before `_guard` unpins the thread.
  ptr: NonNull<S>,
  // `Guard` refers to the thread-local collector, never to its own address or to this struct, so
  // moving a `ReadGuard` within its thread keeps the pin intact. Its `NonNull` field also makes
  // `ReadGuard` `!Send` and `!Sync`, which keeps the unpin on the pinning thread.
  _guard: Guard,
  _db: PhantomData<&'a Radex<S>>,
}

// `ReadGuard` holds a shared borrow of one published snapshot and pins the thread-local epoch
// collector, matching `&'a S`'s unwind-safety bounds.
impl<S: RefUnwindSafe> UnwindSafe for ReadGuard<'_, S> {}
impl<S: RefUnwindSafe> RefUnwindSafe for ReadGuard<'_, S> {}

impl<S> Deref for ReadGuard<'_, S> {
  type Target = S;

  #[inline]
  fn deref(&self) -> &S {
    // SAFETY: `ptr` was loaded from the root while `_guard` already pinned this thread, and it is
    // the address of the value inside a live, published `sdd` allocation. That allocation can be
    // reclaimed only after every guard pinned before its retirement has been dropped, and
    // `_guard` lives as long as `self`. Published snapshots are never mutated, so a shared
    // reference bounded by `&self` aliases only other shared references.
    unsafe { self.ptr.as_ref() }
  }
}

impl<S> AsRef<S> for ReadGuard<'_, S> {
  #[inline]
  fn as_ref(&self) -> &S {
    self
  }
}

impl<S: fmt::Debug> fmt::Debug for ReadGuard<'_, S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&**self, f)
  }
}

/// An owned, reference-counted snapshot of a [`Radex`].
///
/// Returned by [`Radex::snapshot`] and [`Txn::commit`](super::Txn::commit). Cloning is `O(1)`.
/// A `Snapshot` is `Send` and `Sync` when `S` is, so it can be kept for a long time, moved across
/// threads, or held across `.await` points. Dropping the last handle hands the snapshot to the
/// epoch collector, which destroys it once no reader can still observe it.
pub struct Snapshot<S>(Shared<S>);

// `Snapshot` is a shared reference-counted handle exposing only `&S`, matching `Arc<S>`.
impl<S: RefUnwindSafe> UnwindSafe for Snapshot<S> {}
impl<S: RefUnwindSafe> RefUnwindSafe for Snapshot<S> {}

impl<S> Deref for Snapshot<S> {
  type Target = S;

  #[inline]
  fn deref(&self) -> &S {
    &self.0
  }
}

impl<S> AsRef<S> for Snapshot<S> {
  #[inline]
  fn as_ref(&self) -> &S {
    self
  }
}

impl<S> Clone for Snapshot<S> {
  #[inline]
  fn clone(&self) -> Self {
    Self(self.0.clone())
  }
}

impl<S> CheapClone for Snapshot<S> {}

impl<S: fmt::Debug> fmt::Debug for Snapshot<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&**self, f)
  }
}

#[cfg(test)]
mod tests;
