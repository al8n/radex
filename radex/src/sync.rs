//! Thread-safe (`Send + Sync` when `S: Send + Sync`) lock-free MVCC database wrapper.

use core::ops::{Deref, DerefMut};
use std::{
  boxed::Box,
  sync::{Mutex, MutexGuard},
};

use crate::Schema;

mod ebr;

pub use self::ebr::{ReadGuard, Snapshot};
pub use crate::{
  Bucket, BucketIter, BucketedIter, ExactBucketIter, MultiIndex, MultiIndexTxn, RowIter,
  SecondaryIndex, SecondaryIndexTxn, Table, TableTxn, UniqueIndex, UniqueIndexTxn,
};

/// A lock-free MVCC in-memory database parameterized over a typed database state `S`.
///
/// `Radex<S>` carries no bounds on its type declaration and auto-derives `Send` / `Sync`
/// whenever `S` does.
///
/// - **Reads:** [`read`](Self::read) pins the current snapshot in a [`ReadGuard`] without touching
///   any reference count; [`snapshot`](Self::snapshot) returns an owned, `O(1)`-clone
///   [`Snapshot`]. Both are lock-free, and readers never block writers or each other. Replaced
///   snapshots are reclaimed through epoch-based reclamation once no reader can observe them.
/// - **Writes ([`write`](Self::write)):** serialized by a single-writer mutex and published
///   atomically following the **commit -> publish -> notify** discipline. Dropping a [`Txn`]
///   without calling [`commit`](Txn::commit) automatically aborts and releases the writer lock.
pub struct Radex<S> {
  state: ebr::Root<S>,
  writer: Mutex<()>,
}

impl<S: Send + 'static> Radex<S> {
  /// Creates a new database initialized with the given state.
  ///
  /// `S` must be `Send + 'static` because a replaced snapshot may be destroyed later, by whichever
  /// thread reclaims it.
  pub fn new(initial: S) -> Self {
    Self {
      state: ebr::Root::new(initial),
      writer: Mutex::new(()),
    }
  }
}

impl<S> Radex<S> {
  /// Pins and borrows the current point-in-time snapshot of the entire database.
  ///
  /// This is the cheapest read: it changes no reference count. Keep the guard short-lived; use
  /// [`snapshot`](Self::snapshot) to hold a snapshot for long or to move it to another thread.
  ///
  /// # Panics
  ///
  /// Panics if called while the current thread's thread-local storage is being torn down.
  #[inline]
  pub fn read(&self) -> ReadGuard<'_, S> {
    self.state.read()
  }

  /// Returns an owned `O(1)` point-in-time snapshot of the entire database.
  ///
  /// # Panics
  ///
  /// Panics if called while the current thread's thread-local storage is being torn down.
  #[inline]
  pub fn snapshot(&self) -> Snapshot<S> {
    self.state.snapshot()
  }
}

impl<S: Schema> Radex<S> {
  /// Begins a serialized read-write transaction.
  ///
  /// Only one writer may be active at a time; concurrent readers continue observing the
  /// previous snapshot without blocking.
  pub fn write(&self) -> Txn<'_, S> {
    let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
    let base = self.state.snapshot();
    let txn = base.begin();
    Txn {
      db: self,
      _guard: guard,
      txn,
      base,
      deferred: crate::DeferredList::new(),
    }
  }
}

impl<S: Default + Send + 'static> Default for Radex<S> {
  fn default() -> Self {
    Self::new(S::default())
  }
}

type DeferredCallback<'a> = Box<dyn FnOnce() + Send + Sync + 'a>;

/// An active serialized write transaction on [`Radex`].
///
/// Access the schema's working transaction state through [`Deref`] / [`DerefMut`].
/// Call [`commit`](Self::commit) to atomically publish all mutations; dropping without
/// committing aborts cleanly with zero side effects.
///
/// Preserves conditional [`RefUnwindSafe`](core::panic::RefUnwindSafe) whenever `S` and `S::Txn`
/// are `RefUnwindSafe`. Intentionally does not implement by-value
/// [`UnwindSafe`](core::panic::UnwindSafe) because [`defer`](Self::defer) accepts arbitrary
/// `FnOnce() + Send + Sync + 'a` callbacks without an `UnwindSafe` bound; wrap by-value
/// `catch_unwind` calls with [`AssertUnwindSafe`](core::panic::AssertUnwindSafe).
pub struct Txn<'a, S: Schema> {
  db: &'a Radex<S>,
  _guard: MutexGuard<'a, ()>,
  txn: S::Txn,
  base: Snapshot<S>,
  deferred: crate::DeferredList<DeferredCallback<'a>>,
}

impl<'a, S: Schema> Txn<'a, S> {
  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.base
  }

  /// Registers a callback to run in LIFO order strictly after this transaction commits, publishes
  /// its new snapshot, fires watches, and releases the writer lock.
  ///
  /// If a callback panics, all remaining deferred callbacks still execute in LIFO order before
  /// the first panic is propagated. If the transaction is aborted or dropped without committing,
  /// deferred callbacks are discarded without running.
  #[inline]
  pub fn defer(&mut self, f: impl FnOnce() + Send + Sync + 'a) {
    self.deferred.push(Box::new(f));
  }

  /// Commits and atomically publishes the transaction, returning the new snapshot.
  ///
  /// Follows **commit -> publish -> notify -> unlock -> defer**: watchers wake only after readers
  /// can observe the new snapshot, and deferred callbacks run in LIFO order after the writer lock
  /// has been released.
  pub fn commit(self) -> Snapshot<S>
  where
    S: Send + 'static,
  {
    // Bind locals so any panic in `S::commit` drops `_guard` before `base` and `deferred`.
    let deferred = self.deferred;
    let base = self.base;
    let db = self.db;
    let _guard = self._guard;
    let (next, prev) = db.state.publish(S::commit(self.txn));
    let mut first_panic = None;
    #[cfg(feature = "watch")]
    crate::catch_first_panic(&mut first_panic, || next.notify_changes_since(&prev));
    drop(_guard);
    crate::catch_first_panic(&mut first_panic, || drop(prev));
    crate::catch_first_panic(&mut first_panic, || drop(base));
    if let Some(payload) = crate::run_deferred_lifo(deferred.into_vec(), |f| f(), first_panic) {
      std::panic::resume_unwind(payload);
    }
    next
  }

  /// Explicitly aborts the transaction, discarding all staged mutations and deferred callbacks.
  #[inline]
  pub fn abort(self) {
    drop(self);
  }
}

impl<S: Schema> Deref for Txn<'_, S> {
  type Target = S::Txn;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.txn
  }
}

impl<S: Schema> DerefMut for Txn<'_, S> {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.txn
  }
}
