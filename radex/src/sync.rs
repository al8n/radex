//! Thread-safe (`Send + Sync` when `S: Send + Sync`) MVCC database wrapper.

use core::{
  fmt,
  ops::{Deref, DerefMut},
};
use std::{boxed::Box, sync::Arc};

use crate::Schema;

mod root;

pub use self::root::{Reader, Snapshot};
pub use crate::{
  Bucket, BucketIter, BucketedIter, ExactBucketIter, MultiIndex, MultiIndexTxn, RowIter,
  SecondaryIndex, SecondaryIndexTxn, Table, TableTxn, UniqueIndex, UniqueIndexTxn,
};

/// A thread-safe MVCC in-memory database handle parameterized over a typed database state `S`.
///
/// `Radex<S>` is a cheaply cloneable handle (`Arc`-backed) with no bounds on its type declaration;
/// it auto-derives `Send` and `Sync` whenever `S` is `Send + Sync`.
///
/// - **Reads:** a reader waits for nobody while nothing is published, and never for a transaction.
///   Call [`reader`](Self::reader) once per reading thread and reuse [`Reader::read`], or call
///   [`snapshot`](Self::snapshot) for an owned `O(1)`-clone [`Snapshot`]. An old version is freed
///   immediately when its last holder lets go, on that thread and under no lock of this crate.
/// - **Writes ([`write`](Self::write) / [`try_write`](Self::try_write)):** serialized by a
///   single-writer mutex and published atomically. Dropping a [`Txn`] without calling
///   [`commit`](Txn::commit) automatically aborts and releases the writer lock.
///
/// ```compile_fail
/// fn covariant<'a>(db: radex::sync::Radex<&'static str>) -> radex::sync::Radex<&'a str> {
///   db
/// }
/// ```
///
/// ```compile_fail
/// fn contravariant<'a>(db: radex::sync::Radex<&'a str>) -> radex::sync::Radex<&'static str> {
///   db
/// }
/// ```
pub struct Radex<S> {
  shared: Arc<root::Shared<S>>,
}

impl<S> Clone for Radex<S> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      shared: Arc::clone(&self.shared),
    }
  }
}

impl<S> fmt::Debug for Radex<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Radex").finish_non_exhaustive()
  }
}

impl<S> Radex<S> {
  /// Creates a new database initialized with the given state at version `0`.
  pub fn new(initial: S) -> Self {
    Self {
      shared: Arc::new(root::Shared::new(initial)),
    }
  }

  /// Creates a per-thread [`Reader`] for fast repeated reads against this database.
  #[inline]
  pub fn reader(&self) -> Reader<S> {
    Reader::new(Arc::clone(&self.shared))
  }

  /// Returns an owned `O(1)` point-in-time [`Snapshot`] of the entire database.
  #[inline]
  pub fn snapshot(&self) -> Snapshot<S> {
    Snapshot::from_arc(self.shared.current())
  }
}

impl<S: Schema> Radex<S> {
  fn begin_with_guard<'a>(&'a self, guard: root::WriteGuard<'a>) -> Txn<'a, S> {
    let base = self.snapshot();
    let txn = base.begin();
    Txn {
      shared: &self.shared,
      guard,
      txn,
      touched: false,
      base,
      deferred: crate::DeferredList::new(),
    }
  }

  /// Begins a serialized read-write transaction.
  ///
  /// Only one writer may be active at a time; concurrent readers continue observing the
  /// previous snapshot without blocking on the transaction.
  ///
  /// # Panics
  ///
  /// Panics if the calling thread already holds an open [`Txn`] on this database.
  pub fn write(&self) -> Txn<'_, S> {
    let guard = self.shared.lock_writer();
    self.begin_with_guard(guard)
  }

  /// Attempts to begin a serialized read-write transaction without blocking.
  ///
  /// Returns `None` if another transaction is already open on this database (on this thread or
  /// another thread).
  pub fn try_write(&self) -> Option<Txn<'_, S>> {
    let guard = self.shared.try_lock_writer()?;
    Some(self.begin_with_guard(guard))
  }
}

impl<S: Default> Default for Radex<S> {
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
///
/// ```compile_fail
/// fn contravariant<'a, S: radex::Schema>(
///   tx: radex::sync::Txn<'a, S>,
/// ) -> radex::sync::Txn<'static, S> {
///   tx
/// }
/// ```
pub struct Txn<'a, S: Schema> {
  // Field order is drop order on abort: `guard` releases the writer lock before `txn`, `base`,
  // or any deferred callback capture drops.
  shared: &'a root::Shared<S>,
  guard: root::WriteGuard<'a>,
  txn: S::Txn,
  touched: bool,
  base: Snapshot<S>,
  deferred: crate::DeferredList<DeferredCallback<'a>>,
}

impl<'a, S: Schema> Txn<'a, S> {
  /// Returns the immutable base [`Snapshot`] this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &Snapshot<S> {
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

  /// Commits and atomically publishes the transaction, returning the resulting [`Snapshot`].
  ///
  /// If the transaction was never mutably dereferenced, nothing is published, the version number
  /// does not advance, the base snapshot is returned, and registered deferred callbacks still run
  /// after the writer lock is released.
  ///
  /// Otherwise commits in order: `S::commit`, publish the new version, notify watches, release the
  /// writer lock, drop the old version, and run deferred callbacks in LIFO order.
  ///
  /// # Panics
  ///
  /// If a panic occurs before publication (for example inside [`Schema::commit`]), nothing is
  /// published, the writer lock is released, and deferred callbacks are discarded without running.
  /// If a panic occurs from a watch notification, a dropped old version, or a deferred callback,
  /// it happens after publication: the new version is already published, the writer lock is
  /// released, all remaining deferred callbacks still run, and the first panic is resumed.
  pub fn commit(self) -> Snapshot<S> {
    // Bind `guard` after `base` and `deferred` so a panic in `S::commit` frees the writer lock
    // before `base` and `deferred` drop.
    let Txn {
      deferred,
      base,
      shared,
      guard,
      txn,
      touched,
    } = self;
    let mut first_panic = None;
    let result = if touched {
      let next = S::commit(txn);
      let next_number = base
        .version()
        .checked_add(1)
        .expect("radex version number overflow");
      let (new, old) = shared.publish(next_number, next);
      #[cfg(feature = "watch")]
      crate::catch_first_panic(&mut first_panic, || {
        new.state.notify_changes_since(&old.state);
      });
      drop(guard);
      crate::catch_first_panic(&mut first_panic, || drop(old));
      crate::catch_first_panic(&mut first_panic, || drop(base));
      Snapshot::from_arc(new)
    } else {
      drop(guard);
      crate::catch_first_panic(&mut first_panic, || drop(txn));
      base
    };
    if let Some(payload) = crate::run_deferred_lifo(deferred.into_vec(), |f| f(), first_panic) {
      std::panic::resume_unwind(payload);
    }
    result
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
    self.touched = true;
    &mut self.txn
  }
}
