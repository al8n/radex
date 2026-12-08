//! Thread-safe (`Send + Sync` when `S: Send + Sync`) lock-free MVCC database wrapper.

use alloc::sync::Arc;
use core::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard};

use arc_swap::ArcSwap;

use crate::Schema;

/// A lock-free MVCC in-memory database parameterized over a typed database state `S`.
///
/// `Radex<S>` carries no bounds on its type declaration and auto-derives `Send` / `Sync`
/// whenever `S` does.
///
/// - **Reads ([`read`](Self::read) / [`snapshot`](Self::snapshot)):** wait-free `O(1)` atomic
///   loads returning an immutable `Arc<S>` snapshot. Readers never block writers or each other.
/// - **Writes ([`write`](Self::write)):** serialized by a single-writer mutex and published
///   atomically following the **commit -> publish -> notify** discipline. Dropping a
///   [`WriteTxn`] without calling [`commit`](WriteTxn::commit) automatically aborts and
///   releases the writer lock.
pub struct Radex<S> {
  state: ArcSwap<S>,
  writer: Mutex<()>,
}

impl<S> Radex<S> {
  /// Creates a new database initialized with the given state.
  pub fn new(initial: S) -> Self {
    Self {
      state: ArcSwap::from_pointee(initial),
      writer: Mutex::new(()),
    }
  }

  /// Returns a wait-free, point-in-time immutable snapshot of the entire database.
  #[inline]
  pub fn read(&self) -> Arc<S> {
    self.state.load_full()
  }

  /// Alias for [`read`](Self::read): captures an `O(1)` point-in-time snapshot.
  #[inline]
  pub fn snapshot(&self) -> Arc<S> {
    self.read()
  }
}

impl<S: Schema> Radex<S> {
  /// Begins a serialized read-write transaction.
  ///
  /// Only one writer may be active at a time; concurrent readers continue observing the
  /// previous snapshot without blocking.
  pub fn write(&self) -> WriteTxn<'_, S> {
    let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
    let base = self.state.load_full();
    let txn = base.begin();
    WriteTxn {
      db: self,
      _guard: guard,
      base,
      txn,
    }
  }
}

impl<S: Default> Default for Radex<S> {
  fn default() -> Self {
    Self::new(S::default())
  }
}

/// An active serialized write transaction on [`Radex`].
///
/// Access the schema's working transaction state through [`Deref`] / [`DerefMut`].
/// Call [`commit`](Self::commit) to atomically publish all mutations; dropping without
/// committing aborts cleanly with zero side effects.
pub struct WriteTxn<'a, S: Schema> {
  db: &'a Radex<S>,
  _guard: MutexGuard<'a, ()>,
  base: Arc<S>,
  txn: S::Txn,
}

impl<S: Schema> WriteTxn<'_, S> {
  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.base
  }

  /// Commits and atomically publishes the transaction, returning the new snapshot.
  ///
  /// Follows **commit -> publish -> notify**: watchers wake only after readers can observe
  /// the new snapshot.
  pub fn commit(self) -> Arc<S> {
    let Self {
      db,
      _guard,
      base,
      txn,
    } = self;
    let next = Arc::new(S::commit(txn));
    db.state.store(Arc::clone(&next));
    #[cfg(feature = "watch")]
    next.notify_changes_since(&base);
    #[cfg(not(feature = "watch"))]
    let _ = base;
    drop(_guard);
    next
  }

  /// Explicitly aborts the transaction, discarding all staged mutations.
  #[inline]
  pub fn abort(self) {
    drop(self);
  }
}

impl<S: Schema> Deref for WriteTxn<'_, S> {
  type Target = S::Txn;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.txn
  }
}

impl<S: Schema> DerefMut for WriteTxn<'_, S> {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.txn
  }
}
