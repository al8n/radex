//! Single-threaded (`!Sync`) `no_std + alloc` MVCC database wrapper.

use core::{
  cell::RefCell,
  ops::{Deref, DerefMut},
};

use crate::Schema;

/// A single-threaded MVCC in-memory database usable in `no_std + alloc`, WASM, and
/// thread-per-core architectures without atomic synchronization overhead.
///
/// Carries no bounds on `S` at the type level; `Clone` and [`Schema`] are required only on the
/// operations that clone snapshots or execute transactions.
pub struct Radex<S> {
  state: RefCell<S>,
}

impl<S> Radex<S> {
  /// Creates a new single-threaded database initialized with the given state.
  pub const fn new(initial: S) -> Self {
    Self {
      state: RefCell::new(initial),
    }
  }
}

impl<S: Clone> Radex<S> {
  /// Captures an `O(1)` point-in-time immutable snapshot of the entire database.
  #[inline]
  pub fn snapshot(&self) -> S {
    self.state.borrow().clone()
  }
}

impl<S: Schema + Clone> Radex<S> {
  /// Begins a write transaction against the current snapshot.
  ///
  /// Dropping the returned [`WriteTxn`] without calling [`commit`](WriteTxn::commit) aborts
  /// all staged mutations.
  pub fn write(&self) -> WriteTxn<'_, S> {
    let base = self.snapshot();
    let txn = base.begin();
    WriteTxn {
      db: self,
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

/// An active single-threaded write transaction on [`unsync::Radex`](Radex).
pub struct WriteTxn<'a, S: Schema> {
  db: &'a Radex<S>,
  base: S,
  txn: S::Txn,
}

impl<S: Schema> WriteTxn<'_, S> {
  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.base
  }

  /// Explicitly aborts the transaction, discarding all staged mutations.
  #[inline]
  pub fn abort(self) {
    drop(self);
  }
}

impl<S: Schema + Clone> WriteTxn<'_, S> {
  /// Commits and publishes the transaction, returning the new snapshot.
  pub fn commit(self) -> S {
    let Self { db, base, txn } = self;
    let next = S::commit(txn);
    *db.state.borrow_mut() = next.clone();
    #[cfg(feature = "watch")]
    next.notify_changes_since(&base);
    #[cfg(not(feature = "watch"))]
    let _ = base;
    next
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
