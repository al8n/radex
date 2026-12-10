//! Single-threaded (`!Send`, `!Sync`) `no_std + alloc` MVCC database, tables, and indexes.
//!
//! Every persistent structure in this module (`Table`, `UniqueIndex`, `SecondaryIndex`,
//! `MultiIndex`, and `Bucket`) is backed by `Rc` and `iradix::unsync::Radix`, eliminating all
//! atomic reference-count traffic for thread-per-core and WebAssembly deployments.

mod bucket;
mod index;
mod iter;
mod table;

use core::{
  cell::RefCell,
  ops::{Deref, DerefMut},
};
use std::{boxed::Box, vec::Vec};

pub use bucket::{Bucket, BucketIter};
pub use index::{
  MultiIndex, MultiIndexTxn, SecondaryIndex, SecondaryIndexTxn, UniqueIndex, UniqueIndexTxn,
};
pub use iter::{BucketedIter, RowIter};
pub use table::{Table, TableTxn};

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
  /// Dropping the returned [`Txn`] without calling [`commit`](Txn::commit) aborts
  /// all staged mutations and discards deferred callbacks.
  pub fn write(&self) -> Txn<'_, S> {
    let base = self.snapshot();
    let txn = base.begin();
    Txn {
      db: self,
      base,
      txn,
      deferred: Vec::new(),
    }
  }
}

impl<S: Default> Default for Radex<S> {
  fn default() -> Self {
    Self::new(S::default())
  }
}

/// An active single-threaded write transaction on [`unsync::Radex`](Radex).
pub struct Txn<'a, S: Schema> {
  db: &'a Radex<S>,
  base: S,
  txn: S::Txn,
  deferred: Vec<Box<dyn FnOnce() + 'a>>,
}

impl<'a, S: Schema> Txn<'a, S> {
  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.base
  }

  /// Registers a callback to run in LIFO order strictly after this transaction commits and
  /// publishes its new snapshot.
  ///
  /// If a callback panics, remaining deferred callbacks still execute in LIFO order before
  /// unwinding continues (with `std`, all panics are caught and the first panic is resumed;
  /// on `no_std + alloc`, remaining callbacks drain via a drop guard). If the transaction is
  /// aborted or dropped without committing, deferred callbacks are discarded without running.
  #[inline]
  pub fn defer(&mut self, f: impl FnOnce() + 'a) {
    self.deferred.push(Box::new(f));
  }

  /// Explicitly aborts the transaction, discarding all staged mutations and deferred callbacks.
  #[inline]
  pub fn abort(self) {
    drop(self);
  }
}

impl<S: Schema + Clone> Txn<'_, S> {
  /// Commits and publishes the transaction, returning the new snapshot.
  ///
  /// Follows **commit -> publish -> notify -> defer**: deferred callbacks run in LIFO order after
  /// the new snapshot is published and the internal `RefCell` borrow is released.
  pub fn commit(self) -> S {
    let Self {
      db,
      base,
      txn,
      deferred,
    } = self;
    let next = S::commit(txn);
    let published = next.clone();
    let prev = core::mem::replace(&mut *db.state.borrow_mut(), published);
    #[cfg(feature = "std")]
    {
      let mut first_panic = None;
      #[cfg(feature = "watch")]
      crate::catch_first_panic(&mut first_panic, || next.notify_changes_since(&prev));
      crate::catch_first_panic(&mut first_panic, || drop(prev));
      crate::catch_first_panic(&mut first_panic, || drop(base));
      if let Some(payload) = crate::run_deferred_lifo(deferred, |f| f(), first_panic) {
        let mut resume = Some(payload);
        crate::catch_first_panic(&mut resume, || drop(next));
        std::panic::resume_unwind(resume.expect("first panic payload preserved"));
      }
    }
    #[cfg(not(feature = "std"))]
    {
      // Construct the guard before moving `prev` and `base` into the inner block so both old
      // snapshots finish dropping before deferred callbacks drain on unwind.
      let deferred_guard = crate::DeferredLifoGuard::new(deferred, |f| f());
      {
        let (old_state, old_base) = (prev, base);
        #[cfg(feature = "watch")]
        next.notify_changes_since(&old_state);
        drop(old_state);
        drop(old_base);
      }
      deferred_guard.run();
    }
    next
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
