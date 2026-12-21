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
  cell::{Cell, RefCell},
  ops::{Deref, DerefMut},
};
use std::boxed::Box;
#[cfg(feature = "std")]
use std::vec::Vec;

pub use bucket::{Bucket, BucketIter};
pub use index::{
  MultiIndex, MultiIndexTxn, SecondaryIndex, SecondaryIndexTxn, UniqueIndex, UniqueIndexTxn,
};
pub use iter::{BucketedIter, ExactBucketIter, RowIter};
pub use table::{Table, TableTxn};

use crate::Schema;

#[cold]
#[inline(never)]
const fn stale_commit() -> ! {
  panic!("cannot commit stale unsync transaction: database was modified since transaction began")
}

/// A single-threaded MVCC in-memory database usable in `no_std + alloc`, WASM, and
/// thread-per-core architectures without atomic synchronization overhead.
///
/// Carries no bounds on `S` at the type level; `Clone` and [`Schema`] are required only on the
/// operations that clone snapshots or execute transactions.
pub struct Radex<S> {
  state: RefCell<S>,
  generation: Cell<u64>,
}

impl<S> Radex<S> {
  /// Creates a new single-threaded database initialized with the given state.
  pub const fn new(initial: S) -> Self {
    Self {
      state: RefCell::new(initial),
      generation: Cell::new(0),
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
  /// all staged mutations and discards deferred callbacks. Overlapping transactions may be opened
  /// and aborted freely, but committing a transaction after another transaction has already
  /// committed panics without modifying the database state.
  pub fn write(&self) -> Txn<'_, S> {
    let (base_gen, base) = {
      let state = self.state.borrow();
      (self.generation.get(), state.clone())
    };
    let txn = base.begin();
    Txn {
      state: Some(TxnState {
        db: self,
        base_gen,
        txn,
        base,
        deferred: crate::DeferredList::new(),
      }),
    }
  }
}

impl<S: Default> Default for Radex<S> {
  fn default() -> Self {
    Self::new(S::default())
  }
}

type DeferredCallback<'a> = Box<dyn FnOnce() + 'a>;

struct TxnState<'a, S: Schema> {
  db: &'a Radex<S>,
  base_gen: u64,
  txn: S::Txn,
  base: S,
  deferred: crate::DeferredList<DeferredCallback<'a>>,
}

#[cfg(feature = "std")]
fn abort_state<S: Schema>(state: TxnState<'_, S>, explicit: bool) -> Option<crate::PanicPayload> {
  let TxnState {
    db: _,
    base_gen: _,
    txn,
    base,
    deferred,
  } = state;
  let deferred = deferred.into_vec();
  let mut first_panic = None;
  crate::catch_first_panic_scoped_mode(&mut first_panic, explicit, || S::__drop_txn_isolated(txn));
  crate::catch_first_panic_scoped_mode(&mut first_panic, explicit, || drop(base));
  crate::drop_deferred_lifo(deferred, &mut first_panic, explicit);
  first_panic
}

/// An active single-threaded write transaction on [`unsync::Radex`](Radex).
pub struct Txn<'a, S: Schema> {
  state: Option<TxnState<'a, S>>,
}

impl<'a, S: Schema> Txn<'a, S> {
  #[inline]
  fn state(&self) -> &TxnState<'a, S> {
    self
      .state
      .as_ref()
      .expect("active unsync transaction state")
  }

  #[inline]
  fn state_mut(&mut self) -> &mut TxnState<'a, S> {
    self
      .state
      .as_mut()
      .expect("active unsync transaction state")
  }

  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.state().base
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
    self.state_mut().deferred.push(Box::new(f));
  }

  /// Explicitly aborts the transaction, discarding all staged mutations and deferred callbacks.
  #[inline]
  pub fn abort(self) {
    #[cfg(feature = "std")]
    let _pause = crate::DropScopePauseGuard::enter();
    self.abort_inner();
  }

  #[inline]
  fn abort_inner(mut self) {
    #[cfg(feature = "std")]
    if let Some(state) = self.state.take()
      && let Some(payload) = abort_state(state, true)
    {
      std::panic::resume_unwind(payload);
    }
    #[cfg(not(feature = "std"))]
    drop(self.state.take());
  }
}

#[cfg(feature = "std")]
impl<S: Schema> Drop for Txn<'_, S> {
  #[inline]
  fn drop(&mut self) {
    if let Some(state) = self.state.take()
      && let Some(payload) = abort_state(state, false)
    {
      crate::finish_drop_panic(payload);
    }
  }
}

impl<'a, S: Schema + Clone> Txn<'a, S> {
  /// Commits and publishes the transaction, returning the new snapshot.
  ///
  /// Follows **commit -> publish -> notify -> defer**: deferred callbacks run in LIFO order after
  /// the new snapshot is published and the internal `RefCell` borrow is released.
  ///
  /// # Panics
  ///
  /// Panics before modifying the database state if another transaction has already committed since
  /// this transaction began.
  pub fn commit(self) -> S {
    #[cfg(feature = "std")]
    let _pause = crate::DropScopePauseGuard::enter();
    self.commit_inner()
  }

  fn commit_inner(mut self) -> S {
    let TxnState {
      db,
      base_gen,
      deferred,
      base,
      mut txn,
    } = self.state.take().expect("active unsync transaction state");
    #[cfg(feature = "std")]
    {
      let deferred = deferred.into_vec();
      let abort_pre_publish = |mut first_panic: Option<crate::PanicPayload>,
                               txn: S::Txn,
                               base: S,
                               deferred: Vec<DeferredCallback<'a>>|
       -> ! {
        crate::catch_first_panic_scoped(&mut first_panic, || S::__drop_txn_isolated(txn));
        crate::catch_first_panic_scoped(&mut first_panic, || drop(base));
        crate::drop_deferred_lifo(deferred, &mut first_panic, false);
        std::panic::resume_unwind(first_panic.expect("pre-publication panic payload preserved"));
      };

      let next_gen = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if db.generation.get() != base_gen {
          stale_commit();
        }
        base_gen
          .checked_add(1)
          .expect("unsync transaction generation overflow")
      })) {
        Ok(next_gen) => next_gen,
        Err(payload) => abort_pre_publish(Some(payload), txn, base, deferred),
      };

      let next =
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| S::commit(&mut txn))) {
          Ok(next) => next,
          Err(payload) => abort_pre_publish(Some(payload), txn, base, deferred),
        };

      let mut published =
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| next.clone())) {
          Ok(published) => Some(published),
          Err(payload) => {
            let mut first_panic = Some(payload);
            crate::catch_first_panic_scoped(&mut first_panic, || drop(next));
            abort_pre_publish(first_panic, txn, base, deferred);
          }
        };

      let prev = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut state = db.state.borrow_mut();
        if db.generation.get() != base_gen {
          drop(state);
          stale_commit();
        }
        let prev = core::mem::replace(
          &mut *state,
          published.take().expect("published snapshot present"),
        );
        db.generation.set(next_gen);
        drop(state);
        prev
      })) {
        Ok(prev) => prev,
        Err(payload) => {
          let mut first_panic = Some(payload);
          crate::catch_first_panic_scoped(&mut first_panic, || drop(published.take()));
          crate::catch_first_panic_scoped(&mut first_panic, || drop(next));
          abort_pre_publish(first_panic, txn, base, deferred);
        }
      };

      let mut first_panic = None;
      #[cfg(feature = "watch")]
      crate::catch_first_panic(&mut first_panic, || next.notify_changes_since(&prev));
      crate::catch_first_panic_scoped_explicit(&mut first_panic, || drop(prev));
      crate::catch_first_panic_scoped_explicit(&mut first_panic, || S::__drop_txn_isolated(txn));
      crate::catch_first_panic_scoped_explicit(&mut first_panic, || drop(base));

      if let Some(payload) = crate::run_deferred_lifo(deferred, |f| f(), first_panic) {
        let mut resume = Some(payload);
        crate::catch_first_panic_scoped(&mut resume, || drop(next));
        std::panic::resume_unwind(resume.expect("first panic payload preserved"));
      }
      next
    }
    #[cfg(not(feature = "std"))]
    {
      // `deferred` is bound before `base` and `txn` so any unwind drops staged state and `base`
      // before `DeferredList` drains uninvoked captures in LIFO order. Before deliberate panics,
      // explicitly release any `RefCell` borrow and drop staged values + `deferred` first so
      // capture destructors cannot cause a nested panic during unwinding.
      if db.generation.get() != base_gen {
        drop(txn);
        drop(base);
        drop(deferred);
        stale_commit();
      }
      let next_gen = match base_gen.checked_add(1) {
        Some(next_gen) => next_gen,
        None => {
          drop(txn);
          drop(base);
          drop(deferred);
          panic!("unsync transaction generation overflow");
        }
      };
      let next = S::commit(&mut txn);
      let published = next.clone();
      let prev = {
        let mut state = db.state.borrow_mut();
        if db.generation.get() != base_gen {
          drop(state);
          drop(published);
          drop(next);
          drop(txn);
          drop(base);
          drop(deferred);
          stale_commit();
        }
        let prev = core::mem::replace(&mut *state, published);
        db.generation.set(next_gen);
        prev
      };
      let guard = crate::DeferredLifoGuard::new(deferred.into_vec(), |f| f());
      {
        // Bind `prev_snap`, `committed_txn`, and `base_snap` inside an inner scope after `guard`
        // so that even if `notify_changes_since` unwinds, all three drop before `guard` runs
        // deferred callbacks.
        let (base_snap, committed_txn, prev_snap) = (base, txn, prev);
        #[cfg(feature = "watch")]
        next.notify_changes_since(&prev_snap);
        drop(prev_snap);
        drop(committed_txn);
        drop(base_snap);
      }
      guard.run();
      next
    }
  }
}

impl<S: Schema> Deref for Txn<'_, S> {
  type Target = S::Txn;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.state().txn
  }
}

impl<S: Schema> DerefMut for Txn<'_, S> {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.state_mut().txn
  }
}
