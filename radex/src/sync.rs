//! Thread-safe (`Send + Sync` when `S: Send + Sync`) lock-free MVCC database wrapper.

use core::ops::{Deref, DerefMut};
use std::{
  boxed::Box,
  sync::{Arc, Mutex, MutexGuard},
};

use arc_swap::ArcSwap;

use crate::Schema;
pub use crate::{
  Bucket, BucketIter, BucketedIter, ExactBucketIter, MultiIndex, MultiIndexTxn, RowIter,
  SecondaryIndex, SecondaryIndexTxn, Table, TableTxn, UniqueIndex, UniqueIndexTxn,
};

/// A lock-free MVCC in-memory database parameterized over a typed database state `S`.
///
/// `Radex<S>` carries no bounds on its type declaration and auto-derives `Send` / `Sync`
/// whenever `S` does.
///
/// - **Reads ([`read`](Self::read) / [`snapshot`](Self::snapshot)):** wait-free `O(1)` atomic
///   loads returning an immutable `Arc<S>` snapshot. Readers never block writers or each other.
/// - **Writes ([`write`](Self::write)):** serialized by a single-writer mutex and published
///   atomically following the **commit -> publish -> notify** discipline. Dropping a [`Txn`]
///   without calling [`commit`](Txn::commit) automatically aborts and releases the writer lock.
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
  pub fn write(&self) -> Txn<'_, S> {
    let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
    let base = self.state.load_full();
    let txn = base.begin();
    Txn {
      state: Some(TxnState {
        db: self,
        guard,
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

type DeferredCallback<'a> = Box<dyn FnOnce() + Send + Sync + 'a>;

struct TxnState<'a, S: Schema> {
  db: &'a Radex<S>,
  guard: MutexGuard<'a, ()>,
  txn: S::Txn,
  base: Arc<S>,
  deferred: crate::DeferredList<DeferredCallback<'a>>,
}

fn abort_state<S: Schema>(state: TxnState<'_, S>) {
  let TxnState {
    db: _,
    guard,
    txn,
    base,
    deferred,
  } = state;
  // Release the writer mutex before dropping `txn`, `base`, and uninvoked deferred captures so
  // destructors cannot deadlock on `db.write()` and panicking destructors cannot abort.
  drop(guard);
  let deferred = deferred.into_vec();
  let mut first_panic = None;
  crate::catch_first_panic(&mut first_panic, || drop(txn));
  crate::catch_first_panic(&mut first_panic, || drop(base));
  crate::drop_deferred_lifo(deferred, &mut first_panic);
  if let Some(payload) = first_panic {
    if std::thread::panicking() {
      crate::drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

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
  state: Option<TxnState<'a, S>>,
}

impl<'a, S: Schema> Txn<'a, S> {
  #[inline]
  fn state(&self) -> &TxnState<'a, S> {
    self.state.as_ref().expect("active sync transaction state")
  }

  #[inline]
  fn state_mut(&mut self) -> &mut TxnState<'a, S> {
    self.state.as_mut().expect("active sync transaction state")
  }

  /// Returns the immutable base snapshot this write transaction was opened against.
  #[inline]
  pub fn base(&self) -> &S {
    &self.state().base
  }

  /// Registers a callback to run in LIFO order strictly after this transaction commits, publishes
  /// its new snapshot, fires watches, and releases the writer lock.
  ///
  /// If a callback panics, all remaining deferred callbacks still execute in LIFO order before
  /// the first panic is propagated. If the transaction is aborted or dropped without committing,
  /// deferred callbacks are discarded without running.
  #[inline]
  pub fn defer(&mut self, f: impl FnOnce() + Send + Sync + 'a) {
    self.state_mut().deferred.push(Box::new(f));
  }

  /// Commits and atomically publishes the transaction, returning the new snapshot.
  ///
  /// Follows **commit -> publish -> notify -> unlock -> defer**: watchers wake only after readers
  /// can observe the new snapshot, and deferred callbacks run in LIFO order after the writer lock
  /// has been released.
  pub fn commit(mut self) -> Arc<S> {
    let TxnState {
      db,
      guard,
      txn,
      base,
      deferred,
    } = self.state.take().expect("active sync transaction state");
    let deferred = deferred.into_vec();

    // Check table invalidation by reference before consuming `txn` so a rejected commit unlocks
    // the writer mutex before any staged rows are dropped.
    let is_poisoned =
      match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| S::is_txn_poisoned(&txn))) {
        Ok(poisoned) => poisoned,
        Err(payload) => {
          drop(guard);
          let mut first_panic = Some(payload);
          crate::catch_first_panic(&mut first_panic, || drop(txn));
          crate::catch_first_panic(&mut first_panic, || drop(base));
          crate::drop_deferred_lifo(deferred, &mut first_panic);
          std::panic::resume_unwind(first_panic.expect("poison check panic payload preserved"));
        }
      };
    if is_poisoned {
      drop(guard);
      let mut first_panic = None;
      crate::catch_first_panic(&mut first_panic, || drop(txn));
      crate::catch_first_panic(&mut first_panic, || drop(base));
      crate::drop_deferred_lifo(deferred, &mut first_panic);
      if let Some(payload) = first_panic {
        crate::drop_panic_payload(payload);
      }
      crate::table::poisoned();
    }

    let mut guard = Some(guard);
    let mut base = Some(base);
    let mut first_panic: Option<crate::PanicPayload> = None;
    let mut published_next: Option<Arc<S>> = None;

    let commit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      S::commit_with_cleanup(txn, |committed| {
        let next = Arc::new(committed);
        let prev = db.state.swap(Arc::clone(&next));
        #[cfg(feature = "watch")]
        crate::catch_first_panic(&mut first_panic, || next.notify_changes_since(&prev));
        drop(guard.take());
        published_next = Some(next);
        crate::catch_first_panic(&mut first_panic, || drop(prev));
        crate::catch_first_panic(&mut first_panic, || drop(base.take()));
      });
    }));

    // Ensure the writer mutex is always released before tearing down remaining state, even if a
    // custom `Schema::commit_with_cleanup` panicked before invoking `publish`.
    drop(guard.take());

    if let Err(payload) = commit_res {
      if first_panic.is_none() {
        first_panic = Some(payload);
      } else {
        crate::drop_panic_payload(payload);
      }
    }

    let Some(next) = published_next else {
      if let Some(base) = base.take() {
        crate::catch_first_panic(&mut first_panic, || drop(base));
      }
      crate::drop_deferred_lifo(deferred, &mut first_panic);
      if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
      }
      panic!("Schema::commit_with_cleanup returned without invoking publish");
    };

    if let Some(base) = base.take() {
      crate::catch_first_panic(&mut first_panic, || drop(base));
    }
    if let Some(payload) = crate::run_deferred_lifo(deferred, |f| f(), first_panic) {
      let mut resume = Some(payload);
      crate::catch_first_panic(&mut resume, || drop(next));
      std::panic::resume_unwind(resume.expect("first panic payload preserved"));
    }
    next
  }

  /// Explicitly aborts the transaction, discarding all staged mutations and deferred callbacks.
  #[inline]
  pub fn abort(mut self) {
    if let Some(state) = self.state.take() {
      abort_state(state);
    }
  }
}

impl<S: Schema> Drop for Txn<'_, S> {
  #[inline]
  fn drop(&mut self) {
    if let Some(state) = self.state.take() {
      abort_state(state);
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
