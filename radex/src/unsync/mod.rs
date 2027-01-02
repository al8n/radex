//! Single-threaded (`!Send`, `!Sync`) `no_std + alloc` MVCC database, tables, and indexes.
//!
//! Every persistent structure in this module (`Radex`, `Reader`, `Snapshot`, `Table`,
//! `UniqueIndex`, `SecondaryIndex`, `MultiIndex`, and `Bucket`) is backed by `Rc` and
//! `iradix::unsync::Radix`, eliminating all atomic reference-count traffic for thread-per-core and
//! WebAssembly deployments.

mod bucket;
mod index;
mod iter;
mod table;

use core::{
  cell::{Cell, RefCell},
  fmt, mem,
  ops::{Deref, DerefMut},
};
use std::{boxed::Box, rc::Rc};

pub use bucket::{Bucket, BucketIter};
use cheap_clone::CheapClone;
pub use index::{
  MultiIndex, MultiIndexTxn, SecondaryIndex, SecondaryIndexTxn, UniqueIndex, UniqueIndexTxn,
};
pub use iter::{BucketedIter, ExactBucketIter, RowIter};
pub use table::{Table, TableTxn};

use crate::Schema;

const STALE_MSG: &str =
  "cannot commit stale unsync transaction: database was modified since transaction began";

#[cold]
#[inline(never)]
fn stale_commit() -> ! {
  panic!("{STALE_MSG}")
}

/// Error returned by [`Txn::try_commit`] when another transaction committed after this transaction
/// opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stale;

impl fmt::Display for Stale {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(STALE_MSG)
  }
}

impl core::error::Error for Stale {}

struct Version<S> {
  number: u64,
  state: S,
}

struct Shared<S> {
  number: Cell<u64>,
  current: RefCell<Rc<Version<S>>>,
}

impl<S> Shared<S> {
  fn new(initial: S) -> Self {
    Self {
      number: Cell::new(0),
      current: RefCell::new(Rc::new(Version {
        number: 0,
        state: initial,
      })),
    }
  }

  fn current(&self) -> Rc<Version<S>> {
    Rc::clone(&self.current.borrow())
  }

  fn publish(&self, number: u64, state: S) -> (Rc<Version<S>>, Rc<Version<S>>) {
    let new = Rc::new(Version { number, state });
    let result = Rc::clone(&new);
    let mut current = self.current.borrow_mut();
    let old = mem::replace(&mut *current, new);
    self.number.set(number);
    drop(current);
    (result, old)
  }
}

/// An owned, reference-counted snapshot of an [`unsync::Radex`](Radex).
///
/// Returned by [`Radex::snapshot`], [`Reader::read`], [`Txn::commit`], and [`Txn::try_commit`].
/// Cloning is `O(1)`. An old version is dropped immediately when its last holder lets go, with no
/// internal borrow held.
///
/// ```compile_fail
/// fn contravariant<'a>(
///   s: radex::unsync::Snapshot<&'a str>,
/// ) -> radex::unsync::Snapshot<&'static str> {
///   s
/// }
/// ```
pub struct Snapshot<S> {
  version: Rc<Version<S>>,
}

impl<S> Snapshot<S> {
  #[inline]
  const fn from_rc(version: Rc<Version<S>>) -> Self {
    Self { version }
  }

  /// Returns the monotonically increasing version number of this snapshot.
  ///
  /// The initial state starts at `0`, and each published write transaction advances the version
  /// by `1`.
  #[inline]
  pub fn version(&self) -> u64 {
    self.version.number
  }
}

impl<S> Deref for Snapshot<S> {
  type Target = S;

  #[inline]
  fn deref(&self) -> &S {
    &self.version.state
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
    Self {
      version: Rc::clone(&self.version),
    }
  }
}

impl<S> CheapClone for Snapshot<S> {}

impl<S: fmt::Debug> fmt::Debug for Snapshot<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&**self, f)
  }
}

/// A caching reader handle for an [`unsync::Radex`](Radex).
///
/// An idle `Reader` keeps its last read [`Snapshot`] alive, along with any rows or trie nodes
/// replaced since that version. Call [`release`](Self::release) before parking or yielding so old
/// versions can be freed promptly.
///
/// ```compile_fail
/// fn covariant<'a>(r: radex::unsync::Reader<&'static str>) -> radex::unsync::Reader<&'a str> {
///   r
/// }
/// ```
///
/// ```compile_fail
/// fn contravariant<'a>(r: radex::unsync::Reader<&'a str>) -> radex::unsync::Reader<&'static str> {
///   r
/// }
/// ```
pub struct Reader<S> {
  shared: Rc<Shared<S>>,
  number: u64,
  held: Option<Snapshot<S>>,
}

impl<S> Reader<S> {
  #[inline]
  const fn new(shared: Rc<Shared<S>>) -> Self {
    Self {
      shared,
      number: 0,
      held: None,
    }
  }

  /// Returns a reference to the newest published [`Snapshot`].
  #[inline]
  pub fn read(&mut self) -> &Snapshot<S> {
    if self.held.is_none() || self.shared.number.get() != self.number {
      self.renew();
    }
    self.held.as_ref().expect("renewed above")
  }

  #[cold]
  #[inline(never)]
  fn renew(&mut self) {
    let new = self.shared.current();
    self.number = new.number;
    drop(self.held.replace(Snapshot::from_rc(new)));
  }

  /// Drops the cached [`Snapshot`], if any, without reading a newer version.
  ///
  /// The next call to [`read`](Self::read) fetches the current version.
  #[inline]
  pub fn release(&mut self) {
    drop(self.held.take());
  }
}

impl<S> fmt::Debug for Reader<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Reader")
      .field("version", &self.held.as_ref().map(Snapshot::version))
      .finish_non_exhaustive()
  }
}

/// A single-threaded MVCC in-memory database handle usable in `no_std + alloc`, WASM, and
/// thread-per-core architectures without atomic synchronization overhead.
///
/// `Radex<S>` is a cheaply cloneable handle (`Rc`-backed) carrying no bounds on `S` at the type
/// level; [`Schema`] is required only on [`write`](Self::write) and [`Txn`].
///
/// ```compile_fail
/// fn covariant<'a>(db: radex::unsync::Radex<&'static str>) -> radex::unsync::Radex<&'a str> {
///   db
/// }
/// ```
///
/// ```compile_fail
/// fn contravariant<'a>(db: radex::unsync::Radex<&'a str>) -> radex::unsync::Radex<&'static str> {
///   db
/// }
/// ```
pub struct Radex<S> {
  shared: Rc<Shared<S>>,
}

impl<S> Clone for Radex<S> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      shared: Rc::clone(&self.shared),
    }
  }
}

impl<S> fmt::Debug for Radex<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Radex").finish_non_exhaustive()
  }
}

impl<S> Radex<S> {
  /// Creates a new single-threaded database initialized with the given state at version `0`.
  pub fn new(initial: S) -> Self {
    Self {
      shared: Rc::new(Shared::new(initial)),
    }
  }

  /// Creates a caching [`Reader`] for repeated reads against this database.
  #[inline]
  pub fn reader(&self) -> Reader<S> {
    Reader::new(Rc::clone(&self.shared))
  }

  /// Captures an `O(1)` point-in-time immutable [`Snapshot`] of the entire database.
  #[inline]
  pub fn snapshot(&self) -> Snapshot<S> {
    Snapshot::from_rc(self.shared.current())
  }
}

impl<S: Schema> Radex<S> {
  /// Begins a write transaction against the current snapshot.
  ///
  /// Dropping the returned [`Txn`] without calling [`commit`](Txn::commit) or
  /// [`try_commit`](Txn::try_commit) aborts all staged mutations and discards deferred callbacks.
  /// Overlapping transactions may be opened and aborted freely; committing a touched transaction
  /// after another touched transaction has already committed returns [`Err(Stale)`](Stale) from
  /// [`Txn::try_commit`] or panics from [`Txn::commit`].
  pub fn write(&self) -> Txn<'_, S> {
    let base = self.snapshot();
    let txn = base.begin();
    Txn {
      shared: &self.shared,
      txn,
      touched: false,
      base,
      deferred: crate::DeferredList::new(),
    }
  }
}

impl<S: Default> Default for Radex<S> {
  fn default() -> Self {
    Self::new(S::default())
  }
}

type DeferredCallback<'a> = Box<dyn FnOnce() + 'a>;

/// An active single-threaded write transaction on [`unsync::Radex`](Radex).
///
/// ```compile_fail
/// fn contravariant<'a, S: radex::Schema>(
///   tx: radex::unsync::Txn<'a, S>,
/// ) -> radex::unsync::Txn<'static, S> {
///   tx
/// }
/// ```
pub struct Txn<'a, S: Schema> {
  shared: &'a Shared<S>,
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

  /// Registers a callback to run in LIFO order strictly after this transaction commits and
  /// publishes its new snapshot.
  ///
  /// If a callback panics, remaining deferred callbacks still execute in LIFO order before
  /// unwinding continues (with `std`, all panics are caught and the first panic is resumed;
  /// on `no_std + alloc`, remaining callbacks drain via a drop guard). If the transaction is
  /// aborted, rejected as [`Stale`], or dropped without committing, deferred callbacks are
  /// discarded without running.
  #[inline]
  pub fn defer(&mut self, f: impl FnOnce() + 'a) {
    self.deferred.push(Box::new(f));
  }

  /// Explicitly aborts the transaction, discarding all staged mutations and deferred callbacks.
  #[inline]
  pub fn abort(self) {
    drop(self);
  }

  /// Attempts to commit and publish the transaction, returning the resulting [`Snapshot`] or
  /// [`Err(Stale)`](Stale) if another transaction committed first.
  ///
  /// An untouched transaction (never mutably dereferenced) is never stale and makes nobody stale:
  /// nothing is published, registered deferred callbacks still run in LIFO order, and the base
  /// snapshot is returned.
  ///
  /// # Panics
  ///
  /// If a panic occurs before publication (for example inside [`Schema::commit`]), nothing is
  /// published and deferred callbacks are discarded without running. If a panic occurs from a
  /// watch notification, a dropped old version, or a deferred callback, it happens after
  /// publication: the new version is already published, remaining deferred callbacks still run in
  /// LIFO order, and the panic propagates.
  pub fn try_commit(self) -> Result<Snapshot<S>, Stale> {
    // Bind `deferred` before `base` and `txn` so any pre-publication return or unwind drops
    // staged `txn` and `base` before `DeferredList` drains uninvoked captures in LIFO order.
    let Txn {
      deferred,
      base,
      shared,
      txn,
      touched,
    } = self;

    if !touched {
      #[cfg(feature = "std")]
      {
        let mut first_panic = None;
        crate::catch_first_panic(&mut first_panic, || drop(txn));
        if let Some(payload) = crate::run_deferred_lifo(deferred.into_vec(), |f| f(), first_panic) {
          std::panic::resume_unwind(payload);
        }
      }
      #[cfg(not(feature = "std"))]
      {
        let deferred_guard = crate::DeferredLifoGuard::new(deferred.into_vec(), |f| f());
        drop(txn);
        deferred_guard.run();
      }
      return Ok(base);
    }

    let base_ver = base.version();
    if shared.number.get() != base_ver {
      return Err(Stale);
    }
    let next_ver = base_ver
      .checked_add(1)
      .expect("unsync transaction generation overflow");

    let next = S::commit(txn);
    if shared.number.get() != base_ver {
      drop(next);
      return Err(Stale);
    }

    let (new, old) = shared.publish(next_ver, next);

    #[cfg(feature = "std")]
    {
      let mut first_panic = None;
      #[cfg(feature = "watch")]
      crate::catch_first_panic(&mut first_panic, || {
        new.state.notify_changes_since(&old.state);
      });
      crate::catch_first_panic(&mut first_panic, || drop(old));
      crate::catch_first_panic(&mut first_panic, || drop(base));
      if let Some(payload) = crate::run_deferred_lifo(deferred.into_vec(), |f| f(), first_panic) {
        std::panic::resume_unwind(payload);
      }
      Ok(Snapshot::from_rc(new))
    }
    #[cfg(not(feature = "std"))]
    {
      // Construct the guard before moving `old` and `base` into the inner block so both old
      // snapshots finish dropping before deferred callbacks drain on unwind.
      let deferred_guard = crate::DeferredLifoGuard::new(deferred.into_vec(), |f| f());
      {
        let (old_state, old_base) = (old, base);
        #[cfg(feature = "watch")]
        new.state.notify_changes_since(&old_state.state);
        drop(old_state);
        drop(old_base);
      }
      deferred_guard.run();
      Ok(Snapshot::from_rc(new))
    }
  }

  /// Commits and publishes the transaction, returning the resulting [`Snapshot`].
  ///
  /// Equivalent to [`try_commit`](Self::try_commit), panicking instead of returning
  /// [`Err(Stale)`](Stale) if another touched transaction already committed since this transaction
  /// began.
  ///
  /// # Panics
  ///
  /// Panics before modifying the database state if this transaction was touched and another
  /// transaction has already committed since it began, or if [`Schema::commit`] panics (in both
  /// cases nothing is published and deferred callbacks are discarded). If a panic occurs from a
  /// watch notification, a dropped old version, or a deferred callback, it happens after
  /// publication: the new version is already published, remaining deferred callbacks still run in
  /// LIFO order, and the panic propagates.
  pub fn commit(self) -> Snapshot<S> {
    self.try_commit().unwrap_or_else(|_| stale_commit())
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

#[cfg(test)]
mod root_tests;
