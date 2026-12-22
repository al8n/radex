#![doc = include_str!("../README.md")]
#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

#[cfg(all(not(feature = "std"), feature = "alloc", not(test)))]
extern crate alloc as std;

#[cfg(any(feature = "std", test))]
extern crate std;

mod bucket;
mod error;
mod index;
mod iter;
mod key;
mod schema;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod sync;
mod table;
pub mod unsync;
#[cfg(feature = "watch")]
mod watch;

pub use bucket::{Bucket, BucketIter};
pub use cheap_clone::{self, CheapClone};
pub use error::{Error, InsertError, MissingKey, UniqueViolation};
pub use index::{
  KeyExtractor, MultiIndex, MultiIndexTxn, MultiKeyExtractor, PrimaryKey, SecondaryIndex,
  SecondaryIndexTxn, TableIndex, UniqueIndex, UniqueIndexTxn,
};
#[cfg(feature = "smol")]
#[cfg_attr(docsrs, doc(cfg(feature = "smol")))]
pub use iradix::SmolRuntime;
#[cfg(feature = "tokio")]
#[cfg_attr(docsrs, doc(cfg(feature = "tokio")))]
pub use iradix::TokioRuntime;
#[cfg(feature = "watch")]
#[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
pub use iradix::sync::{Changed, Watch};
pub use iradix::{self, BorrowedKey, BorrowedKeyIter, RadixKey};
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
pub use iradix::{RuntimeLite, sync::ChangedTimeout};
pub use iter::{BucketedIter, ExactBucketIter, RowIter};
pub use key::{OwnedKey, QueryKey};
#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use radex_derive::{Schema, TableIndex};
pub use schema::{Schema, SchemaTable};
pub use table::{Table, TableTxn};
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
pub use watch::WatchSetChangedTimeout;
#[cfg(feature = "watch")]
#[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
pub use watch::{WatchSet, WatchSetChanged, Watched};

#[doc(hidden)]
#[allow(missing_docs)]
pub mod __private {
  pub use cheap_clone::CheapClone;
  pub use core::{self, clone::Clone};
  pub use iradix::RadixKey;

  pub use crate::{
    error::Error,
    index::{PrimaryKey, TableIndex},
    schema::{Schema, SchemaTable},
  };

  /// Runs every notification hook in `hooks` against `(current, old)` in order, ensuring a panic
  /// in an earlier hook does not prevent later hooks from running.
  ///
  /// - With `std`: catches each panic with `catch_unwind` and resumes the first panic after all
  ///   hooks finish.
  /// - Without `std` (`no_std + alloc`): drains remaining hooks through a stack `Drop` guard if an
  ///   earlier hook unwinds (following standard Rust single-panic semantics).
  #[cfg(feature = "watch")]
  #[inline]
  pub fn notify_fanout<T: ?Sized>(current: &T, old: &T, hooks: &[fn(&T, &T)]) {
    #[cfg(feature = "std")]
    {
      let mut first_panic = None;
      for &hook in hooks {
        crate::catch_first_panic(&mut first_panic, || hook(current, old));
      }
      if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
      }
    }
    #[cfg(not(feature = "std"))]
    {
      crate::notify_fanout_unwind_guard(current, old, hooks);
    }
  }
}

#[cfg(all(feature = "watch", any(not(feature = "std"), test)))]
pub(crate) fn notify_fanout_unwind_guard<T: ?Sized>(current: &T, old: &T, hooks: &[fn(&T, &T)]) {
  struct RemainingGuard<'a, T: ?Sized> {
    current: &'a T,
    old: &'a T,
    rest: &'a [fn(&T, &T)],
  }

  impl<T: ?Sized> Drop for RemainingGuard<'_, T> {
    fn drop(&mut self) {
      while let Some((&hook, tail)) = self.rest.split_first() {
        self.rest = tail;
        hook(self.current, self.old);
      }
    }
  }

  let mut guard = RemainingGuard {
    current,
    old,
    rest: hooks,
  };
  while let Some((&hook, tail)) = guard.rest.split_first() {
    guard.rest = tail;
    hook(guard.current, guard.old);
  }
}

#[cfg(feature = "std")]
pub(crate) type PanicPayload = std::boxed::Box<dyn core::any::Any + Send>;

/// Runs `f` inside `catch_unwind`, keeping the first captured panic payload in `first_panic`.
#[cfg(feature = "std")]
pub(crate) fn catch_first_panic(first_panic: &mut Option<PanicPayload>, f: impl FnOnce()) {
  if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
    && first_panic.is_none()
  {
    *first_panic = Some(payload);
  }
}

/// Container for transaction-scoped deferred callbacks.
///
/// Dropping an uncommitted transaction discards registered callbacks in LIFO order.
pub(crate) struct DeferredList<F>(std::vec::Vec<F>);

// `DeferredList<F>` exposes no `&self` accessors to its stored callbacks, so holding a shared
// reference across an unwind boundary cannot observe or invoke any captured state.
impl<F> core::panic::RefUnwindSafe for DeferredList<F> {}

impl<F> DeferredList<F> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self(std::vec::Vec::new())
  }

  #[inline]
  pub(crate) fn push(&mut self, f: F) {
    self.0.push(f);
  }

  #[inline]
  pub(crate) fn into_vec(mut self) -> std::vec::Vec<F> {
    core::mem::take(&mut self.0)
  }
}

impl<F> Drop for DeferredList<F> {
  fn drop(&mut self) {
    if !self.0.is_empty() {
      DeferredLifoGuard::new(core::mem::take(&mut self.0), core::mem::drop).run();
    }
  }
}

/// Executes post-commit deferred callbacks in LIFO order, returning the first captured panic
/// payload (if any) after all remaining callbacks have had a chance to run.
#[cfg(feature = "std")]
pub(crate) fn run_deferred_lifo<F>(
  mut deferred: std::vec::Vec<F>,
  invoke: fn(F),
  mut first_panic: Option<PanicPayload>,
) -> Option<PanicPayload> {
  while let Some(f) = deferred.pop() {
    catch_first_panic(&mut first_panic, || invoke(f));
  }
  first_panic
}

/// Drop guard that drains deferred callbacks in LIFO order, ensuring remaining items still run
/// or drop in LIFO order if an earlier item unwinds.
pub(crate) struct DeferredLifoGuard<F> {
  deferred: std::vec::Vec<F>,
  invoke: fn(F),
}

impl<F> DeferredLifoGuard<F> {
  #[inline]
  pub(crate) const fn new(deferred: std::vec::Vec<F>, invoke: fn(F)) -> Self {
    Self { deferred, invoke }
  }

  #[inline]
  pub(crate) fn run(mut self) {
    while let Some(f) = self.deferred.pop() {
      (self.invoke)(f);
    }
  }
}

impl<F> Drop for DeferredLifoGuard<F> {
  fn drop(&mut self) {
    while let Some(f) = self.deferred.pop() {
      (self.invoke)(f);
    }
  }
}

#[cfg(all(test, feature = "watch"))]
mod notify_fanout_tests {
  use core::cell::RefCell;

  use crate::notify_fanout_unwind_guard;

  #[test]
  fn notify_fanout_unwind_guard_runs_remaining_hooks_in_order_on_panic() {
    type Log = RefCell<std::vec::Vec<u8>>;

    let log = Log::new(std::vec::Vec::new());
    let old = Log::new(std::vec::Vec::new());
    let hooks: &[fn(&Log, &Log)] = &[
      |cur, _| {
        cur.borrow_mut().push(0);
        panic!("first-hook-boom");
      },
      |cur, _| cur.borrow_mut().push(1),
      |cur, _| cur.borrow_mut().push(2),
    ];

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      notify_fanout_unwind_guard(&log, &old, hooks);
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"first-hook-boom")
    );
    assert_eq!(*log.borrow(), std::vec![0, 1, 2]);

    // Empty hook list is a clean no-op.
    notify_fanout_unwind_guard(&log, &old, &[]);
  }
}
