#![doc = include_str!("../README.md")]
#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

#[cfg(not(any(feature = "std", test)))]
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
pub use iradix::{self, RadixKey};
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

  /// Panics when a derived `Schema::commit` or `TableIndex::commit` is invoked more than once.
  #[cold]
  #[inline(never)]
  pub const fn derived_commit_reentered() -> ! {
    panic!("derived transaction commit cannot be called more than once")
  }

  /// Zero-sized guard placed as the first field of derived transaction structs to open a `std`
  /// panic-collecting drop scope before sibling fields begin dropping.
  #[derive(Default)]
  pub struct DropScopeEnter {
    _private: (),
  }

  impl DropScopeEnter {
    #[inline]
    pub const fn new() -> Self {
      Self { _private: () }
    }
  }

  #[cfg(feature = "std")]
  impl core::ops::Drop for DropScopeEnter {
    #[inline]
    fn drop(&mut self) {
      crate::push_active_drop_scope();
    }
  }

  /// Zero-sized guard placed as the last field of derived transaction structs to close the `std`
  /// panic-collecting drop scope opened by [`DropScopeEnter`] after all sibling fields drop.
  #[derive(Default)]
  pub struct DropScopeExit {
    _private: (),
  }

  impl DropScopeExit {
    #[inline]
    pub const fn new() -> Self {
      Self { _private: () }
    }
  }

  #[cfg(feature = "std")]
  impl core::ops::Drop for DropScopeExit {
    #[inline]
    fn drop(&mut self) {
      crate::exit_active_drop_scope();
    }
  }

  /// Drops staged derive-macro commit outputs one by one with `std` panic isolation so a later
  /// field destructor cannot abort an active unwind or prevent remaining fields from dropping.
  pub struct DropIsolator {
    #[cfg(feature = "std")]
    first_panic: Option<crate::PanicPayload>,
  }

  impl Default for DropIsolator {
    #[inline]
    fn default() -> Self {
      Self::new()
    }
  }

  impl DropIsolator {
    #[inline]
    pub const fn new() -> Self {
      Self {
        #[cfg(feature = "std")]
        first_panic: None,
      }
    }

    #[inline]
    pub fn drop_val<T>(&mut self, val: T) {
      #[cfg(feature = "std")]
      crate::catch_first_panic_scoped(&mut self.first_panic, || drop(val));
      #[cfg(not(feature = "std"))]
      {
        let _ = self;
        drop(val);
      }
    }

    #[inline]
    pub fn finish(self) {
      #[cfg(feature = "std")]
      if let Some(payload) = self.first_panic {
        crate::finish_drop_panic(payload);
      }
    }
  }
}

#[cfg(feature = "std")]
pub(crate) type PanicPayload = std::boxed::Box<dyn core::any::Any + Send>;

#[cfg(feature = "std")]
enum DropScopeFrame {
  Active(Option<PanicPayload>),
  Paused,
}

#[cfg(feature = "std")]
std::thread_local! {
  static DROP_SCOPES: core::cell::RefCell<std::vec::Vec<DropScopeFrame>> =
    const { core::cell::RefCell::new(std::vec::Vec::new()) };
}

/// Safely disposes of a suppressed panic payload, retrying up to a small bound so normal secondary
/// payloads (such as `&'static str`) are freed cleanly without leaking, while a self-reproducing
/// `Drop` panic still terminates without aborting.
#[cfg(feature = "std")]
pub(crate) fn drop_panic_payload(mut payload: PanicPayload) {
  let _pause = DropScopePauseGuard::enter();
  for _ in 0..8 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
      Ok(()) => return,
      Err(drop_panic) => payload = drop_panic,
    }
  }
  core::mem::forget(payload);
}

#[cfg(feature = "std")]
fn record_first_panic(first_panic: &mut Option<PanicPayload>, payload: PanicPayload) {
  if first_panic.is_none() {
    *first_panic = Some(payload);
  } else {
    drop_panic_payload(payload);
  }
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn has_active_drop_scope() -> bool {
  DROP_SCOPES
    .try_with(|scopes| {
      scopes
        .try_borrow()
        .is_ok_and(|s| matches!(s.last(), Some(DropScopeFrame::Active(_))))
    })
    .unwrap_or(false)
}

#[cfg(feature = "std")]
fn push_drop_scope(frame: DropScopeFrame) -> bool {
  DROP_SCOPES
    .try_with(|scopes| {
      if let Ok(mut s) = scopes.try_borrow_mut() {
        s.push(frame);
        true
      } else {
        false
      }
    })
    .unwrap_or(false)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn push_active_drop_scope() {
  let _ = push_drop_scope(DropScopeFrame::Active(None));
}

#[cfg(feature = "std")]
fn pop_active_drop_scope() -> Option<PanicPayload> {
  DROP_SCOPES
    .try_with(|scopes| {
      let mut s = scopes.try_borrow_mut().ok()?;
      if matches!(s.last(), Some(DropScopeFrame::Active(_))) {
        match s.pop() {
          Some(DropScopeFrame::Active(payload)) => payload,
          _ => None,
        }
      } else {
        None
      }
    })
    .unwrap_or(None)
}

#[cfg(feature = "std")]
fn try_defer_to_active_drop_scope(payload: PanicPayload) -> Result<(), PanicPayload> {
  let mut payload = Some(payload);
  let mut dispose = None;
  let handled = DROP_SCOPES
    .try_with(|scopes| {
      if let Ok(mut s) = scopes.try_borrow_mut()
        && let Some(DropScopeFrame::Active(slot)) = s.last_mut()
      {
        if slot.is_none() {
          *slot = payload.take();
        } else {
          dispose = payload.take();
        }
        true
      } else {
        false
      }
    })
    .unwrap_or(false);
  if let Some(extra) = dispose {
    drop_panic_payload(extra);
  }
  if handled {
    Ok(())
  } else {
    Err(payload.expect("unhandled panic payload"))
  }
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn exit_active_drop_scope() {
  if let Some(payload) = pop_active_drop_scope()
    && let Err(payload) = try_defer_to_active_drop_scope(payload)
  {
    if std::thread::panicking() {
      drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

/// Finalizes a panic captured inside a `Drop` implementation: suppresses secondary panics during
/// an active unwind, defers primary panics to an enclosing active drop scope so sibling fields
/// finish dropping without aborting, and otherwise resumes unwinding immediately.
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn finish_drop_panic(payload: PanicPayload) {
  if std::thread::panicking() {
    drop_panic_payload(payload);
    return;
  }
  if let Err(payload) = try_defer_to_active_drop_scope(payload) {
    std::panic::resume_unwind(payload);
  }
}

/// Drops a leaf value inside an isolated, scope-paused `catch_unwind` and finalizes any captured
/// panic via [`finish_drop_panic`].
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn drop_isolated_value<T>(val: T) {
  let mut first_panic = None;
  catch_first_panic(&mut first_panic, || drop(val));
  if let Some(payload) = first_panic {
    finish_drop_panic(payload);
  }
}

#[cfg(feature = "std")]
struct DropScopePauseGuard(bool);

#[cfg(feature = "std")]
impl DropScopePauseGuard {
  #[inline]
  fn enter() -> Self {
    if !has_active_drop_scope() {
      return Self(false);
    }
    Self(push_drop_scope(DropScopeFrame::Paused))
  }
}

#[cfg(feature = "std")]
impl Drop for DropScopePauseGuard {
  #[inline]
  fn drop(&mut self) {
    if self.0 {
      let _ = DROP_SCOPES.try_with(|scopes| {
        if let Ok(mut s) = scopes.try_borrow_mut()
          && matches!(s.last(), Some(DropScopeFrame::Paused))
        {
          s.pop();
        }
      });
    }
  }
}

/// Runs `f` inside `catch_unwind` with any enclosing drop scope paused so arbitrary user code
/// (such as `Row::drop` or deferred callbacks) observes normal standalone panic behavior, storing
/// the first captured panic payload in `first_panic` and safely disposing of any later payload.
#[cfg(feature = "std")]
pub(crate) fn catch_first_panic(first_panic: &mut Option<PanicPayload>, f: impl FnOnce()) {
  let _pause = DropScopePauseGuard::enter();
  if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
    record_first_panic(first_panic, payload);
  }
}

/// Runs `f` inside `catch_unwind` with a fresh active drop scope so nested built-in destructors
/// defer their first panic until all sibling fields (including nested derived `#[radex(skip)]`
/// fields) have finished dropping, preserving the earliest panic payload.
#[cfg(feature = "std")]
pub(crate) fn catch_first_panic_scoped(first_panic: &mut Option<PanicPayload>, f: impl FnOnce()) {
  struct ScopeGuard(bool);

  impl Drop for ScopeGuard {
    fn drop(&mut self) {
      if self.0
        && let Some(payload) = pop_active_drop_scope()
      {
        drop_panic_payload(payload);
      }
    }
  }

  let mut guard = ScopeGuard(push_drop_scope(DropScopeFrame::Active(None)));
  let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
  let deferred = if guard.0 {
    guard.0 = false;
    pop_active_drop_scope()
  } else {
    None
  };
  if let Some(payload) = deferred {
    record_first_panic(first_panic, payload);
  }
  if let Err(payload) = unwind {
    record_first_panic(first_panic, payload);
  }
}

/// Container for transaction-scoped deferred callbacks.
///
/// Under `std`, dropping an uncommitted transaction drains every registered callback capture
/// individually in LIFO order inside `catch_first_panic` so a panicking capture destructor never
/// aborts an active unwind or prevents remaining captures from being destroyed.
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

#[cfg(feature = "std")]
impl<F> Drop for DeferredList<F> {
  fn drop(&mut self) {
    if self.0.is_empty() {
      return;
    }
    let callbacks = core::mem::take(&mut self.0);
    let mut first_panic = None;
    drop_deferred_lifo(callbacks, &mut first_panic);
    if let Some(payload) = first_panic {
      finish_drop_panic(payload);
    }
  }
}

#[cfg(not(feature = "std"))]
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

/// Drops uninvoked deferred callbacks in LIFO order inside `catch_first_panic` so a panicking
/// capture destructor cannot abort pre-publication unwind or prevent remaining captures from
/// dropping.
#[cfg(feature = "std")]
pub(crate) fn drop_deferred_lifo<F>(
  mut deferred: std::vec::Vec<F>,
  first_panic: &mut Option<PanicPayload>,
) {
  while let Some(f) = deferred.pop() {
    catch_first_panic(first_panic, || drop(f));
  }
}

/// Drop guard that drains post-commit deferred callbacks in LIFO order on `no_std + alloc`,
/// ensuring remaining callbacks still execute if post-publication cleanup or an earlier callback
/// unwinds.
#[cfg(not(feature = "std"))]
pub(crate) struct DeferredLifoGuard<F> {
  deferred: std::vec::Vec<F>,
  invoke: fn(F),
}

#[cfg(not(feature = "std"))]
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

#[cfg(not(feature = "std"))]
impl<F> Drop for DeferredLifoGuard<F> {
  fn drop(&mut self) {
    while let Some(f) = self.deferred.pop() {
      (self.invoke)(f);
    }
  }
}
