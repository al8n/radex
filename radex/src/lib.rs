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

    #[inline]
    pub fn disarm(self) {
      #[cfg(feature = "std")]
      core::mem::forget(self);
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

    #[inline]
    pub fn disarm(self) {
      #[cfg(feature = "std")]
      core::mem::forget(self);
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
      if !core::mem::needs_drop::<T>() {
        return;
      }
      #[cfg(feature = "std")]
      crate::catch_first_panic_scoped(&mut self.first_panic, || drop(val));
      #[cfg(not(feature = "std"))]
      {
        let _ = self;
        drop(val);
      }
    }

    #[inline]
    pub fn drop_val_with<T>(&mut self, val: T, drop_fn: fn(T)) {
      if !core::mem::needs_drop::<T>() {
        return;
      }
      #[cfg(feature = "std")]
      crate::catch_first_panic_scoped(&mut self.first_panic, || drop_fn(val));
      #[cfg(not(feature = "std"))]
      {
        let _ = self;
        drop_fn(val);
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
  Active {
    first_panic: Option<PanicPayload>,
    /// True when this collector belongs to an explicit operation (`Txn::abort`, `Txn::commit`,
    /// `TableTxn::commit`) entered while an unrelated outer unwind (`thread::panicking() == true`)
    /// was already active, or was nested inside such a collector.
    collect_while_panicking: bool,
  },
  Paused,
}

#[cfg(feature = "std")]
std::thread_local! {
  static DROP_SCOPES: core::cell::RefCell<std::vec::Vec<DropScopeFrame>> =
    const { core::cell::RefCell::new(std::vec::Vec::new()) };
  // Destructor-free (`!needs_drop`) per-thread identifier and active flag used only if
  // `DROP_SCOPES` has already been destroyed during thread exit.
  static THREAD_SCOPE_ID: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
  static THREAD_FALLBACK_ACTIVE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(feature = "std")]
struct FallbackDropScopes {
  next_id: u64,
  entries: std::vec::Vec<(u64, std::vec::Vec<DropScopeFrame>)>,
}

#[cfg(feature = "std")]
static FALLBACK_DROP_SCOPES: std::sync::Mutex<FallbackDropScopes> =
  std::sync::Mutex::new(FallbackDropScopes {
    next_id: 1,
    entries: std::vec::Vec::new(),
  });

#[cfg(feature = "std")]
fn with_drop_scopes<R>(
  create_if_missing: bool,
  f: impl FnOnce(&mut std::vec::Vec<DropScopeFrame>) -> R,
) -> Option<R> {
  let mut f = Some(f);
  if let Ok(res) = DROP_SCOPES.try_with(|scopes| {
    let mut s = scopes.try_borrow_mut().ok()?;
    Some(f.take().expect("drop scope callback")(&mut s))
  }) {
    return res;
  }
  // `DROP_SCOPES` was already destroyed during thread exit; fall back to a destructor-free
  // per-thread slot in `FALLBACK_DROP_SCOPES` and drop the backing `Vec` outside the lock once
  // the final frame is popped.
  if !create_if_missing && !THREAD_FALLBACK_ACTIVE.with(core::cell::Cell::get) {
    return None;
  }
  let mut tid = THREAD_SCOPE_ID.with(core::cell::Cell::get);
  let mut released = None;
  let out = {
    let mut guard = FALLBACK_DROP_SCOPES
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner);
    if tid == 0 {
      tid = guard.next_id;
      guard.next_id = guard.next_id.wrapping_add(1);
      if guard.next_id == 0 {
        guard.next_id = 1;
      }
      THREAD_SCOPE_ID.with(|cell| cell.set(tid));
    }
    if let Some(pos) = guard.entries.iter().position(|(id, _)| *id == tid) {
      let res = f.take().expect("drop scope callback")(&mut guard.entries[pos].1);
      if guard.entries[pos].1.is_empty() {
        released = Some(guard.entries.swap_remove(pos).1);
        THREAD_FALLBACK_ACTIVE.with(|active| active.set(false));
      }
      Some(res)
    } else if create_if_missing {
      let mut vec = std::vec::Vec::new();
      let res = f.take().expect("drop scope callback")(&mut vec);
      if !vec.is_empty() {
        guard.entries.push((tid, vec));
        THREAD_FALLBACK_ACTIVE.with(|active| active.set(true));
      } else {
        released = Some(vec);
      }
      Some(res)
    } else {
      None
    }
  };
  drop(released);
  out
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
  if let Ok(active) = DROP_SCOPES.try_with(|scopes| {
    scopes
      .try_borrow()
      .is_ok_and(|s| matches!(s.last(), Some(DropScopeFrame::Active { .. })))
  }) {
    return active;
  }
  with_drop_scopes(false, |s| {
    matches!(s.last(), Some(DropScopeFrame::Active { .. }))
  })
  .unwrap_or(false)
}

#[cfg(feature = "std")]
#[inline]
fn has_explicit_drop_scope() -> bool {
  if let Ok(active) = DROP_SCOPES.try_with(|scopes| {
    scopes.try_borrow().is_ok_and(|s| {
      matches!(
        s.last(),
        Some(DropScopeFrame::Active {
          collect_while_panicking: true,
          ..
        })
      )
    })
  }) {
    return active;
  }
  with_drop_scopes(false, |s| {
    matches!(
      s.last(),
      Some(DropScopeFrame::Active {
        collect_while_panicking: true,
        ..
      })
    )
  })
  .unwrap_or(false)
}

#[cfg(feature = "std")]
fn push_drop_scope(frame: DropScopeFrame) -> bool {
  with_drop_scopes(true, |s| {
    s.push(frame);
    true
  })
  .unwrap_or(false)
}

#[cfg(feature = "std")]
fn push_active_frame(explicit: bool) -> bool {
  with_drop_scopes(true, |s| {
    let collect_while_panicking = if explicit {
      std::thread::panicking()
    } else {
      matches!(
        s.last(),
        Some(DropScopeFrame::Active {
          collect_while_panicking: true,
          ..
        })
      )
    };
    s.push(DropScopeFrame::Active {
      first_panic: None,
      collect_while_panicking,
    });
    true
  })
  .unwrap_or(false)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn push_active_drop_scope() {
  let _ = push_active_frame(false);
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn pop_paused_drop_scope() {
  let _ = with_drop_scopes(false, |s| {
    if matches!(s.last(), Some(DropScopeFrame::Paused)) {
      s.pop();
    }
  });
}

#[cfg(feature = "std")]
fn pop_active_drop_scope() -> Option<PanicPayload> {
  with_drop_scopes(false, |s| {
    if matches!(s.last(), Some(DropScopeFrame::Active { .. })) {
      match s.pop() {
        Some(DropScopeFrame::Active { first_panic, .. }) => first_panic,
        _ => None,
      }
    } else {
      None
    }
  })
  .flatten()
}

#[cfg(feature = "std")]
fn try_defer_to_active_drop_scope(
  payload: PanicPayload,
  propagate_from_child_scope: bool,
) -> Result<(), PanicPayload> {
  let mut payload = Some(payload);
  let mut dispose = None;
  let handled = with_drop_scopes(false, |s| {
    if let Some(DropScopeFrame::Active {
      first_panic: slot,
      collect_while_panicking,
    }) = s.last_mut()
    {
      if !propagate_from_child_scope && std::thread::panicking() && !*collect_while_panicking {
        return false;
      }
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
    && let Err(payload) = try_defer_to_active_drop_scope(payload, true)
  {
    if std::thread::panicking() {
      drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

/// Finalizes a panic captured inside a `Drop` implementation: defers into an enclosing active drop
/// scope (including an explicit operation's collector entered during an existing unwind),
/// suppresses secondary panics during an active unwind without such a collector, and otherwise
/// resumes unwinding immediately.
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn finish_drop_panic(payload: PanicPayload) {
  if let Err(payload) = try_defer_to_active_drop_scope(payload, false) {
    if std::thread::panicking() {
      drop_panic_payload(payload);
    } else {
      std::panic::resume_unwind(payload);
    }
  }
}

/// Drops a leaf value inside an isolated `catch_unwind` and finalizes any captured panic via
/// [`finish_drop_panic`].
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
pub(crate) fn drop_isolated_value<T>(val: T) {
  let mut first_panic = None;
  catch_first_panic_leaf(&mut first_panic, || drop(val));
  if let Some(payload) = first_panic {
    finish_drop_panic(payload);
  }
}

#[cfg(feature = "std")]
pub(crate) struct DropScopePauseGuard(bool);

#[cfg(feature = "std")]
impl DropScopePauseGuard {
  #[inline]
  pub(crate) fn enter() -> Self {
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
      pop_paused_drop_scope();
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

/// Drops a leaf value (such as a `Row`, primary/index trie, or bucket) inside `catch_unwind`.
///
/// Under normal execution or implicit `Drop`, pauses any enclosing drop scope so arbitrary user
/// destructors observe normal standalone panic behavior. When running inside an explicit
/// operation entered during an existing outer unwind (`collect_while_panicking == true`), opens a
/// separate local collector so a nested `radex` handle stored inside the leaf (for example,
/// `Table<Table<Row, _>, _>`) merges its panic into `first_panic` rather than being discarded.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn catch_first_panic_leaf_mode(
  first_panic: &mut Option<PanicPayload>,
  explicit: bool,
  f: impl FnOnce(),
) {
  if (explicit && std::thread::panicking()) || has_explicit_drop_scope() {
    catch_first_panic_scoped_mode(first_panic, explicit, f);
  } else {
    catch_first_panic(first_panic, f);
  }
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn catch_first_panic_leaf(first_panic: &mut Option<PanicPayload>, f: impl FnOnce()) {
  catch_first_panic_leaf_mode(first_panic, false, f);
}

/// Runs `f` inside `catch_unwind` with a fresh active drop scope so nested built-in destructors
/// defer their first panic until all sibling fields (including nested derived `#[radex(skip)]`
/// fields) have finished dropping, preserving the earliest panic payload.
///
/// When `explicit` is `true`, this scope belongs to an explicit operation (`Txn::abort`,
/// `Txn::commit`, or `TableTxn::commit`), so inner `Drop` panics are still collected even if the
/// operation was entered while an unrelated outer unwind (`thread::panicking() == true`) was
/// already in progress.
#[cfg(feature = "std")]
pub(crate) fn catch_first_panic_scoped_mode(
  first_panic: &mut Option<PanicPayload>,
  explicit: bool,
  f: impl FnOnce(),
) {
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

  let mut guard = ScopeGuard(push_active_frame(explicit));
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

#[cfg(feature = "std")]
#[inline]
pub(crate) fn catch_first_panic_scoped(first_panic: &mut Option<PanicPayload>, f: impl FnOnce()) {
  catch_first_panic_scoped_mode(first_panic, false, f);
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn catch_first_panic_scoped_explicit(
  first_panic: &mut Option<PanicPayload>,
  f: impl FnOnce(),
) {
  catch_first_panic_scoped_mode(first_panic, true, f);
}

/// Owns a materialized key-component `Vec<C>` with normal-path drop propagation and unwind-time
/// isolation so a secondary component destructor panic cannot abort an active unwind.
pub(crate) struct KeyBufGuard<C> {
  buf: Option<std::vec::Vec<C>>,
}

impl<C> KeyBufGuard<C> {
  #[inline]
  pub(crate) const fn new() -> Self {
    Self {
      buf: Some(std::vec::Vec::new()),
    }
  }

  #[inline]
  pub(crate) fn as_slice(&self) -> &[C] {
    self.buf.as_deref().expect("active key buffer")
  }

  #[inline]
  pub(crate) fn clear(&mut self) {
    self.truncate(0);
  }

  #[inline]
  pub(crate) fn truncate(&mut self, len: usize) {
    let buf = self.buf.as_mut().expect("active key buffer");
    if !core::mem::needs_drop::<C>() {
      buf.truncate(len);
      return;
    }
    #[cfg(feature = "std")]
    {
      if len >= buf.len() {
        return;
      }
      buf[len..].reverse();
      let mut first_panic = None;
      while buf.len() > len {
        let elem = buf.pop().expect("len > target");
        catch_first_panic(&mut first_panic, || drop(elem));
      }
      if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
      }
    }
    #[cfg(not(feature = "std"))]
    {
      buf.truncate(len);
    }
  }

  #[inline]
  pub(crate) fn extend<I: IntoIterator<Item = C>>(&mut self, iter: I) {
    let buf = self.buf.as_mut().expect("active key buffer");
    if !core::mem::needs_drop::<C>() {
      buf.extend(iter);
      return;
    }
    let iter = iter.into_iter();
    buf.reserve(iter.size_hint().0);
    for item in iter {
      buf.push(item);
    }
  }

  #[inline]
  pub(crate) fn extend_from_slice(&mut self, other: &[C])
  where
    C: Clone,
  {
    let buf = self.buf.as_mut().expect("active key buffer");
    if !core::mem::needs_drop::<C>() {
      buf.extend_from_slice(other);
      return;
    }
    buf.reserve(other.len());
    for item in other {
      buf.push(item.clone());
    }
  }

  /// Drops the buffer explicitly on the normal path (strictly before clearing `invalidated` or
  /// returning rows), letting any destructor panic propagate directly without aborting on
  /// multiple panicking components.
  #[inline]
  pub(crate) fn drop_now(mut self) {
    if !core::mem::needs_drop::<C>() {
      let _ = self.buf.take();
      return;
    }
    #[cfg(feature = "std")]
    {
      if let Some(mut buf) = self.buf.take() {
        if buf.is_empty() {
          return;
        }
        buf.reverse();
        let mut first_panic = None;
        while let Some(elem) = buf.pop() {
          catch_first_panic(&mut first_panic, || drop(elem));
        }
        if let Some(payload) = first_panic {
          std::panic::resume_unwind(payload);
        }
      }
    }
    #[cfg(not(feature = "std"))]
    {
      let _ = self.buf.take();
    }
  }
}

impl<C> core::ops::Deref for KeyBufGuard<C> {
  type Target = [C];

  #[inline]
  fn deref(&self) -> &Self::Target {
    self.as_slice()
  }
}

#[cfg(feature = "std")]
impl<C> Drop for KeyBufGuard<C> {
  #[inline]
  fn drop(&mut self) {
    if !core::mem::needs_drop::<C>() {
      return;
    }
    if let Some(mut buf) = self.buf.take() {
      if buf.is_empty() {
        return;
      }
      buf.reverse();
      if std::thread::panicking() {
        while let Some(elem) = buf.pop() {
          let mut suppressed = None;
          catch_first_panic(&mut suppressed, || drop(elem));
          if let Some(payload) = suppressed {
            drop_panic_payload(payload);
          }
        }
      } else {
        let mut first_panic = None;
        while let Some(elem) = buf.pop() {
          catch_first_panic(&mut first_panic, || drop(elem));
        }
        if let Some(payload) = first_panic {
          finish_drop_panic(payload);
        }
      }
    }
  }
}

/// Container for transaction-scoped deferred callbacks.
///
/// Under `std`, dropping an uncommitted transaction drains every registered callback capture
/// individually in LIFO order inside a scoped panic collector so a panicking capture destructor
/// (including captured snapshots or tables) never aborts an active unwind or prevents remaining
/// captures from being destroyed.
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
    drop_deferred_lifo(callbacks, &mut first_panic, false);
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

/// Drops uninvoked deferred callbacks in LIFO order inside a scoped panic collector so a panicking
/// capture destructor (including captured snapshots, tables, or transactions) cannot abort
/// teardown or prevent remaining captures from dropping.
#[cfg(feature = "std")]
pub(crate) fn drop_deferred_lifo<F>(
  mut deferred: std::vec::Vec<F>,
  first_panic: &mut Option<PanicPayload>,
  explicit: bool,
) {
  while let Some(f) = deferred.pop() {
    catch_first_panic_scoped_mode(first_panic, explicit, || drop(f));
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
