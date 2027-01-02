//! Versioned root storage, per-thread readers, snapshots, and single-writer synchronization.

use core::{fmt, marker::PhantomData, mem, ops::Deref};
use std::sync::Arc;

use cheap_clone::CheapClone;

#[cfg(target_has_atomic = "64")]
use self::prim::AtomicU64;
use self::prim::{AtomicUsize, Mutex, MutexGuard, Ordering, PoisonError, RwLock, TryLockError};

mod prim {
  #[cfg(all(not(all(test, loom)), target_has_atomic = "64"))]
  pub(super) use core::sync::atomic::AtomicU64;
  #[cfg(not(all(test, loom)))]
  pub(super) use core::sync::atomic::{AtomicUsize, Ordering};
  #[cfg(all(test, loom, target_has_atomic = "64"))]
  pub(super) use loom::sync::atomic::AtomicU64;
  #[cfg(all(test, loom))]
  pub(super) use loom::sync::{
    Mutex, MutexGuard, RwLock,
    atomic::{AtomicUsize, Ordering},
  };
  #[cfg(not(all(test, loom)))]
  pub(super) use std::sync::{Mutex, MutexGuard, RwLock};
  pub(super) use std::sync::{PoisonError, TryLockError};

  #[cfg(all(test, loom))]
  macro_rules! thread_local {
    ($(#[$attrs:meta])* $vis:vis static $name:ident: $ty:ty = const { $expr:expr } $(;)?) => {
      loom::thread_local! {
        $(#[$attrs])*
        $vis static $name: $ty = $expr;
      }
    };
    ($($tts:tt)+) => {
      loom::thread_local! { $($tts)+ }
    };
  }

  #[cfg(not(all(test, loom)))]
  macro_rules! thread_local {
    ($($tts:tt)+) => {
      std::thread_local! { $($tts)+ }
    };
  }

  pub(super) use thread_local;
}

/// Cache-line padded wrapper so independent synchronization fields do not share a 128-byte line.
#[repr(align(128))]
struct Padded<T>(T);

/// One immutable published version.
///
/// Aligned to 128 bytes so the version's fields never share a cache line with `Arc`'s counts.
/// All fields are read-only after creation.
#[repr(align(128))]
pub(super) struct Version<S> {
  pub(super) number: u64,
  pub(super) state: S,
}

/// Shared state behind [`Radex`](super::Radex) and [`Reader`].
pub(super) struct Shared<S> {
  #[cfg(target_has_atomic = "64")]
  number: Padded<AtomicU64>,
  current: Padded<RwLock<Arc<Version<S>>>>,
  writer: Padded<Writer>,
  // `std::sync::RwLock<T>` is unconditionally `UnwindSafe + RefUnwindSafe`; preserve `Arc<S>`'s
  // `S: RefUnwindSafe` bound on `Shared<S>`, `Radex<S>`, and `Reader<S>`.
  _marker: PhantomData<Arc<S>>,
}

impl<S> Shared<S> {
  pub(super) fn new(initial: S) -> Self {
    Self {
      #[cfg(target_has_atomic = "64")]
      number: Padded(AtomicU64::new(0)),
      current: Padded(RwLock::new(Arc::new(Version {
        number: 0,
        state: initial,
      }))),
      writer: Padded(Writer::new()),
      _marker: PhantomData,
    }
  }

  /// Returns the newest published version. The read lock is held for one `Arc::clone`.
  pub(super) fn current(&self) -> Arc<Version<S>> {
    Arc::clone(
      &self
        .current
        .0
        .read()
        .unwrap_or_else(PoisonError::into_inner),
    )
  }

  #[inline]
  fn is_newest(&self, number: u64) -> bool {
    // Relaxed load: if a commit happened-before this call, modification-order coherence exposes
    // the updated version number; the version itself is always loaded under the read lock.
    #[cfg(target_has_atomic = "64")]
    {
      self.number.0.load(Ordering::Relaxed) == number
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
      self
        .current
        .0
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .number
        == number
    }
  }

  /// Publishes `state` under `number`, returning `(new, old)`.
  ///
  /// Only the holder of the writer lock may call this, with `number == base.version() + 1`.
  /// The old version is returned so the caller drops it after releasing all locks.
  pub(super) fn publish(&self, number: u64, state: S) -> (Arc<Version<S>>, Arc<Version<S>>) {
    let new = Arc::new(Version { number, state });
    let result = Arc::clone(&new);
    let mut current = self
      .current
      .0
      .write()
      .unwrap_or_else(PoisonError::into_inner);
    let old = mem::replace(&mut *current, new);
    #[cfg(target_has_atomic = "64")]
    self.number.0.store(number, Ordering::Release);
    drop(current);
    (result, old)
  }

  pub(super) fn lock_writer(&self) -> WriteGuard<'_> {
    self.writer.0.lock()
  }

  pub(super) fn try_lock_writer(&self) -> Option<WriteGuard<'_>> {
    self.writer.0.try_lock()
  }
}

/// An owned, reference-counted snapshot of a [`Radex`](super::Radex).
///
/// Returned by [`Radex::snapshot`](super::Radex::snapshot), [`Reader::read`], and
/// [`Txn::commit`](super::Txn::commit). Cloning is `O(1)`. A `Snapshot` is `Send` and `Sync`
/// whenever `S` is `Send + Sync`, so it can be kept for a long time, moved across threads, or
/// held across `.await` points.
///
/// An old version is dropped immediately when its last holder releases it, on that thread and
/// under no lock of this crate.
///
/// ```compile_fail
/// fn contravariant<'a>(
///   s: radex::sync::Snapshot<&'a str>,
/// ) -> radex::sync::Snapshot<&'static str> {
///   s
/// }
/// ```
pub struct Snapshot<S> {
  version: Arc<Version<S>>,
}

impl<S> Snapshot<S> {
  #[inline]
  pub(super) const fn from_arc(version: Arc<Version<S>>) -> Self {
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
      version: Arc::clone(&self.version),
    }
  }
}

impl<S> CheapClone for Snapshot<S> {}

impl<S: fmt::Debug> fmt::Debug for Snapshot<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&**self, f)
  }
}

/// A per-thread reader handle for a [`Radex`](super::Radex).
///
/// An idle `Reader` keeps its last read [`Snapshot`] alive, along with any rows or trie nodes
/// replaced since that version. Call [`release`](Self::release) before parking or sleeping so old
/// versions can be freed promptly.
///
/// A reader waits for nobody while nothing is published, and never for a transaction: on targets
/// with 64-bit atomics, [`read`](Self::read) compares one relaxed atomic load against its own
/// cached version number and returns the cached [`Snapshot`] directly when unchanged.
///
/// ```compile_fail
/// fn covariant<'a>(r: radex::sync::Reader<&'static str>) -> radex::sync::Reader<&'a str> {
///   r
/// }
/// ```
///
/// ```compile_fail
/// fn contravariant<'a>(r: radex::sync::Reader<&'a str>) -> radex::sync::Reader<&'static str> {
///   r
/// }
/// ```
pub struct Reader<S> {
  shared: Arc<Shared<S>>,
  // Cached version number of `held`, kept inline so a quiet read loads only this line and
  // `Shared::number`.
  number: u64,
  held: Option<Snapshot<S>>,
}

impl<S> Reader<S> {
  #[inline]
  pub(super) const fn new(shared: Arc<Shared<S>>) -> Self {
    Self {
      shared,
      number: 0,
      held: None,
    }
  }

  /// Returns a reference to the newest published [`Snapshot`].
  ///
  /// When no newer version has been published since the last call, this returns the cached
  /// snapshot without taking any lock or touching any reference count (on targets with 64-bit
  /// atomics). When a newer version exists, the reader acquires the short read lock to clone it,
  /// unlocks, and then drops the previous cached version outside any lock.
  #[inline]
  pub fn read(&mut self) -> &Snapshot<S> {
    if self.held.is_none() || !self.shared.is_newest(self.number) {
      self.renew();
    }
    self.held.as_ref().expect("renewed above")
  }

  #[cold]
  #[inline(never)]
  fn renew(&mut self) {
    let new = self.shared.current();
    self.number = new.number;
    // The reader is already updated before the old version drops, and no lock is held here.
    drop(self.held.replace(Snapshot::from_arc(new)));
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

prim::thread_local! {
  static ME: u8 = const { 0 };
}

#[inline]
fn me() -> usize {
  ME.with(|me| core::ptr::from_ref(me).addr())
}

struct Writer {
  lock: Mutex<()>,
  // Token (`me()`) of the thread currently holding `lock`, or `0` when unlocked.
  owner: AtomicUsize,
}

pub(super) struct WriteGuard<'a> {
  owner: &'a AtomicUsize,
  _lock: MutexGuard<'a, ()>,
}

impl Drop for WriteGuard<'_> {
  fn drop(&mut self) {
    // Clear the owner token before `_lock` unlocks in field drop order.
    self.owner.store(0, Ordering::Relaxed);
  }
}

impl Writer {
  fn new() -> Self {
    Self {
      lock: Mutex::new(()),
      owner: AtomicUsize::new(0),
    }
  }

  fn hold<'a>(&'a self, lock: MutexGuard<'a, ()>) -> WriteGuard<'a> {
    self.owner.store(me(), Ordering::Relaxed);
    WriteGuard {
      owner: &self.owner,
      _lock: lock,
    }
  }

  fn try_lock(&self) -> Option<WriteGuard<'_>> {
    match self.lock.try_lock() {
      Ok(lock) => Some(self.hold(lock)),
      Err(TryLockError::Poisoned(e)) => Some(self.hold(e.into_inner())),
      Err(TryLockError::WouldBlock) => None,
    }
  }

  fn lock(&self) -> WriteGuard<'_> {
    if let Some(guard) = self.try_lock() {
      return guard;
    }
    // Only a thread itself writes its own token, and it clears the token before unlocking.
    // A relaxed load equal to `me()` therefore proves this thread holds the lock.
    if self.owner.load(Ordering::Relaxed) == me() {
      panic!(
        "this thread already has an open transaction on this database; `write` would wait for itself"
      );
    }
    self.hold(self.lock.lock().unwrap_or_else(PoisonError::into_inner))
  }
}

#[cfg(test)]
mod tests;
