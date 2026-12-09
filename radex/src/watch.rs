#[cfg(any(feature = "std", feature = "future"))]
use core::time::Duration;
use core::{
  future::Future,
  pin::Pin,
  task::{Context, Poll},
};
#[cfg(feature = "future")]
use std::boxed::Box;
use std::{vec, vec::Vec};

#[cfg(feature = "future")]
use iradix::RuntimeLite;
use iradix::sync::{Changed, Watch};

/// Pairs a snapshot query result `T` with the [`Watch`] armed against the same immutable snapshot.
///
/// Returned by [`Table::get_watch`](crate::Table::get_watch),
/// [`UniqueIndex::get_watch`](crate::UniqueIndex::get_watch),
/// [`SecondaryIndex::iter_exact_watch`](crate::SecondaryIndex::iter_exact_watch), and related
/// `*_watch` query methods.
#[must_use = "contains a Watch handle and query result"]
pub struct Watched<T> {
  value: T,
  watch: Watch,
}

impl<T> Watched<T> {
  /// Creates a new `Watched` pairing `value` with `watch`.
  #[inline]
  pub const fn new(value: T, watch: Watch) -> Self {
    Self { value, watch }
  }

  /// Borrows the query result.
  #[inline]
  pub const fn value(&self) -> &T {
    &self.value
  }

  /// Mutably borrows the query result.
  #[inline]
  pub const fn value_mut(&mut self) -> &mut T {
    &mut self.value
  }

  /// Borrows the armed [`Watch`].
  #[inline]
  pub const fn watch(&self) -> &Watch {
    &self.watch
  }

  /// Consumes `self` and returns the query result, discarding the [`Watch`].
  #[inline]
  pub fn into_value(self) -> T {
    self.value
  }

  /// Consumes `self` and returns the armed [`Watch`], discarding the query result.
  #[inline]
  pub fn into_watch(self) -> Watch {
    self.watch
  }

  /// Consumes `self` and returns `(value, watch)`.
  #[inline]
  pub fn into_parts(self) -> (T, Watch) {
    (self.value, self.watch)
  }

  /// Transforms the query result while keeping the armed [`Watch`] intact.
  #[inline]
  pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Watched<U> {
    Watched {
      value: f(self.value),
      watch: self.watch,
    }
  }

  /// Registers the armed [`Watch`] into `set` and returns the query result.
  #[inline]
  pub fn track_in(self, set: &mut WatchSet) -> T {
    set.push(self.watch);
    self.value
  }
}

/// A composable set of [`Watch`] handles that resolves as soon as **any** watched key, prefix,
/// index, or table changes in a published snapshot.
///
/// Inspired by HashiCorp `go-memdb`'s `WatchSet`, this lets a caller read across multiple tables
/// and indexes from one snapshot, collect all their watches with [`push`](Self::push) or
/// [`track`](Self::track), and wait once—blocking (`std`), async on any executor (`no_std +
/// alloc`), or async with timeout (`future`).
#[derive(Default)]
pub struct WatchSet {
  watches: Vec<Watch>,
}

impl WatchSet {
  /// Creates an empty watch set.
  #[inline]
  pub const fn new() -> Self {
    Self {
      watches: Vec::new(),
    }
  }

  /// Creates an empty watch set pre-allocated for `capacity` watches.
  #[inline]
  pub fn with_capacity(capacity: usize) -> Self {
    Self {
      watches: Vec::with_capacity(capacity),
    }
  }

  /// Returns the number of watches currently tracked in this set.
  #[inline]
  pub const fn len(&self) -> usize {
    self.watches.len()
  }

  /// Returns `true` if no watches have been added to this set.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.watches.is_empty()
  }

  /// Adds a [`Watch`] to this set.
  #[inline]
  pub fn push(&mut self, watch: Watch) {
    self.watches.push(watch);
  }

  /// Records the [`Watch`] from a [`Watched`] query result and returns its value.
  #[inline]
  pub fn track<T>(&mut self, watched: Watched<T>) -> T {
    self.watches.push(watched.watch);
    watched.value
  }

  /// Converts this set into a runtime-agnostic [`WatchSetChanged`] future that resolves when any
  /// tracked watch fires (immediately if one already has).
  ///
  /// An empty set never resolves (`Poll::Pending`).
  #[inline]
  #[must_use = "futures do nothing unless awaited"]
  pub fn changed(self) -> WatchSetChanged {
    WatchSetChanged {
      watches: self.watches.into_iter().map(Watch::changed).collect(),
    }
  }

  /// Like [`changed`](Self::changed), but gives up after `timeout` using the chosen
  /// [`RuntimeLite`] backend `R` (e.g. `TokioRuntime` or `SmolRuntime`).
  #[cfg(feature = "future")]
  #[cfg_attr(docsrs, doc(cfg(feature = "future")))]
  #[inline]
  #[must_use = "futures do nothing unless awaited"]
  pub fn changed_timeout<R>(self, timeout: Duration) -> WatchSetChangedTimeout<R>
  where
    R: RuntimeLite,
  {
    WatchSetChangedTimeout {
      changed: Some(self.changed()),
      timeout,
      armed: None,
    }
  }

  /// Blocks the current thread until any tracked watch fires (returns immediately if one already
  /// has, or if the set is empty).
  #[cfg(feature = "std")]
  #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
  pub fn block_wait(mut self) {
    if self.watches.is_empty() {
      return;
    }
    if self.watches.len() == 1 {
      if let Some(watch) = self.watches.pop() {
        watch.block_wait();
      }
      return;
    }

    let mut fut = self.changed();
    let waker = thread_waker();
    let mut cx = Context::from_waker(&waker);
    while Pin::new(&mut fut).poll(&mut cx).is_pending() {
      std::thread::park();
    }
  }

  /// Blocks the current thread until any tracked watch fires or `timeout` elapses.
  ///
  /// Returns `true` if a watch fired (or already had), or `false` on timeout (including when the
  /// set is empty).
  #[cfg(feature = "std")]
  #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
  pub fn block_wait_timeout(mut self, timeout: Duration) -> bool {
    if self.watches.is_empty() {
      if !timeout.is_zero() {
        std::thread::sleep(timeout);
      }
      return false;
    }
    if self.watches.len() == 1
      && let Some(watch) = self.watches.pop()
    {
      return watch.block_wait_timeout(timeout);
    }

    let mut fut = self.changed();
    let waker = thread_waker();
    let mut cx = Context::from_waker(&waker);
    let deadline = std::time::Instant::now().checked_add(timeout);
    loop {
      if Pin::new(&mut fut).poll(&mut cx).is_ready() {
        return true;
      }
      match deadline {
        Some(dl) => {
          let Some(rem) = dl.checked_duration_since(std::time::Instant::now()) else {
            return false;
          };
          if rem.is_zero() {
            return false;
          }
          std::thread::park_timeout(rem);
        }
        None => std::thread::park(),
      }
    }
  }
}

impl From<Watch> for WatchSet {
  #[inline]
  fn from(watch: Watch) -> Self {
    Self {
      watches: vec![watch],
    }
  }
}

impl Extend<Watch> for WatchSet {
  #[inline]
  fn extend<T: IntoIterator<Item = Watch>>(&mut self, iter: T) {
    self.watches.extend(iter);
  }
}

impl FromIterator<Watch> for WatchSet {
  #[inline]
  fn from_iter<T: IntoIterator<Item = Watch>>(iter: T) -> Self {
    Self {
      watches: iter.into_iter().collect(),
    }
  }
}

/// Future returned by [`WatchSet::changed`].
///
/// Resolves to `()` as soon as any [`Watch`] in the set observes a published change.
#[must_use = "futures do nothing unless awaited"]
pub struct WatchSetChanged {
  watches: Vec<Changed>,
}

impl Future for WatchSetChanged {
  type Output = ();

  fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
    let this = self.get_mut();
    for watch in &mut this.watches {
      if Pin::new(watch).poll(cx).is_ready() {
        return Poll::Ready(());
      }
    }
    Poll::Pending
  }
}

/// Future returned by [`WatchSet::changed_timeout`].
///
/// Resolves to `Ok(())` when any tracked watch fires in time, or `Err(Elapsed)` once `timeout`
/// elapses.
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
#[must_use = "futures do nothing unless awaited"]
pub struct WatchSetChangedTimeout<R: RuntimeLite> {
  changed: Option<WatchSetChanged>,
  timeout: Duration,
  armed: Option<Pin<Box<R::Timeout<WatchSetChanged>>>>,
}

#[cfg(feature = "future")]
impl<R: RuntimeLite> Future for WatchSetChangedTimeout<R> {
  type Output = <R::Timeout<WatchSetChanged> as Future>::Output;

  fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
    let this = self.get_mut();
    if let Some(armed) = this.armed.as_mut() {
      return armed.as_mut().poll(cx);
    }
    let changed = this
      .changed
      .take()
      .expect("changed is Some until the timeout is armed on first poll");
    this
      .armed
      .insert(Box::pin(R::timeout(this.timeout, changed)))
      .as_mut()
      .poll(cx)
  }
}

#[cfg(feature = "std")]
fn thread_waker() -> core::task::Waker {
  use std::{
    sync::Arc,
    task::Wake,
    thread::{self, Thread},
  };

  struct ThreadWaker(Thread);

  impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
      self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
      self.0.unpark();
    }
  }

  core::task::Waker::from(Arc::new(ThreadWaker(thread::current())))
}
