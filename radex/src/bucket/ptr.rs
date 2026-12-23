//! Strong-only shared ownership with a caller-chosen allocator.
//!
//! `BucketArc` (atomic count) and `BucketRc` (non-atomic count) replace `Arc` and `Rc` in bucket
//! storage. The allocation holds its allocator, so a link stays one word even when the allocator
//! carries state. There are no weak links: a count of one proves the caller holds the only owner.

use core::{
  alloc::{Allocator, Layout},
  cell::Cell,
  marker::PhantomData,
  mem::ManuallyDrop,
  ops::Deref,
  panic::{RefUnwindSafe, UnwindSafe},
  ptr::{self, NonNull},
  sync::atomic::{AtomicUsize, Ordering},
};
use std::alloc::{Global, handle_alloc_error};

use cheap_clone::CheapClone;

/// Largest strong count a clone may produce.
const MAX_STRONG: usize = isize::MAX as usize;

struct ArcInner<T, A> {
  strong: AtomicUsize,
  alloc: A,
  data: T,
}

/// Atomically reference-counted owner of a `T` allocated in `A`.
#[repr(transparent)]
pub(crate) struct BucketArc<T, A: Allocator = Global> {
  ptr: NonNull<ArcInner<T, A>>,
  phantom: PhantomData<ArcInner<T, A>>,
}

// SAFETY: The count is atomic. Any owner may read `T` and `A` through a shared borrow, and the
// last owner, on whatever thread it lives, drops `T` and moves `A` out to free the block.
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Send for BucketArc<T, A> {}
// SAFETY: A shared borrow permits reading `T` and `A` and cloning an owner, which may then be
// sent; that requires the same bounds as `Send`.
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Sync for BucketArc<T, A> {}

struct RcInner<T, A> {
  strong: Cell<usize>,
  alloc: A,
  data: T,
}

/// Non-atomically reference-counted owner of a `T` allocated in `A`.
///
/// Neither `Send` nor `Sync`: the `NonNull` link opts out of both.
#[repr(transparent)]
pub(crate) struct BucketRc<T, A: Allocator = Global> {
  ptr: NonNull<RcInner<T, A>>,
  phantom: PhantomData<RcInner<T, A>>,
}

// The count is the only state mutated through a shared owner, and a panic cannot leave it torn.
// Match `Arc<T, A>` and `Rc<T, A>`: shared owners expose `&T` and `&A`, and the last owner drops
// `A` by value.
impl<T: RefUnwindSafe, A: Allocator + UnwindSafe + RefUnwindSafe> UnwindSafe for BucketArc<T, A> {}
impl<T: RefUnwindSafe, A: Allocator + RefUnwindSafe> RefUnwindSafe for BucketArc<T, A> {}
impl<T: RefUnwindSafe, A: Allocator + UnwindSafe + RefUnwindSafe> UnwindSafe for BucketRc<T, A> {}
impl<T: RefUnwindSafe, A: Allocator + RefUnwindSafe> RefUnwindSafe for BucketRc<T, A> {}

// A panic cannot unwind across this ABI, so this aborts even in alloc-only builds.
#[cold]
extern "C" fn abort_refcount_overflow() -> ! {
  panic!("reference count overflow");
}

trait InnerBlock: Sized {
  /// # Safety
  /// The caller must own the live block exclusively. Its data must already have been dropped
  /// (possibly by unwinding) or moved out, and its allocator must still be in place.
  unsafe fn deallocate_block(ptr: NonNull<Self>);
}

#[repr(transparent)]
struct DeallocGuard<I: InnerBlock> {
  ptr: NonNull<I>,
}

impl<I: InnerBlock> Drop for DeallocGuard<I> {
  fn drop(&mut self) {
    // SAFETY: Only the last owner installs this guard, after which nothing else touches the
    // block. Data drop has exited, on return or unwind, and left the allocator in place.
    unsafe { I::deallocate_block(self.ptr) }
  }
}

macro_rules! impl_bucket_ptr {
  ($owner:ident, $inner:ident, $counter:ty) => {
    impl<T, A: Allocator> InnerBlock for $inner<T, A> {
      // Keep the by-value allocator out of recursive drop frames.
      #[inline(never)]
      unsafe fn deallocate_block(ptr: NonNull<Self>) {
        // SAFETY: The caller owns the block exclusively with its allocator in place. Move the
        // allocator out exactly once, so it stays alive while it frees the block it allocated
        // with this same layout. The block is not touched afterwards.
        unsafe {
          let alloc = ptr::read(&raw const (*ptr.as_ptr()).alloc);
          alloc.deallocate(ptr.cast(), Layout::new::<Self>());
        }
      }
    }

    #[cfg(test)]
    impl<T> $owner<T, Global> {
      /// Allocates `value` in the global allocator.
      #[inline]
      pub(crate) fn new(value: T) -> Self {
        Self::new_in(value, Global)
      }
    }

    impl<T, A: Allocator> $owner<T, A> {
      /// Allocates `value` in `alloc`, which the block keeps for its own deallocation.
      #[inline]
      pub(crate) fn new_in(value: T, alloc: A) -> Self {
        let layout = Layout::new::<$inner<T, A>>();
        let ptr = alloc
          .allocate(layout)
          .unwrap_or_else(|_| handle_alloc_error(layout))
          .cast::<$inner<T, A>>();
        // SAFETY: The count field makes the layout nonzero, so `ptr` is a fresh, writable block
        // with the size and alignment of the inner type. Every field is initialized before the
        // owner is created.
        unsafe {
          ptr.as_ptr().write($inner {
            strong: <$counter>::new(1),
            alloc,
            data: value,
          });
        }
        Self {
          ptr,
          phantom: PhantomData,
        }
      }

      /// Returns the allocator that owns this block.
      #[inline]
      pub(crate) fn allocator(this: &Self) -> &A {
        // SAFETY: A live owner keeps the block and its allocator alive. The allocator is moved
        // out only by the last owner while it frees the block, which cannot overlap this borrow.
        unsafe { &*(&raw const (*this.ptr.as_ptr()).alloc) }
      }

      #[inline]
      fn strong(&self) -> &$counter {
        // SAFETY: A live owner keeps the count alive. Borrow only this field, so a concurrent
        // borrow of `data` by another owner never overlaps it.
        unsafe { &*(&raw const (*self.ptr.as_ptr()).strong) }
      }

      /// Returns `true` if `a` and `b` own the same block.
      #[cfg(test)]
      #[inline]
      pub(crate) fn ptr_eq(a: &Self, b: &Self) -> bool {
        a.ptr == b.ptr
      }

      /// Returns a mutable borrow of the data if `this` is the only owner.
      #[cfg(test)]
      #[inline]
      pub(crate) fn get_mut(this: &mut Self) -> Option<&mut T> {
        if !Self::is_unique(this) {
          return None;
        }
        // SAFETY: See `unique_data_mut`; uniqueness was just checked.
        Some(unsafe { Self::unique_data_mut(this) })
      }

      /// Moves the data out if `this` is the only owner, freeing the block; otherwise returns
      /// `this` unchanged.
      #[inline]
      pub(crate) fn try_unwrap(this: Self) -> Result<T, Self> {
        if !Self::is_unique(&this) {
          return Err(this);
        }
        let this = ManuallyDrop::new(this);
        let ptr = this.ptr;
        // SAFETY: `this` is the only owner, so no other borrow of the block exists or can be
        // created. The data is read exactly once and `ManuallyDrop` keeps `Drop` from touching
        // the block again.
        let data = unsafe { ptr::read(&raw const (*ptr.as_ptr()).data) };
        // SAFETY: The block is exclusively owned, its data was moved out above, and its
        // allocator is still in place. If deallocation unwinds, `data` is dropped as a local.
        unsafe { <$inner<T, A> as InnerBlock>::deallocate_block(ptr) };
        Ok(data)
      }

      /// Returns a mutable borrow of the data, first replacing `this` with a private clone in
      /// the same allocator if the block is shared.
      #[cfg(test)]
      #[inline]
      pub(crate) fn make_mut(this: &mut Self) -> &mut T
      where
        T: Clone,
        A: Clone,
      {
        Self::make_mut_with(this, |data, _| data.clone())
      }

      /// Like `make_mut`, but builds the private copy with `clone_fn`, which
      /// receives the shared data and the allocator the copy will live in.
      ///
      /// If `clone_fn` panics, `this` is left unchanged.
      #[inline]
      pub(crate) fn make_mut_with(this: &mut Self, clone_fn: impl FnOnce(&T, &A) -> T) -> &mut T
      where
        A: Clone,
      {
        if !Self::is_unique(this) {
          let alloc = Self::allocator(this).clone();
          let copy = clone_fn(&**this, &alloc);
          *this = Self::new_in(copy, alloc);
        }
        // SAFETY: Either the uniqueness check succeeded or `this` now owns a fresh block that
        // nothing else references.
        unsafe { Self::unique_data_mut(this) }
      }

      /// # Safety
      /// `this` must be the only owner of its block (`is_unique` returned `true` for it, or it
      /// was just created by `new_in`).
      #[inline]
      unsafe fn unique_data_mut(this: &mut Self) -> &mut T {
        // SAFETY: There are no weak links, so a sole owner borrowed exclusively cannot be
        // cloned or read by anyone else for the lifetime of the returned borrow. The caller's
        // uniqueness check synchronized with every earlier owner's release.
        unsafe { &mut *(&raw mut (*this.ptr.as_ptr()).data) }
      }

      #[inline(never)]
      fn drop_slow(&mut self) {
        let _guard = DeallocGuard { ptr: self.ptr };
        // SAFETY: The last owner has exclusive access to the data. Drop only that field,
        // leaving the block and its allocator in place for the guard.
        unsafe { ptr::drop_in_place(&raw mut (*self.ptr.as_ptr()).data) }
      }
    }

    impl<T, A: Allocator> Deref for $owner<T, A> {
      type Target = T;

      #[inline]
      fn deref(&self) -> &T {
        // SAFETY: This owner keeps the data alive, and while it is shared nobody can obtain
        // exclusive access to it.
        unsafe { &*(&raw const (*self.ptr.as_ptr()).data) }
      }
    }

    impl<T, A: Allocator> AsRef<T> for $owner<T, A> {
      #[inline]
      fn as_ref(&self) -> &T {
        self
      }
    }

    impl<T, A: Allocator> CheapClone for $owner<T, A> {}
  };
}

impl_bucket_ptr!(BucketArc, ArcInner, AtomicUsize);
impl_bucket_ptr!(BucketRc, RcInner, Cell<usize>);

impl<T, A: Allocator> BucketArc<T, A> {
  /// Returns the current number of owners.
  #[cfg(test)]
  #[inline]
  pub(crate) fn strong_count(this: &Self) -> usize {
    this.strong().load(Ordering::Acquire)
  }

  /// Returns `true` if `this` is the only owner.
  ///
  /// The `Acquire` load synchronizes with the `Release` decrement of every former owner, so a
  /// `true` result orders their accesses before any mutation through `this`.
  #[inline]
  pub(crate) fn is_unique(this: &Self) -> bool {
    this.strong().load(Ordering::Acquire) == 1
  }
}

impl<T, A: Allocator> Clone for BucketArc<T, A> {
  #[inline]
  fn clone(&self) -> Self {
    // An owner exists, so the count is already published; no ordering is needed to add one.
    let old = self.strong().fetch_add(1, Ordering::Relaxed);
    if old >= MAX_STRONG {
      abort_refcount_overflow();
    }
    Self {
      ptr: self.ptr,
      phantom: PhantomData,
    }
  }
}

impl<T, A: Allocator> Drop for BucketArc<T, A> {
  #[inline]
  fn drop(&mut self) {
    let strong = self.strong();
    if strong.fetch_sub(1, Ordering::Release) != 1 {
      return;
    }
    // Synchronize with every earlier owner's release through the same atomic.
    let _ = strong.load(Ordering::Acquire);
    self.drop_slow();
  }
}

impl<T, A: Allocator> BucketRc<T, A> {
  /// Returns the current number of owners.
  #[cfg(test)]
  #[inline]
  pub(crate) fn strong_count(this: &Self) -> usize {
    this.strong().get()
  }

  /// Returns `true` if `this` is the only owner.
  #[inline]
  pub(crate) fn is_unique(this: &Self) -> bool {
    this.strong().get() == 1
  }
}

impl<T, A: Allocator> Clone for BucketRc<T, A> {
  #[inline]
  fn clone(&self) -> Self {
    let count = self.strong().get();
    if count >= MAX_STRONG {
      abort_refcount_overflow();
    }
    self.strong().set(count + 1);
    Self {
      ptr: self.ptr,
      phantom: PhantomData,
    }
  }
}

impl<T, A: Allocator> Drop for BucketRc<T, A> {
  #[inline]
  fn drop(&mut self) {
    let remaining = self.strong().get() - 1;
    self.strong().set(remaining);
    if remaining == 0 {
      self.drop_slow();
    }
  }
}

#[cfg(test)]
mod tests;
