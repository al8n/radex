use core::{
  alloc::{AllocError, Allocator, Layout},
  cell::UnsafeCell,
  marker::PhantomData,
  panic::{RefUnwindSafe, UnwindSafe},
  ptr::NonNull,
  sync::atomic::{AtomicUsize, Ordering},
};
use std::{
  alloc::Global,
  panic::{AssertUnwindSafe, catch_unwind},
  string::String,
  sync::Arc,
  vec::Vec,
};

use cheap_clone::CheapClone;

use super::{BucketArc, BucketRc};

macro_rules! assert_not_impl {
  ($ty:ty: $trait:path) => {{
    trait AmbiguousIfImpl<A> {
      fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
    impl<T: ?Sized + $trait> AmbiguousIfImpl<u8> for T {}
    <$ty as AmbiguousIfImpl<_>>::check();
  }};
}

/// Interior-mutable (`UnwindSafe + !RefUnwindSafe`) allocator mirroring a `RefCell` arena.
struct CellAlloc(UnsafeCell<u8>);

// SAFETY: Delegates every allocation and deallocation unchanged to `Global`.
unsafe impl Allocator for CellAlloc {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let _ = self.0.get();
    Global.allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller returns a live block allocated by `Global` with this layout.
    unsafe { Global.deallocate(ptr, layout) };
  }
}

type OnlyRef = PhantomData<&'static mut ()>;
type OnlyUnwind = UnsafeCell<u8>;
type Neither = (OnlyRef, OnlyUnwind);
type RefOnlyAlloc = &'static mut Global;
type NeitherAlloc = &'static mut CellAlloc;

#[derive(Default)]
struct Stats {
  allocations: AtomicUsize,
  live: AtomicUsize,
}

/// Stateful allocator that counts the blocks it hands out.
struct Counting {
  stats: Arc<Stats>,
  id: u32,
  _state: [u64; 4],
}

impl Counting {
  fn new(id: u32) -> Self {
    Self {
      stats: Arc::default(),
      id,
      _state: [0; 4],
    }
  }

  fn allocations(&self) -> usize {
    self.stats.allocations.load(Ordering::Relaxed)
  }

  fn live(&self) -> usize {
    self.stats.live.load(Ordering::Relaxed)
  }

  /// Every block is freed and every allocator copy stored in a block is dropped.
  fn assert_empty(&self) {
    assert_eq!(self.live(), 0);
    assert_eq!(Arc::strong_count(&self.stats), 1);
  }
}

impl Clone for Counting {
  fn clone(&self) -> Self {
    Self {
      stats: Arc::clone(&self.stats),
      id: self.id,
      _state: self._state,
    }
  }
}

// SAFETY: Every block is allocated and freed by `Global` with the caller's layout, and all clones
// share that backing allocator, so a block may be freed through any clone.
unsafe impl Allocator for Counting {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let block = Global.allocate(layout)?;
    self.stats.allocations.fetch_add(1, Ordering::Relaxed);
    self.stats.live.fetch_add(1, Ordering::Relaxed);
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller returns a live block that `Global` allocated with this layout above.
    unsafe { Global.deallocate(ptr, layout) };
    self.stats.live.fetch_sub(1, Ordering::Relaxed);
  }
}

macro_rules! owner_tests {
  ($module:ident, $owner:ident) => {
    mod $module {
      use super::*;

      #[test]
      fn link_is_one_word() {
        assert_eq!(size_of::<$owner<u64, Counting>>(), size_of::<usize>());
        assert_eq!(size_of::<Option<$owner<u64>>>(), size_of::<usize>());
      }

      #[test]
      fn clone_and_drop_free_block_once() {
        let alloc = Counting::new(7);
        let a = $owner::new_in(std::vec![1u32, 2, 3], alloc.clone());
        assert_eq!(alloc.live(), 1);
        let b = a.clone();
        let c = CheapClone::cheap_clone(&b);
        assert_eq!($owner::strong_count(&a), 3);
        assert!(!$owner::is_unique(&a));
        assert!($owner::ptr_eq(&a, &c));
        assert_eq!(*b, [1, 2, 3]);
        assert_eq!(b.as_ref().len(), 3);
        assert_eq!($owner::allocator(&c).id, 7);
        drop((a, b));
        assert!($owner::is_unique(&c));
        assert_eq!(alloc.live(), 1);
        drop(c);
        alloc.assert_empty();
      }

      #[test]
      fn global_allocator_round_trip() {
        let a = $owner::new(String::from("x"));
        let b = a.clone();
        let Err(a) = $owner::try_unwrap(a) else {
          panic!("shared block unwrapped");
        };
        drop(b);
        let Ok(data) = $owner::try_unwrap(a) else {
          panic!("unique block not unwrapped");
        };
        assert_eq!(data, "x");
      }

      #[test]
      fn get_mut_requires_unique_owner() {
        let alloc = Counting::new(0);
        let mut a = $owner::new_in(1u32, alloc.clone());
        *$owner::get_mut(&mut a).unwrap() += 1;
        let b = a.clone();
        assert!($owner::get_mut(&mut a).is_none());
        drop(b);
        assert_eq!($owner::get_mut(&mut a).copied(), Some(2));
        drop(a);
        alloc.assert_empty();
      }

      #[test]
      fn try_unwrap_moves_data_and_frees_block() {
        let alloc = Counting::new(0);
        let a = $owner::new_in(std::vec![5u8; 4], alloc.clone());
        let b = a.clone();
        let Err(a) = $owner::try_unwrap(a) else {
          panic!("shared block unwrapped");
        };
        assert_eq!($owner::strong_count(&a), 2);
        drop(b);
        let Ok(data) = $owner::try_unwrap(a) else {
          panic!("unique block not unwrapped");
        };
        alloc.assert_empty();
        assert_eq!(data, [5; 4]);
      }

      #[test]
      fn make_mut_copies_only_when_shared() {
        let alloc = Counting::new(3);
        let mut a = $owner::new_in(std::vec![1u32], alloc.clone());
        let before = alloc.allocations();
        $owner::make_mut(&mut a).push(2);
        assert_eq!(alloc.allocations(), before);
        let b = a.clone();
        $owner::make_mut(&mut a).push(3);
        assert_eq!(alloc.allocations(), before + 1);
        assert!(!$owner::ptr_eq(&a, &b));
        assert_eq!(*a, [1, 2, 3]);
        assert_eq!(*b, [1, 2]);
        assert!($owner::is_unique(&a) && $owner::is_unique(&b));
        assert_eq!($owner::allocator(&a).id, 3);
        drop((a, b));
        alloc.assert_empty();
      }

      #[test]
      fn make_mut_with_uses_block_allocator_and_survives_panic() {
        let alloc = Counting::new(9);
        let mut a = $owner::new_in(10u32, alloc.clone());
        let b = a.clone();
        let res = catch_unwind(AssertUnwindSafe(|| {
          $owner::make_mut_with(&mut a, |_, _| panic!("clone failed"));
        }));
        assert!(res.is_err());
        assert!($owner::ptr_eq(&a, &b));
        assert_eq!(alloc.live(), 1);

        *$owner::make_mut_with(&mut a, |v, alloc| {
          assert_eq!(alloc.id, 9);
          *v + 1
        }) += 1;
        assert_eq!((*a, *b), (12, 10));
        assert_eq!(alloc.live(), 2);

        // A unique owner is mutated in place without calling `clone_fn`.
        *$owner::make_mut_with(&mut a, |_, _| unreachable!()) += 1;
        assert_eq!(*a, 13);
        drop((a, b));
        alloc.assert_empty();
      }

      #[test]
      fn panicking_data_drop_still_frees_block() {
        struct Boom;

        impl Drop for Boom {
          fn drop(&mut self) {
            panic!("boom");
          }
        }

        let alloc = Counting::new(0);
        let a = $owner::new_in(Boom, alloc.clone());
        let b = a.clone();
        drop(a);
        assert_eq!(alloc.live(), 1);
        assert!(catch_unwind(AssertUnwindSafe(move || drop(b))).is_err());
        alloc.assert_empty();
      }

      #[test]
      fn unwind_safety_matches_std() {
        fn assert_unwind_safe<T: UnwindSafe>() {}
        fn assert_ref_unwind_safe<T: RefUnwindSafe>() {}

        // Exercise `CellAlloc` so the test-only witness stays live.
        let cell = $owner::new_in(1u8, CellAlloc(UnsafeCell::new(0)));
        assert_eq!(*cell, 1);

        // Witness self-checks.
        assert_unwind_safe::<OnlyUnwind>();
        assert_not_impl!(OnlyUnwind: RefUnwindSafe);
        assert_ref_unwind_safe::<OnlyRef>();
        assert_not_impl!(OnlyRef: UnwindSafe);
        assert_not_impl!(Neither: UnwindSafe);
        assert_not_impl!(Neither: RefUnwindSafe);
        assert_unwind_safe::<CellAlloc>();
        assert_not_impl!(CellAlloc: RefUnwindSafe);
        assert_ref_unwind_safe::<RefOnlyAlloc>();
        assert_not_impl!(RefOnlyAlloc: UnwindSafe);
        assert_not_impl!(NeitherAlloc: UnwindSafe);
        assert_not_impl!(NeitherAlloc: RefUnwindSafe);

        // Vary `T` with `Global` (`UnwindSafe + RefUnwindSafe`).
        assert_unwind_safe::<$owner<u8>>();
        assert_ref_unwind_safe::<$owner<u8>>();
        assert_unwind_safe::<$owner<OnlyRef>>();
        assert_ref_unwind_safe::<$owner<OnlyRef>>();
        assert_not_impl!($owner<OnlyUnwind>: UnwindSafe);
        assert_not_impl!($owner<OnlyUnwind>: RefUnwindSafe);
        assert_not_impl!($owner<Neither>: UnwindSafe);
        assert_not_impl!($owner<Neither>: RefUnwindSafe);

        // Vary `A` with `u8` (`UnwindSafe + RefUnwindSafe`).
        assert_unwind_safe::<$owner<Vec<u8>, Counting>>();
        assert_ref_unwind_safe::<$owner<Vec<u8>, Counting>>();
        assert_not_impl!($owner<u8, CellAlloc>: UnwindSafe);
        assert_not_impl!($owner<u8, CellAlloc>: RefUnwindSafe);
        assert_not_impl!($owner<u8, RefOnlyAlloc>: UnwindSafe);
        assert_ref_unwind_safe::<$owner<u8, RefOnlyAlloc>>();
        assert_not_impl!($owner<u8, NeitherAlloc>: UnwindSafe);
        assert_not_impl!($owner<u8, NeitherAlloc>: RefUnwindSafe);
      }
    }
  };
}

owner_tests!(arc, BucketArc);
owner_tests!(rc, BucketRc);

#[test]
fn bucket_unwind_safety_propagates_from_ptr() {
  fn assert_unwind_safe<T: UnwindSafe>() {}
  fn assert_ref_unwind_safe<T: RefUnwindSafe>() {}

  macro_rules! check_bucket {
    ($bucket:ident) => {
      assert_unwind_safe::<$bucket<u8>>();
      assert_ref_unwind_safe::<$bucket<u8>>();
      assert_unwind_safe::<$bucket<u8, Counting>>();
      assert_ref_unwind_safe::<$bucket<u8, Counting>>();
      assert_not_impl!($bucket<u8, CellAlloc>: UnwindSafe);
      assert_not_impl!($bucket<u8, CellAlloc>: RefUnwindSafe);
      assert_not_impl!($bucket<u8, RefOnlyAlloc>: UnwindSafe);
      assert_ref_unwind_safe::<$bucket<u8, RefOnlyAlloc>>();
      assert_not_impl!($bucket<u8, NeitherAlloc>: UnwindSafe);
      assert_not_impl!($bucket<u8, NeitherAlloc>: RefUnwindSafe);
      assert_not_impl!($bucket<OnlyUnwind>: UnwindSafe);
      assert_not_impl!($bucket<OnlyUnwind>: RefUnwindSafe);
      assert_not_impl!($bucket<OnlyRef>: UnwindSafe);
      assert_ref_unwind_safe::<$bucket<OnlyRef>>();
    };
  }

  use crate::{Bucket as SyncBucket, unsync::Bucket as UnsyncBucket};
  check_bucket!(SyncBucket);
  check_bucket!(UnsyncBucket);
}

#[test]
fn arc_is_send_and_sync() {
  fn assert_send_sync<T: Send + Sync>() {}
  assert_send_sync::<BucketArc<u8>>();
  assert_send_sync::<BucketArc<Vec<u8>, Counting>>();
}

#[test]
fn arc_owners_copy_and_drop_across_threads() {
  let alloc = Counting::new(1);
  let root = BucketArc::new_in(std::vec![0u64; 8], alloc.clone());
  let threads = if cfg!(miri) { 2 } else { 8 };
  let handles: Vec<_> = (0..threads)
    .map(|_| {
      let owner = root.clone();
      std::thread::spawn(move || {
        let mut local = owner.clone();
        BucketArc::make_mut(&mut local)[0] += 1;
        local[0] + owner[1]
      })
    })
    .collect();
  for handle in handles {
    assert_eq!(handle.join().unwrap(), 1);
  }
  assert!(BucketArc::is_unique(&root));
  assert_eq!(root[0], 0);
  drop(root);
  alloc.assert_empty();
}
