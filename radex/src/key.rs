use core::{alloc::Allocator, borrow::Borrow, cmp::Ordering, ops::Deref};
use std::vec::Vec;

use iradix::RadixKey;

/// A zero-cost wrapper implementing [`Deref`] for computed owned keys returned by
/// [`PrimaryKey`](crate::PrimaryKey) or [`KeyExtractor`](crate::KeyExtractor).
///
/// Borrowed keys (`&str`, `&u64`, `&[u8]`) and standard owned containers (`String`, `Vec<u8>`)
/// already implement [`Deref`] and do not need this wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnedKey<T>(pub T);

impl<T> Deref for OwnedKey<T> {
  type Target = T;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.0
  }
}

/// Declares that `Self` is a type-safe, zero-copy query key for an index whose canonical key type
/// is `K`.
///
/// Blanket-implemented for every `Q: Borrow<K> + ?Sized` (including `K` itself, `String` /
/// `Box<str>` / `Arc<str>` / `Cow<'_, str>` for `str`, `Vec<C>` / `Box<[C]>` / `[C; N]` for
/// `[C]`, `CString` for `CStr`, `OsString` for `OsStr`, `PathBuf` for `Path`, and any custom
/// newtype implementing `Borrow<K>`), without requiring `Q` to implement [`RadixKey`].
///
/// Unlike accepting any `Q: RadixKey<Owned = K::Owned>`, `QueryKey<K>` prevents cross-width or
/// cross-signedness numeric collisions (such as querying a `u64` index with `u32` or `i64`, where
/// `iradix` shares `Owned = u8`) while still allowing downstream zero-copy streaming query
/// wrappers (for example, a non-allocating ASCII-lowercase adapter implementing
/// `RadixKey<Owned = char>` and `QueryKey<str>`, or a local wrapper around
/// [`BorrowedKey`](crate::BorrowedKey) for `[String]` keys).
pub trait QueryKey<K: RadixKey + ?Sized> {
  /// The [`RadixKey`] view walked during trie lookup (for `Borrow<K>` types, simply `K`).
  type Key: RadixKey<Owned = K::Owned> + ?Sized;

  /// Returns a zero-copy [`RadixKey`] view of `self` for trie traversal.
  fn as_query_key(&self) -> &Self::Key;
}

impl<Q, K> QueryKey<K> for Q
where
  K: RadixKey + ?Sized,
  Q: Borrow<K> + ?Sized,
{
  type Key = K;

  #[inline]
  fn as_query_key(&self) -> &Self::Key {
    self.borrow()
  }
}

/// Compares two [`RadixKey`] values sharing the same owned component type lexicographically by
/// their walked components using `RadixKey`'s own ordering contract, without requiring either type
/// to implement `Ord`.
pub(crate) fn cmp_radix_pair<A, B>(a: &A, b: &B) -> Ordering
where
  A: RadixKey + ?Sized,
  B: RadixKey<Owned = A::Owned> + ?Sized,
{
  let mut ia = A::components(a);
  let mut ib = B::components(b);
  loop {
    match (ia.next(), ib.next()) {
      (Some(ca), Some(cb)) => {
        let ord = B::compare(&A::to_owned(ca), cb);
        if ord != Ordering::Equal {
          return ord;
        }
      }
      (None, None) => return Ordering::Equal,
      (None, Some(_)) => return Ordering::Less,
      (Some(_), None) => return Ordering::Greater,
    }
  }
}

/// Returns `true` if two [`RadixKey`] values sharing the same owned component type yield identical
/// component sequences.
#[inline]
pub(crate) fn eq_radix_pair<A, B>(a: &A, b: &B) -> bool
where
  A: RadixKey + ?Sized,
  B: RadixKey<Owned = A::Owned> + ?Sized,
{
  cmp_radix_pair(a, b) == Ordering::Equal
}

/// Compares a materialized owned component slice against a walked [`RadixKey`] without allocating.
#[inline]
pub(crate) fn cmp_owned_to_key<K: RadixKey + ?Sized>(stored: &[K::Owned], walked: &K) -> Ordering {
  let mut si = stored.iter();
  let mut wi = K::components(walked);
  loop {
    match (si.next(), wi.next()) {
      (Some(s), Some(w)) => match K::compare(s, w) {
        Ordering::Equal => continue,
        ord => return ord,
      },
      (None, None) => return Ordering::Equal,
      (None, Some(_)) => return Ordering::Less,
      (Some(_), None) => return Ordering::Greater,
    }
  }
}

/// Maximum byte capacity retained on a reusable per-transaction scratch buffer after an operation.
const MAX_RETAINED_SCRATCH_BYTES: usize = 4096;

/// Clears `buf` and releases its heap allocation if its capacity exceeds
/// `MAX_RETAINED_SCRATCH_BYTES`.
#[inline]
pub(crate) fn trim_scratch<T, A: Allocator>(buf: &mut Vec<T, A>) {
  buf.clear();
  let elem_size = core::mem::size_of::<T>();
  if elem_size > 0 && buf.capacity() > MAX_RETAINED_SCRATCH_BYTES / elem_size {
    buf.shrink_to_fit();
  }
}

/// Clears `buf` and appends all owned components of `key` with a single bounded capacity
/// reservation so keys with a conservative `size_hint().0` (such as `str::chars`) allocate once.
#[inline]
pub(crate) fn fill_owned_key<K: RadixKey + ?Sized, A: Allocator>(
  buf: &mut Vec<K::Owned, A>,
  key: &K,
) {
  buf.clear();
  append_owned_key(buf, key);
}

/// Appends all owned components of `key` into `buf` with a single bounded capacity reservation.
#[inline]
pub(crate) fn append_owned_key<K: RadixKey + ?Sized, A: Allocator>(
  buf: &mut Vec<K::Owned, A>,
  key: &K,
) {
  let iter = K::components(key);
  let (lo, hi) = iter.size_hint();
  let cap = hi.map_or(lo, |upper| upper.min(lo.saturating_mul(4).max(64)));
  buf.reserve(cap);
  buf.extend(iter.map(K::to_owned));
}

/// Returns the length of the longest common component prefix of two owned component slices.
#[inline]
pub(crate) fn lcp_slices<C: Ord>(a: &[C], b: &[C]) -> usize {
  a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Returns the length of the longest common component prefix between a materialized owned
/// component slice and a walked [`RadixKey`], without allocating.
#[inline]
pub(crate) fn lcp_owned_to_key<K: RadixKey + ?Sized>(stored: &[K::Owned], walked: &K) -> usize {
  let mut count = 0;
  for (s, w) in stored.iter().zip(K::components(walked)) {
    if K::compare(s, w) != Ordering::Equal {
      break;
    }
    count += 1;
  }
  count
}
