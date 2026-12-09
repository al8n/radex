use alloc::{boxed::Box, ffi::CString, string::String, vec::Vec};
use core::{cmp::Ordering, ffi::CStr, ops::Deref};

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

/// Declares that `Self` is a type-safe, representation-compatible zero-copy query key for an
/// index whose canonical key type is `K`.
///
/// Unlike accepting any `Q: RadixKey<Owned = K::Owned>`, `QueryKey<K>` prevents cross-width or
/// cross-signedness numeric collisions (such as querying a `u64` index with `u32` or `i64`, where
/// `iradix` shares `Owned = u8`) while still allowing zero-copy streaming query wrappers (for
/// example, a non-allocating lowercase adapter implementing `RadixKey<Owned = char>` and
/// `QueryKey<str>`).
pub trait QueryKey<K: RadixKey + ?Sized>: RadixKey<Owned = K::Owned> {}

impl<K: RadixKey + ?Sized> QueryKey<K> for K {}

impl QueryKey<str> for String {}
impl QueryKey<String> for str {}

impl<C: Ord + Clone> QueryKey<[C]> for Vec<C> {}
impl<C: Ord + Clone> QueryKey<Vec<C>> for [C] {}

impl<C: Ord + Clone> QueryKey<[C]> for Box<[C]> {}
impl<C: Ord + Clone> QueryKey<Box<[C]>> for [C] {}

impl<C: Ord + Clone, const N: usize> QueryKey<[C]> for [C; N] {}

impl QueryKey<CStr> for CString {}
impl QueryKey<CString> for CStr {}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl QueryKey<std::ffi::OsStr> for std::ffi::OsString {}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl QueryKey<std::ffi::OsString> for std::ffi::OsStr {}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl QueryKey<std::path::Path> for std::path::PathBuf {}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl QueryKey<std::path::PathBuf> for std::path::Path {}

/// Compares two [`RadixKey`]s lexicographically by their walked components using `RadixKey`'s own
/// ordering contract, without requiring `K: Ord`.
pub(crate) fn cmp_radix_keys<K: RadixKey + ?Sized>(a: &K, b: &K) -> Ordering {
  let mut ia = a.components();
  let mut ib = b.components();
  loop {
    match (ia.next(), ib.next()) {
      (Some(ca), Some(cb)) => {
        let ord = K::compare(&K::to_owned(ca), cb);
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

/// Returns `true` if two [`RadixKey`]s yield identical component sequences.
#[inline]
pub(crate) fn eq_radix_keys<K: RadixKey + ?Sized>(a: &K, b: &K) -> bool {
  cmp_radix_keys(a, b) == Ordering::Equal
}
