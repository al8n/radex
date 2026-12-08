use alloc::{boxed::Box, ffi::CString, string::String, vec::Vec};
use core::{ffi::CStr, ops::Deref};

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
