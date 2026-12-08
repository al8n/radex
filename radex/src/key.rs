use core::ops::Deref;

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
