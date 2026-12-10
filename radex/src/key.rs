use core::{borrow::Borrow, cmp::Ordering, ops::Deref};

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
/// `RadixKey<Owned = char>` and `QueryKey<str>`).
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

/// Compares a canonical [`RadixKey`] `a` against any compatible [`QueryKey`] `b`
/// lexicographically by their walked components using `RadixKey`'s own ordering contract, without
/// requiring `K: Ord` or `Q: Ord`.
pub(crate) fn cmp_radix_keys<K, Q>(a: &K, b: &Q) -> Ordering
where
  K: RadixKey + ?Sized,
  Q: QueryKey<K> + ?Sized,
{
  let b = b.as_query_key();
  let mut ia = a.components();
  let mut ib = b.components();
  loop {
    match (ia.next(), ib.next()) {
      (Some(ca), Some(cb)) => {
        let ord = <Q::Key as RadixKey>::compare(&K::to_owned(ca), cb);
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

/// Returns `true` if a canonical [`RadixKey`] `a` and a compatible [`QueryKey`] `b` yield
/// identical component sequences.
#[inline]
pub(crate) fn eq_radix_keys<K, Q>(a: &K, b: &Q) -> bool
where
  K: RadixKey + ?Sized,
  Q: QueryKey<K> + ?Sized,
{
  cmp_radix_keys(a, b) == Ordering::Equal
}

/// Internal zero-copy [`QueryKey`] adapter over an already-materialized slice of owned radix
/// components (`&[K::Owned]`), allowing built-in buckets to compare against an owned primary-key
/// path after releasing the `PrimaryKey::extract` guard.
pub(crate) struct OwnedKeySlice<'a, K: RadixKey + ?Sized>(pub(crate) &'a [K::Owned]);

impl<K: RadixKey + ?Sized> QueryKey<K> for OwnedKeySlice<'_, K> {
  type Key = [K::Owned];

  #[inline]
  fn as_query_key(&self) -> &Self::Key {
    self.0
  }
}

/// Compares a materialized owned component slice against a walked [`RadixKey`] without allocating.
#[inline]
pub(crate) fn cmp_owned_to_key<K: RadixKey + ?Sized>(stored: &[K::Owned], walked: &K) -> Ordering {
  let mut si = stored.iter();
  let mut wi = walked.components();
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
