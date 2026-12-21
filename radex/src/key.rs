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

/// Guards a single temporary owned key component during cross-key comparison so a panicking
/// comparison followed by a panicking component destructor cannot abort unwind.
struct KeyCompGuard<C>(Option<C>);

impl<C> KeyCompGuard<C> {
  #[inline]
  const fn new(val: C) -> Self {
    Self(Some(val))
  }

  #[inline]
  fn drop_now(mut self) {
    drop(self.0.take());
  }
}

impl<C> Deref for KeyCompGuard<C> {
  type Target = C;

  #[inline]
  fn deref(&self) -> &Self::Target {
    self.0.as_ref().expect("active key component")
  }
}

#[cfg(feature = "std")]
impl<C> Drop for KeyCompGuard<C> {
  #[inline]
  fn drop(&mut self) {
    if !core::mem::needs_drop::<C>() {
      return;
    }
    if let Some(val) = self.0.take() {
      if std::thread::panicking() {
        let mut suppressed = None;
        crate::catch_first_panic(&mut suppressed, || drop(val));
        if let Some(payload) = suppressed {
          crate::drop_panic_payload(payload);
        }
      } else {
        drop(val);
      }
    }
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
  let mut ia = a.components();
  let mut ib = b.components();
  loop {
    match (ia.next(), ib.next()) {
      (Some(ca), Some(cb)) => {
        let owned = KeyCompGuard::new(A::to_owned(ca));
        let ord = B::compare(&owned, cb);
        owned.drop_now();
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
  for (s, w) in stored.iter().zip(walked.components()) {
    if K::compare(s, w) != Ordering::Equal {
      break;
    }
    count += 1;
  }
  count
}
