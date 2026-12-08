use core::{cmp::Ordering, marker::PhantomData, ops::Deref};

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

/// Component type for zero-copy composite keys combining two heterogeneous [`RadixKey`]s.
///
/// The ordering `Left < Sep < Right` places an unambiguous separator between the left and
/// right key streams, preventing null-byte delimiter collisions and enabling both:
/// - **Exact left-key lookup** via [`PairKey::exact`] (`Left(..) + Sep`), which matches all
///   entries sharing the exact left key without colliding with longer prefixes; and
/// - **Prefix left-key lookup** via [`PairKey::prefix`] (`Left(..)`), which matches all
///   entries whose left key starts with the given prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PairComp<A, B> {
  /// A component yielded by the left key.
  Left(A),
  /// Explicit separator between left and right key components.
  Sep,
  /// A component yielded by the right key.
  Right(B),
}

enum PairKeyMode<'a, R: RadixKey + ?Sized> {
  Full(&'a R),
  Exact,
  Prefix,
}

impl<R: RadixKey + ?Sized> Copy for PairKeyMode<'_, R> {}

impl<R: RadixKey + ?Sized> Clone for PairKeyMode<'_, R> {
  #[inline]
  fn clone(&self) -> Self {
    *self
  }
}

/// A zero-copy composite [`RadixKey`] combining a left key `L` and an optional right key `R`.
///
/// Used by non-unique [`SecondaryIndex`](crate::SecondaryIndex) and
/// [`MultiIndex`](crate::MultiIndex) tries to store `(index_key, primary_key)` entries without
/// flattening into heap-allocated byte buffers.
pub struct PairKey<'a, L: RadixKey + ?Sized, R: RadixKey + ?Sized> {
  left: &'a L,
  mode: PairKeyMode<'a, R>,
}

impl<'a, L: RadixKey + ?Sized, R: RadixKey + ?Sized> PairKey<'a, L, R> {
  /// Constructs a full composite key `(left, right)` yielding `Left(..)`, `Sep`, `Right(..)`.
  #[inline]
  pub const fn full(left: &'a L, right: &'a R) -> Self {
    Self {
      left,
      mode: PairKeyMode::Full(right),
    }
  }

  /// Constructs an exact left-key prefix yielding `Left(..)` followed by `Sep`.
  ///
  /// Walking a trie with this prefix yields every entry whose left key equals `left` exactly,
  /// without matching keys that merely start with `left`.
  #[inline]
  pub const fn exact(left: &'a L) -> Self {
    Self {
      left,
      mode: PairKeyMode::Exact,
    }
  }

  /// Constructs a left-key prefix yielding `Left(..)` with no trailing separator.
  ///
  /// Walking a trie with this prefix yields every entry whose left key starts with `left`.
  #[inline]
  pub const fn prefix(left: &'a L) -> Self {
    Self {
      left,
      mode: PairKeyMode::Prefix,
    }
  }
}

enum PairIterState<'a, L: RadixKey + ?Sized, R: RadixKey + ?Sized> {
  Left {
    iter: L::Iter<'a>,
    next: PairKeyMode<'a, R>,
  },
  Right(R::Iter<'a>),
  Done,
}

/// Iterator over [`PairComp`] components yielded by [`PairKey`].
pub struct PairKeyIter<'a, L: RadixKey + ?Sized, R: RadixKey + ?Sized> {
  state: PairIterState<'a, L, R>,
  _marker: PhantomData<(&'a L, &'a R)>,
}

impl<'a, L: RadixKey + ?Sized, R: RadixKey + ?Sized> Iterator for PairKeyIter<'a, L, R> {
  type Item = PairComp<L::Component<'a>, R::Component<'a>>;

  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.state {
      PairIterState::Left { iter, next } => {
        if let Some(c) = iter.next() {
          return Some(PairComp::Left(c));
        }
        match *next {
          PairKeyMode::Prefix => {
            self.state = PairIterState::Done;
            None
          }
          PairKeyMode::Exact => {
            self.state = PairIterState::Done;
            Some(PairComp::Sep)
          }
          PairKeyMode::Full(right) => {
            self.state = PairIterState::Right(right.components());
            Some(PairComp::Sep)
          }
        }
      }
      PairIterState::Right(iter) => {
        if let Some(c) = iter.next() {
          Some(PairComp::Right(c))
        } else {
          self.state = PairIterState::Done;
          None
        }
      }
      PairIterState::Done => None,
    }
  }
}

impl<L: RadixKey + ?Sized, R: RadixKey + ?Sized> RadixKey for PairKey<'_, L, R> {
  type Component<'a>
    = PairComp<L::Component<'a>, R::Component<'a>>
  where
    Self: 'a;

  type Owned = PairComp<L::Owned, R::Owned>;

  type Iter<'a>
    = PairKeyIter<'a, L, R>
  where
    Self: 'a;

  #[inline]
  fn components(&self) -> Self::Iter<'_> {
    PairKeyIter {
      state: PairIterState::Left {
        iter: self.left.components(),
        next: self.mode,
      },
      _marker: PhantomData,
    }
  }

  #[inline]
  fn to_owned(c: Self::Component<'_>) -> Self::Owned {
    match c {
      PairComp::Left(l) => PairComp::Left(L::to_owned(l)),
      PairComp::Sep => PairComp::Sep,
      PairComp::Right(r) => PairComp::Right(R::to_owned(r)),
    }
  }

  #[inline]
  fn compare(owned: &Self::Owned, walked: Self::Component<'_>) -> Ordering {
    match (owned, walked) {
      (PairComp::Left(o), PairComp::Left(w)) => L::compare(o, w),
      (PairComp::Left(_), PairComp::Sep | PairComp::Right(_)) => Ordering::Less,
      (PairComp::Sep, PairComp::Left(_)) => Ordering::Greater,
      (PairComp::Sep, PairComp::Sep) => Ordering::Equal,
      (PairComp::Sep, PairComp::Right(_)) => Ordering::Less,
      (PairComp::Right(_), PairComp::Left(_) | PairComp::Sep) => Ordering::Greater,
      (PairComp::Right(o), PairComp::Right(w)) => R::compare(o, w),
    }
  }
}

#[cfg(test)]
mod tests {
  use alloc::vec::Vec;
  use iradix::sync::Radix;

  use super::{PairComp, PairKey};

  #[test]
  fn pair_key_exact_vs_prefix_heterogeneous() {
    let base: Radix<PairComp<char, u8>, u64> = Radix::new();
    let mut txn = base.txn();
    let id1 = 1u64;
    let id2 = 2u64;
    let id3 = 3u64;
    txn.insert(&PairKey::full("al", &id1), 1);
    txn.insert(&PairKey::full("al", &id2), 2);
    txn.insert(&PairKey::full("alice", &id3), 3);
    let tree = txn.commit();

    let exact: Vec<u64> = tree
      .descendants(&PairKey::<str, u64>::exact("al"))
      .copied()
      .collect();
    assert_eq!(exact, alloc::vec![1, 2]);

    let prefixed: Vec<u64> = tree
      .descendants(&PairKey::<str, u64>::prefix("al"))
      .copied()
      .collect();
    assert_eq!(prefixed, alloc::vec![1, 2, 3]);
  }
}
