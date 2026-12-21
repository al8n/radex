use core::{cmp::Ordering, marker::PhantomData};

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::{Bucket, BucketedIter, ExactBucketIter, RowIter, bucket::BucketScratch};
#[cfg(feature = "std")]
use crate::index::drop_index_txn_parts;
use crate::{
  Error, KeyExtractor, MultiKeyExtractor, PrimaryKey, QueryKey, TableIndex,
  index::{
    DeferredRows, IndexTxnState, MultiKeyOp, OwnedKeyBatch, RetainedIndexRoots, collect_multi_keys,
    diff_multi_keys, extract_owned_key, index_txn_committed, index_txn_invalidated,
  },
  key::cmp_owned_to_key,
};

type UnsyncIndexState<C, V> = Option<IndexTxnState<Radix<C, V>, Radix<C, V>>>;

type UnsyncUniqueIndexParts<'a, C, Row> = (
  &'a mut Radix<C, Row>,
  &'a mut RetainedIndexRoots<Radix<C, Row>>,
  &'a mut DeferredRows<Row>,
);

type UnsyncBucketIndexParts<'a, C, Row> = (
  &'a mut Radix<C, Bucket<Row>>,
  &'a mut RetainedIndexRoots<Radix<C, Bucket<Row>>>,
  &'a mut DeferredRows<Row>,
  &'a mut BucketScratch<Row>,
);

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_bucket_index_txn_parts<T, S, Row>(
  state: Option<IndexTxnState<T, S>>,
  mut scratch: BucketScratch<Row>,
  mut roots: RetainedIndexRoots<S>,
  mut deferred_rows: DeferredRows<Row>,
) {
  let mut first_panic = None;
  crate::catch_first_panic_leaf(&mut first_panic, || drop(state));
  scratch.drop_isolated(&mut first_panic);
  roots.drop_isolated(&mut first_panic);
  deferred_rows.drop_isolated(&mut first_panic);
  if let Some(payload) = first_panic {
    crate::finish_drop_panic(payload);
  }
}

/// Single-threaded (`Rc`-backed) unique secondary index mapping `E::Key -> Row` directly over
/// `iradix::unsync::Radix` with zero key encoding and zero atomic refcount overhead.
pub struct UniqueIndex<Row, E: KeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Row>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for UniqueIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: KeyExtractor<Row>> UniqueIndex<Row, E> {
  /// Creates an empty single-threaded unique secondary index.
  pub const fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    self.trie.as_ref().expect("active unsync unique index trie")
  }

  /// Returns the number of indexed rows.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no rows are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    self.trie_ref()
  }

  /// Looks up a row by exact unique key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the row with the smallest indexed key, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest indexed key, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().map(|(_, row)| row)
  }

  /// Iterates over every indexed row in ascending key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed row in descending key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    RowIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending key order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> RowIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    RowIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Returns the row whose indexed key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get_ancestor(key.as_query_key())
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for UniqueIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>> CheapClone for UniqueIndex<Row, E> {}

impl<Row, E: KeyExtractor<Row>> Default for UniqueIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for an [`unsync::UniqueIndex`](UniqueIndex).
pub struct UniqueIndexTxn<Row, E: KeyExtractor<Row>> {
  state: UnsyncIndexState<<E::Key as RadixKey>::Owned, Row>,
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Row>>,
  deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for UniqueIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some() || !self.roots.is_empty() || !self.deferred_rows.is_empty() {
      drop_index_txn_parts(
        self.state.take(),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: KeyExtractor<Row>> UniqueIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> UnsyncUniqueIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (trie, &mut self.roots, &mut self.deferred_rows),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk> for UniqueIndex<Row, E> {
  type Txn = UniqueIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots =
      if core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>() {
        RetainedIndexRoots::with_base(self.trie_ref().clone())
      } else {
        RetainedIndexRoots::empty()
      };
    UniqueIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().clone())),
      roots,
      deferred_rows: DeferredRows::new(),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if self.trie_ref().get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let old_key = extract_owned_key::<Row, E>(old);
    let res = match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || self.trie_ref().get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    };
    if let Some(old_key) = old_key {
      old_key.drop_now();
    }
    res
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let trie = txn.trie();
    match E::extract(row) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(key) => {
        if trie.get(&*key).is_some() {
          Err(Error::unique_violation(E::NAME))
        } else {
          Ok(())
        }
      }
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let trie = txn.trie();
    let old_key = extract_owned_key::<Row, E>(old);
    let res = match E::extract(new) {
      None if E::ALLOW_MISSING => Ok(()),
      None => Err(Error::missing_key(E::NAME)),
      Some(new_key) => {
        let unchanged = old_key
          .as_deref()
          .is_some_and(|ok| cmp_owned_to_key(ok, &*new_key) == Ordering::Equal);
        if unchanged || trie.get(&*new_key).is_none() {
          Ok(())
        } else {
          Err(Error::unique_violation(E::NAME))
        }
      }
    };
    if let Some(old_key) = old_key {
      old_key.drop_now();
    }
    res
  }

  #[inline]
  fn apply_insert(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, _roots, deferred_rows) = txn.begin_mutation_mut();
      if let Some(key) = extract_owned_key::<Row, E>(row) {
        if let Some(replaced) = trie.insert(key.as_slice(), row.cheap_clone()) {
          deferred_rows.push(replaced);
        }
        key.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn apply_update(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      let old_key = extract_owned_key::<Row, E>(old);
      let new_key = extract_owned_key::<Row, E>(new);
      if let Some(ok) = old_key.as_deref() {
        let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
        if !unchanged {
          unique_txn_remove(trie, roots, deferred_rows, ok);
        }
      }
      if let Some(nk) = new_key.as_deref()
        && let Some(replaced) = trie.insert(nk, new.cheap_clone())
      {
        deferred_rows.push(replaced);
      }
      if let Some(nk) = new_key {
        nk.drop_now();
      }
      if let Some(ok) = old_key {
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn remove(txn: &mut Self::Txn, _pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      if let Some(ok) = extract_owned_key::<Row, E>(old) {
        unique_txn_remove(trie, roots, deferred_rows, ok.as_slice());
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows) = txn.begin_mutation_mut();
      clear_unsync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows) = txn.begin_mutation_mut();
      for old in rows {
        if let Some(ok) = extract_owned_key::<Row, E>(old) {
          unique_txn_remove(trie, roots, deferred_rows, ok.as_slice());
          ok.drop_now();
        }
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    txn.state = Some(IndexTxnState::Committed {
      #[cfg(feature = "watch")]
      _dropped_txn: None,
      _snapshot: trie.clone(),
    });
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

#[inline]
fn clear_unsync_index_trie<C, V>(
  trie: &mut Radix<C, V>,
  roots: &mut RetainedIndexRoots<Radix<C, V>>,
) {
  if trie.is_empty() {
    return;
  }
  let old_snap = core::mem::replace(trie, Radix::new());
  roots.push_deferred(old_snap);
}

#[inline]
fn unique_txn_remove<K, Row>(
  trie: &mut Radix<K::Owned, Row>,
  roots: &mut RetainedIndexRoots<Radix<K::Owned, Row>>,
  deferred_rows: &mut DeferredRows<Row>,
  key: &K,
) where
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  if core::mem::needs_drop::<Row>() || core::mem::needs_drop::<K::Owned>() {
    let Some(cur) = trie.get(key) else {
      return;
    };
    if trie.descendants_inclusive(key).nth(1).is_none() {
      let retained = roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        roots.push_deferred(trie.clone());
        let _ = trie.delete_prefix(key);
        return;
      }
    }
  }
  if let Some(removed) = trie.remove(key) {
    deferred_rows.push(removed);
  }
}

#[inline]
fn bucket_txn_insert<Row, Pk, K>(
  trie: &mut Radix<K::Owned, Bucket<Row>>,
  roots: &RetainedIndexRoots<Radix<K::Owned, Bucket<Row>>>,
  deferred_rows: &mut DeferredRows<Row>,
  scratch: &mut BucketScratch<Row>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
  row: &Row,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let next = if let Some(cur) = trie.get(key) {
    let clone_without_remove = cur.len() == 1
      || core::mem::needs_drop::<K::Owned>()
      || roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
    if clone_without_remove {
      let cloned = cur.clone();
      scratch.set_bucket(cloned);
      if let Some(old) = scratch.insert_in_place::<Pk>(pk, row) {
        deferred_rows.push(old);
      }
      scratch
        .take_bucket()
        .expect("insert_in_place leaves bucket staged")
    } else {
      let bucket = trie.remove(key).expect("existing bucket present");
      scratch.set_bucket(bucket);
      if let Some(old) = scratch.insert_in_place::<Pk>(pk, row) {
        deferred_rows.push(old);
      }
      scratch
        .take_bucket()
        .expect("insert_in_place leaves bucket staged")
    }
  } else {
    Bucket::single(row.cheap_clone())
  };
  if let Some(replaced) = trie.insert(key, next) {
    scratch.push_deferred_bucket(replaced);
  }
}

#[inline]
fn bucket_txn_remove<Row, Pk, K>(
  trie: &mut Radix<K::Owned, Bucket<Row>>,
  roots: &mut RetainedIndexRoots<Radix<K::Owned, Bucket<Row>>>,
  deferred_rows: &mut DeferredRows<Row>,
  scratch: &mut BucketScratch<Row>,
  key: &K,
  pk: &[<Pk::Key as RadixKey>::Owned],
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let Some(cur) = trie.get(key) else {
    return;
  };
  let is_singleton = cur.len() == 1;
  if is_singleton && !cur.contains_pk::<Pk>(pk) {
    return;
  }
  let retained = roots
    .latest_snapshot()
    .and_then(|snap| snap.get(key))
    .is_some_and(|orig| core::ptr::eq(orig, cur));
  if is_singleton {
    if trie.descendants_inclusive(key).nth(1).is_none() {
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        roots.push_deferred(trie.clone());
        let _ = trie.delete_prefix(key);
        return;
      }
    }
    if let Some(bucket) = trie.remove(key) {
      scratch.push_deferred_bucket(bucket);
    }
    return;
  } else if retained || core::mem::needs_drop::<K::Owned>() {
    let cloned = cur.clone();
    scratch.set_bucket(cloned);
    if let Some(old) = scratch.remove_in_place::<Pk>(pk) {
      deferred_rows.push(old);
    }
    if let Some(remaining) = scratch.take_bucket()
      && let Some(replaced) = trie.insert(key, remaining)
    {
      scratch.push_deferred_bucket(replaced);
    }
    return;
  }
  if let Some(bucket) = trie.remove(key) {
    scratch.set_bucket(bucket);
    if let Some(old) = scratch.remove_in_place::<Pk>(pk) {
      deferred_rows.push(old);
    }
    if let Some(remaining) = scratch.take_bucket()
      && let Some(replaced) = trie.insert(key, remaining)
    {
      scratch.push_deferred_bucket(replaced);
    }
  }
}

/// Removes all rows in `row_indices` sharing `key`, unlinking wholly-selected buckets directly
/// without intermediate singleton demotion.
///
/// Precondition: `rows` carry distinct primary keys from a single primary snapshot.
fn bucket_txn_remove_group<Row, Pk, K>(
  parts: &mut UnsyncBucketIndexParts<'_, K::Owned, Row>,
  key: &K,
  rows: &[&Row],
  row_indices: &[usize],
  pk_buf: &mut crate::KeyBufGuard<<Pk::Key as RadixKey>::Owned>,
) where
  Pk: PrimaryKey<Row>,
  K: RadixKey + ?Sized,
  Row: CheapClone,
{
  let (trie, roots, deferred_rows, scratch) =
    (&mut *parts.0, &mut *parts.1, &mut *parts.2, &mut *parts.3);
  let Some(cur) = trie.get(key) else {
    return;
  };
  let whole_bucket = cur.len() == row_indices.len() && {
    let mut all_present = true;
    for &idx in row_indices {
      pk_buf.clear();
      {
        let extracted = Pk::extract(rows[idx]);
        pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
      }
      if !cur.contains_pk::<Pk>(pk_buf.as_slice()) {
        all_present = false;
        break;
      }
    }
    all_present
  };
  if whole_bucket {
    if trie.descendants_inclusive(key).nth(1).is_none() {
      let retained = roots
        .latest_snapshot()
        .and_then(|snap| snap.get(key))
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      if retained {
        let _ = trie.delete_prefix(key);
        return;
      }
      if core::mem::needs_drop::<Row>() && core::mem::needs_drop::<K::Owned>() {
        roots.push_deferred(trie.clone());
        let _ = trie.delete_prefix(key);
        return;
      }
    }
    if let Some(bucket) = trie.remove(key) {
      scratch.push_deferred_bucket(bucket);
    }
    return;
  }
  for &idx in row_indices {
    pk_buf.clear();
    {
      let extracted = Pk::extract(rows[idx]);
      pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
    }
    bucket_txn_remove::<Row, Pk, K>(trie, roots, deferred_rows, scratch, key, pk_buf.as_slice());
  }
}

/// Single-threaded (`Rc`-backed) non-unique secondary index mapping `E::Key -> Bucket<Row>` with
/// zero key encoding and zero atomic refcount overhead.
pub struct SecondaryIndex<Row, E: KeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for SecondaryIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndex<Row, E> {
  /// Creates an empty single-threaded non-unique secondary index.
  pub const fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self
      .trie
      .as_ref()
      .expect("active unsync secondary index trie")
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie_ref()
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the number of rows matching `key` exactly in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) matching exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) matching exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::last)
  }

  /// Iterates over every indexed row in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed row in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows matching `key` exactly in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), false)
  }

  /// Iterates over all rows matching `key` exactly in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), true)
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows whose key starts with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    BucketedIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows whose key is `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose key is `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }
}

impl<Row, E: KeyExtractor<Row>> Clone for SecondaryIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: KeyExtractor<Row>> CheapClone for SecondaryIndex<Row, E> {}

impl<Row, E: KeyExtractor<Row>> Default for SecondaryIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for an [`unsync::SecondaryIndex`](SecondaryIndex).
pub struct SecondaryIndexTxn<Row, E: KeyExtractor<Row>> {
  state: UnsyncIndexState<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  scratch: BucketScratch<Row>,
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: KeyExtractor<Row>> Drop for SecondaryIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some()
      || !self.scratch.is_empty()
      || !self.roots.is_empty()
      || !self.deferred_rows.is_empty()
    {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: KeyExtractor<Row>> SecondaryIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> UnsyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (
        trie,
        &mut self.roots,
        &mut self.deferred_rows,
        &mut self.scratch,
      ),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: KeyExtractor<Row>> TableIndex<Row, Pk>
  for SecondaryIndex<Row, E>
{
  type Txn = SecondaryIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots =
      if core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>() {
        RetainedIndexRoots::with_base(self.trie_ref().clone())
      } else {
        RetainedIndexRoots::empty()
      };
    SecondaryIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().clone())),
      scratch: BucketScratch::new(),
      roots,
      deferred_rows: DeferredRows::new(),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(row).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(new).is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      if let Some(key) = extract_owned_key::<Row, E>(row) {
        bucket_txn_insert::<Row, Pk, _>(
          trie,
          roots,
          deferred_rows,
          scratch,
          key.as_slice(),
          pk,
          row,
        );
        key.drop_now();
      }
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let old_key = extract_owned_key::<Row, E>(old);
      let new_key = extract_owned_key::<Row, E>(new);
      if let Some(ok) = old_key.as_deref() {
        let unchanged = new_key.as_deref().is_some_and(|nk| ok == nk);
        if unchanged {
          bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk, new);
        } else {
          bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk);
          if let Some(nk) = new_key.as_deref() {
            bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new);
          }
        }
      } else if let Some(nk) = new_key.as_deref() {
        bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new);
      }
      if let Some(nk) = new_key {
        nk.drop_now();
      }
      if let Some(ok) = old_key {
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      if let Some(ok) = extract_owned_key::<Row, E>(old) {
        bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok.as_slice(), pk);
        ok.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows, _scratch) = txn.begin_mutation_mut();
      clear_unsync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let mut parts = txn.begin_mutation_mut();
      if rows.len() <= 1 {
        let mut pk_buf = crate::KeyBufGuard::new();
        for old in rows {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          if let Some(ok) = extract_owned_key::<Row, E>(old) {
            bucket_txn_remove::<Row, Pk, _>(
              parts.0,
              parts.1,
              parts.2,
              parts.3,
              ok.as_slice(),
              &pk_buf,
            );
            ok.drop_now();
          }
        }
        pk_buf.drop_now();
      } else {
        let mut batch = OwnedKeyBatch::new();
        for (row_idx, old) in rows.iter().enumerate() {
          if let Some(k) = E::extract(old) {
            batch.push(&*k, row_idx);
          }
        }
        batch.sort_and_dedup();
        let mut pk_buf = crate::KeyBufGuard::new();
        batch.for_each_key_group(|key, row_indices| {
          bucket_txn_remove_group::<Row, Pk, _>(&mut parts, key, rows, row_indices, &mut pk_buf);
        });
        pk_buf.drop_now();
        batch.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    txn.state = Some(IndexTxnState::Committed {
      #[cfg(feature = "watch")]
      _dropped_txn: None,
      _snapshot: trie.clone(),
    });
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}

/// Single-threaded (`Rc`-backed) one-to-many secondary index mapping each extracted
/// `E::Key -> Bucket<Row>` with zero key encoding and zero atomic refcount overhead.
pub struct MultiIndex<Row, E: MultiKeyExtractor<Row>> {
  trie: Option<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: MultiKeyExtractor<Row>> Drop for MultiIndex<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if (!core::mem::needs_drop::<Row>() && !core::mem::needs_drop::<<E::Key as RadixKey>::Owned>())
      || (!std::thread::panicking() && !crate::has_active_drop_scope())
    {
      return;
    }
    crate::drop_isolated_value(self.trie.take());
  }
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndex<Row, E> {
  /// Creates an empty single-threaded multi-value secondary index.
  pub const fn new() -> Self {
    Self {
      trie: Some(Radix::new()),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn trie_ref(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie.as_ref().expect("active unsync multi index trie")
  }

  /// Returns the number of distinct indexed keys.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.trie {
      Some(trie) => trie.len(),
      None => 0,
    }
  }

  /// Returns `true` if no keys are indexed.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns a shared reference to the underlying persistent radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    self.trie_ref()
  }

  /// Returns the [`Bucket`] stored at exact `key`, if any.
  #[inline]
  pub fn get_bucket<Q>(&self, key: &Q) -> Option<&Bucket<Row>>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self.trie_ref().get(key.as_query_key())
  }

  /// Returns the number of rows indexed under exact `key` in `O(1)` bucket time.
  #[inline]
  pub fn count_exact<Q>(&self, key: &Q) -> usize
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .map_or(0, Bucket::len)
  }

  /// Returns the first row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.trie_ref().minimum().and_then(|(_, b)| b.first())
  }

  /// Returns the last row in ascending `(key, pk)` order, or `None` if empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.trie_ref().maximum().and_then(|(_, b)| b.last())
  }

  /// Returns the first row (lowest primary key) indexed under exact `key`.
  #[inline]
  pub fn first_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::first)
  }

  /// Returns the last row (highest primary key) indexed under exact `key`.
  #[inline]
  pub fn last_exact<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    self
      .trie_ref()
      .get(key.as_query_key())
      .and_then(Bucket::last)
  }

  /// Iterates over every indexed `(key, row)` entry in ascending `(key, pk)` order.
  #[inline]
  pub fn iter(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values(self.trie_ref().values())
  }

  /// Iterates over every indexed `(key, row)` entry in descending `(key, pk)` order.
  #[inline]
  pub fn iter_rev(&self) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row> {
    BucketedIter::values_rev(self.trie_ref().values_rev())
  }

  /// Iterates over all rows indexed under exact `key` in ascending primary-key order.
  #[inline]
  pub fn iter_exact<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), false)
  }

  /// Iterates over all rows indexed under exact `key` in descending primary-key order.
  #[inline]
  pub fn iter_exact_rev<Q>(&self, key: &Q) -> ExactBucketIter<'_, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    ExactBucketIter::new(self.trie_ref().get(key.as_query_key()), true)
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// ascending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::descendants(self.trie_ref().descendants_inclusive(prefix.as_query_key()))
  }

  /// Iterates over all rows having a key starting with `prefix` (inclusive of exact matches), in
  /// descending `(key, pk)` order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let trie = self.trie_ref();
    BucketedIter::descendants_rev(trie.descendants_rev(q), trie.get(q))
  }

  /// Iterates over all rows having a key `>= lower`, in ascending `(key, pk)` order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range(self.trie_ref().seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows having a key `<= upper`, in descending `(key, pk)` order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> BucketedIter<'_, <E::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<E::Key> + ?Sized,
  {
    BucketedIter::range_rev(
      self
        .trie_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }
}

impl<Row, E: MultiKeyExtractor<Row>> Clone for MultiIndex<Row, E> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      trie: Some(self.trie_ref().clone()),
      _marker: PhantomData,
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>> CheapClone for MultiIndex<Row, E> {}

impl<Row, E: MultiKeyExtractor<Row>> Default for MultiIndex<Row, E> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Active write transaction handle for an [`unsync::MultiIndex`](MultiIndex).
pub struct MultiIndexTxn<Row, E: MultiKeyExtractor<Row>> {
  state: UnsyncIndexState<<E::Key as RadixKey>::Owned, Bucket<Row>>,
  scratch: BucketScratch<Row>,
  pub(crate) roots: RetainedIndexRoots<Radix<<E::Key as RadixKey>::Owned, Bucket<Row>>>,
  pub(crate) deferred_rows: DeferredRows<Row>,
  invalidated: bool,
  _marker: PhantomData<fn() -> (Row, E)>,
}

#[cfg(feature = "std")]
impl<Row, E: MultiKeyExtractor<Row>> Drop for MultiIndexTxn<Row, E> {
  #[inline]
  fn drop(&mut self) {
    if self.state.is_some()
      || !self.scratch.is_empty()
      || !self.roots.is_empty()
      || !self.deferred_rows.is_empty()
    {
      drop_bucket_index_txn_parts(
        self.state.take(),
        core::mem::replace(&mut self.scratch, BucketScratch::new()),
        core::mem::take(&mut self.roots),
        core::mem::take(&mut self.deferred_rows),
      );
    }
  }
}

impl<Row, E: MultiKeyExtractor<Row>> MultiIndexTxn<Row, E> {
  /// Returns a shared reference to the staged radix trie.
  #[inline]
  pub fn trie(&self) -> &Radix<<E::Key as RadixKey>::Owned, Bucket<Row>> {
    if self.invalidated {
      index_txn_invalidated();
    }
    match self.state.as_ref() {
      Some(IndexTxnState::Active(trie)) => trie,
      Some(IndexTxnState::Committed { .. }) | None => index_txn_committed(),
    }
  }

  #[inline]
  fn begin_mutation_mut(&mut self) -> UnsyncBucketIndexParts<'_, <E::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      index_txn_invalidated();
    }
    if !matches!(self.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    self.invalidated = true;
    match self.state.as_mut() {
      Some(IndexTxnState::Active(trie)) => (
        trie,
        &mut self.roots,
        &mut self.deferred_rows,
        &mut self.scratch,
      ),
      _ => unreachable!(),
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, E: MultiKeyExtractor<Row>> TableIndex<Row, Pk>
  for MultiIndex<Row, E>
{
  type Txn = MultiIndexTxn<Row, E>;
  const SUPPORTS_CLEAN_VALIDATION: bool = true;
  #[doc(hidden)]
  const __SUPPORTS_BULK_CLEAR: bool = true;

  #[inline]
  fn begin(&self) -> Self::Txn {
    let roots =
      if core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<E::Key as RadixKey>::Owned>() {
        RetainedIndexRoots::with_base(self.trie_ref().clone())
      } else {
        RetainedIndexRoots::empty()
      };
    MultiIndexTxn {
      state: Some(IndexTxnState::Active(self.trie_ref().clone())),
      scratch: BucketScratch::new(),
      roots,
      deferred_rows: DeferredRows::new(),
      invalidated: false,
      _marker: PhantomData,
    }
  }

  fn validate_insert_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update_clean(
    &self,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_insert(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    row: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(row).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn validate_update(
    txn: &Self::Txn,
    _pk: &[<Pk::Key as RadixKey>::Owned],
    _old: &Row,
    new: &Row,
  ) -> Result<(), Error> {
    let _ = txn.trie();
    if !E::ALLOW_MISSING && E::extract(new).next().is_none() {
      Err(Error::missing_key(E::NAME))
    } else {
      Ok(())
    }
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], row: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let keys = collect_multi_keys::<Row, E>(row);
      for key in keys.iter() {
        bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, key, pk, row);
      }
      keys.drop_now();
    }
    txn.invalidated = false;
  }

  fn apply_update(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row, new: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      diff_multi_keys::<Row, E>(old, new, |op| match op {
        MultiKeyOp::Remove(ok) => {
          bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk)
        }
        MultiKeyOp::Insert(nk) => {
          bucket_txn_insert::<Row, Pk, _>(trie, roots, deferred_rows, scratch, nk, pk, new)
        }
      });
    }
    txn.invalidated = false;
  }

  fn remove(txn: &mut Self::Txn, pk: &[<Pk::Key as RadixKey>::Owned], old: &Row)
  where
    Row: CheapClone,
  {
    {
      let (trie, roots, deferred_rows, scratch) = txn.begin_mutation_mut();
      let keys = collect_multi_keys::<Row, E>(old);
      for ok in keys.iter() {
        bucket_txn_remove::<Row, Pk, _>(trie, roots, deferred_rows, scratch, ok, pk);
      }
      keys.drop_now();
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  #[inline]
  fn __clear(txn: &mut Self::Txn) {
    {
      let (trie, roots, _deferred_rows, _scratch) = txn.begin_mutation_mut();
      clear_unsync_index_trie(trie, roots);
    }
    txn.invalidated = false;
  }

  #[doc(hidden)]
  fn __remove_batch(txn: &mut Self::Txn, rows: &[&Row])
  where
    Row: CheapClone,
  {
    {
      let mut parts = txn.begin_mutation_mut();
      if rows.len() <= 1 {
        let mut pk_buf = crate::KeyBufGuard::new();
        for old in rows {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          let keys = collect_multi_keys::<Row, E>(old);
          for ok in keys.iter() {
            bucket_txn_remove::<Row, Pk, _>(parts.0, parts.1, parts.2, parts.3, ok, &pk_buf);
          }
          keys.drop_now();
        }
        pk_buf.drop_now();
      } else {
        let mut batch = OwnedKeyBatch::new();
        for (row_idx, old) in rows.iter().enumerate() {
          for k in E::extract(old) {
            batch.push(&*k, row_idx);
          }
        }
        batch.sort_and_dedup();
        let mut pk_buf = crate::KeyBufGuard::new();
        batch.for_each_key_group(|key, row_indices| {
          bucket_txn_remove_group::<Row, Pk, _>(&mut parts, key, rows, row_indices, &mut pk_buf);
        });
        pk_buf.drop_now();
        batch.drop_now();
      }
    }
    txn.invalidated = false;
  }

  #[inline]
  fn commit(txn: &mut Self::Txn) -> Self {
    if txn.invalidated {
      index_txn_invalidated();
    }
    if !matches!(txn.state, Some(IndexTxnState::Active(_))) {
      index_txn_committed();
    }
    let Some(IndexTxnState::Active(trie)) = txn.state.take() else {
      unreachable!()
    };
    txn.state = Some(IndexTxnState::Committed {
      #[cfg(feature = "watch")]
      _dropped_txn: None,
      _snapshot: trie.clone(),
    });
    Self {
      trie: Some(trie),
      _marker: PhantomData,
    }
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_changes_since(&self, _old: &Self) {}
}
