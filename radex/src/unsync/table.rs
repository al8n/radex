use core::marker::PhantomData;
use std::vec::Vec;

use cheap_clone::CheapClone;
use iradix::{RadixKey, unsync::Radix};

use super::RowIter;
use crate::{
  InsertError, PrimaryKey, QueryKey, SchemaTable, TableIndex,
  table::{
    RemovalPlan, TxnStaging, plan_removals, remove_selected_from_indexes, txn_committed,
    txn_invalidated,
  },
};

/// Single-threaded (`Rc`-backed), strongly typed, immutable, `O(1)`-clone in-memory table built on
/// `iradix::unsync::Radix` with zero atomic reference-count overhead.
pub struct Table<Row, Pk: PrimaryKey<Row>, Idx = ()> {
  primary: Option<Radix<<Pk::Key as RadixKey>::Owned, Row>>,
  indexes: Option<Idx>,
  _marker: PhantomData<fn() -> Pk>,
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx> Drop for Table<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    let primary_may_panic =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let indexes_may_panic = core::mem::needs_drop::<Idx>();
    if !primary_may_panic && !indexes_may_panic {
      return;
    }
    if !indexes_may_panic && !std::thread::panicking() && !crate::has_active_drop_scope() {
      return;
    }
    self.drop_isolated();
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Table<Row, Pk, Idx> {
  /// Creates an empty single-threaded table with default-initialized secondary indexes.
  pub fn new() -> Self {
    Self::with_indexes(Idx::default())
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx> Table<Row, Pk, Idx> {
  /// Creates an empty single-threaded table with explicitly constructed secondary indexes.
  pub const fn with_indexes(indexes: Idx) -> Self {
    Self {
      primary: Some(Radix::new()),
      indexes: Some(indexes),
      _marker: PhantomData,
    }
  }

  #[inline]
  fn primary_ref(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self.primary.as_ref().expect("active table primary")
  }

  #[inline]
  fn indexes_ref(&self) -> &Idx {
    self.indexes.as_ref().expect("active table indexes")
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_isolated(&mut self) {
    let mut first_panic = None;
    if let Some(primary) = self.primary.take() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(primary));
    }
    if let Some(indexes) = self.indexes.take() {
      crate::catch_first_panic_scoped(&mut first_panic, || drop(indexes));
    }
    if let Some(payload) = first_panic {
      crate::finish_drop_panic(payload);
    }
  }

  /// Returns the number of rows stored in this table.
  #[inline]
  pub const fn len(&self) -> usize {
    match &self.primary {
      Some(primary) => primary.len(),
      None => 0,
    }
  }

  /// Returns `true` if the table contains no rows.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Looks up a row by its primary key using any compatible [`QueryKey`].
  #[inline]
  pub fn get<Q>(&self, pk: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().get(pk.as_query_key())
  }

  /// Returns the row with the smallest primary key, or `None` if the table is empty.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    self.primary_ref().minimum().map(|(_, row)| row)
  }

  /// Returns the row with the largest primary key, or `None` if the table is empty.
  #[inline]
  pub fn last(&self) -> Option<&Row> {
    self.primary_ref().maximum().map(|(_, row)| row)
  }

  /// Iterates over every row in the table in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values(self.primary_ref().values())
  }

  /// Iterates over every row in the table in descending primary-key order.
  #[inline]
  pub fn iter_rev(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    RowIter::values_rev(self.primary_ref().values_rev())
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::descendants(
      self
        .primary_ref()
        .descendants_inclusive(prefix.as_query_key()),
    )
  }

  /// Iterates over all rows whose primary key starts with `prefix` (inclusive of exact matches),
  /// in descending primary-key order.
  #[inline]
  pub fn iter_prefix_rev<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    let q = prefix.as_query_key();
    let primary = self.primary_ref();
    RowIter::descendants_rev(primary.descendants_rev(q), primary.get(q))
  }

  /// Iterates over all rows whose primary key is `>= lower`, in ascending primary-key order.
  #[inline]
  pub fn iter_lower_bound<Q>(&self, lower: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range(self.primary_ref().seek_lower_bound(lower.as_query_key()))
  }

  /// Iterates over all rows whose primary key is `<= upper`, in descending primary-key order.
  #[inline]
  pub fn iter_reverse_lower_bound<Q>(
    &self,
    upper: &Q,
  ) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    RowIter::range_rev(
      self
        .primary_ref()
        .seek_reverse_lower_bound(upper.as_query_key()),
    )
  }

  /// Returns the row whose primary key is the longest prefix of `key` (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    self.primary_ref().get_ancestor(key.as_query_key())
  }

  /// Returns a shared reference to the underlying primary-key radix trie.
  #[inline]
  pub fn primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self.primary_ref()
  }

  /// Returns a shared reference to the table's typed secondary indexes.
  #[inline]
  pub fn indexes(&self) -> &Idx {
    self.indexes_ref()
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> Table<Row, Pk, Idx> {
  /// Opens a lazy single-threaded write transaction against this table.
  #[inline]
  pub fn txn(&self) -> TableTxn<Row, Pk, Idx>
  where
    Idx: Clone,
  {
    TableTxn {
      inner: Some(TxnInner::Clean(self.clone())),
      staging: TxnStaging::new(),
      invalidated: false,
    }
  }

  /// Fires watch notifications for any watch-capable secondary indexes that changed between
  /// `old` and `self`.
  ///
  /// The `Rc`-backed primary trie is watch-less, while `Idx` may contain watch-capable indexes.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  #[inline]
  pub fn notify_changes_since(&self, old: &Self) {
    self.indexes_ref().notify_changes_since(old.indexes_ref());
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> + Clone> SchemaTable
  for Table<Row, Pk, Idx>
{
  type Txn = TableTxn<Row, Pk, Idx>;

  #[inline]
  fn begin_table(&self) -> Self::Txn {
    self.txn()
  }

  #[inline]
  fn commit_table(txn: &mut Self::Txn) -> Self {
    txn.commit_in_place()
  }

  #[cfg(feature = "watch")]
  #[inline]
  fn notify_table_changes_since(&self, old: &Self) {
    self.notify_changes_since(old);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: Clone> Clone for Table<Row, Pk, Idx> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      primary: Some(self.primary_ref().clone()),
      indexes: Some(self.indexes_ref().clone()),
      _marker: PhantomData,
    }
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: CheapClone> CheapClone for Table<Row, Pk, Idx> {}

impl<Row, Pk: PrimaryKey<Row>, Idx: Default> Default for Table<Row, Pk, Idx> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

struct DeferredCleanup<Row, Pk: PrimaryKey<Row>, Idx> {
  _base_table: Option<Table<Row, Pk, Idx>>,
  deferred_roots: Vec<Radix<<Pk::Key as RadixKey>::Owned, Row>>,
  deferred_rows: Vec<Row>,
}

impl<Row, Pk: PrimaryKey<Row>, Idx> DeferredCleanup<Row, Pk, Idx> {
  #[inline]
  fn from_base(base_table: Table<Row, Pk, Idx>) -> Self {
    Self {
      _base_table: Some(base_table),
      deferred_roots: Vec::new(),
      deferred_rows: Vec::new(),
    }
  }

  #[inline]
  fn base_primary(&self) -> &Radix<<Pk::Key as RadixKey>::Owned, Row> {
    self
      ._base_table
      .as_ref()
      .expect("base table snapshot present")
      .primary_ref()
  }

  #[cfg(feature = "std")]
  #[inline]
  fn is_empty(&self) -> bool {
    self._base_table.is_none() && self.deferred_rows.is_empty() && self.deferred_roots.is_empty()
  }

  #[cfg(feature = "std")]
  #[cold]
  #[inline(never)]
  fn drop_non_empty(&mut self) {
    let mut first_panic = None;
    while let Some(row) = self.deferred_rows.pop() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(row));
    }
    while let Some(root) = self.deferred_roots.pop() {
      crate::catch_first_panic_leaf(&mut first_panic, || drop(root));
    }
    if let Some(base_table) = self._base_table.take() {
      crate::catch_first_panic_scoped(&mut first_panic, || drop(base_table));
    }
    if let Some(payload) = first_panic {
      crate::finish_drop_panic(payload);
    }
  }
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx> Drop for DeferredCleanup<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    if !self.is_empty() {
      self.drop_non_empty();
    }
  }
}

struct DirtyState<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
  indexes: Idx::Txn,
  cleanup: DeferredCleanup<Row, Pk, Idx>,
}

enum TxnInner<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> {
  Clean(Table<Row, Pk, Idx>),
  Dirty(DirtyState<Row, Pk, Idx>),
  Committed {
    _committed_primary: Radix<<Pk::Key as RadixKey>::Owned, Row>,
    _indexes: Option<Idx::Txn>,
    _cleanup: Option<DeferredCleanup<Row, Pk, Idx>>,
  },
}

/// Write transaction handle for an [`unsync::Table`](Table), lazily promoted on first mutation.
pub struct TableTxn<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk> = ()> {
  inner: Option<TxnInner<Row, Pk, Idx>>,
  staging: TxnStaging<Row, Idx::Txn>,
  /// Set while mutating primary and secondary indexes so a panic mid-mutation renders the
  /// transaction uncommittable without moving or dropping previously staged rows eagerly.
  invalidated: bool,
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn drop_txn_parts<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>>(
  inner: Option<TxnInner<Row, Pk, Idx>>,
  staging: &mut TxnStaging<Row, Idx::Txn>,
) {
  let mut first_panic = None;
  if let Some(inner) = inner {
    match inner {
      TxnInner::Clean(table) => {
        crate::catch_first_panic_scoped(&mut first_panic, || drop(table));
      }
      TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup,
      }) => {
        crate::catch_first_panic_leaf(&mut first_panic, || drop(primary));
        if core::mem::needs_drop::<Idx::Txn>() {
          crate::catch_first_panic_scoped(&mut first_panic, || Idx::__drop_txn_isolated(indexes));
        }
        crate::catch_first_panic_scoped(&mut first_panic, || drop(cleanup));
      }
      TxnInner::Committed {
        _committed_primary,
        _indexes,
        _cleanup,
      } => {
        crate::catch_first_panic_leaf(&mut first_panic, || drop(_committed_primary));
        if let Some(indexes) = _indexes
          && core::mem::needs_drop::<Idx::Txn>()
        {
          crate::catch_first_panic_scoped(&mut first_panic, || Idx::__drop_txn_isolated(indexes));
        }
        crate::catch_first_panic_scoped(&mut first_panic, || drop(_cleanup));
      }
    }
  }
  staging.drop_isolated(&mut first_panic, false, Idx::__drop_txn_isolated);
  if let Some(payload) = first_panic {
    crate::finish_drop_panic(payload);
  }
}

#[cfg(feature = "std")]
impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> Drop for TableTxn<Row, Pk, Idx> {
  #[inline]
  fn drop(&mut self) {
    if !core::mem::needs_drop::<Row>()
      && !core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>()
      && !core::mem::needs_drop::<Idx>()
      && !core::mem::needs_drop::<Idx::Txn>()
    {
      return;
    }
    if self.inner.is_none() && self.staging.is_empty() {
      return;
    }
    let inner = self.inner.take();
    drop_txn_parts(inner, &mut self.staging);
  }
}

impl<Row, Pk: PrimaryKey<Row>, Idx: TableIndex<Row, Pk>> TableTxn<Row, Pk, Idx> {
  /// Returns `true` if this table has been mutated in the current transaction.
  #[inline]
  pub const fn is_dirty(&self) -> bool {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      Some(TxnInner::Clean(_)) => false,
      Some(TxnInner::Dirty(_)) => true,
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the number of rows currently visible in this transaction.
  #[inline]
  pub const fn len(&self) -> usize {
    if self.invalidated {
      txn_invalidated();
    }
    match &self.inner {
      Some(TxnInner::Clean(table)) => table.len(),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.len(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns `true` if no rows are visible in this transaction.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Looks up a row by primary key using any compatible [`QueryKey`], reflecting staged
  /// uncommitted writes.
  #[inline]
  pub fn get<Q>(&self, pk: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.get(pk),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.get(pk.as_query_key()),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the row with the smallest primary key currently visible in this transaction.
  #[inline]
  pub fn first(&self) -> Option<&Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.first(),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.minimum().map(|(_, row)| row),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Iterates over every row currently visible in this transaction in ascending primary-key order.
  #[inline]
  pub fn iter(&self) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => RowIter::values(table.primary_ref().values()),
      Some(TxnInner::Dirty(dirty)) => RowIter::values(dirty.primary.values()),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Iterates over all rows currently visible in this transaction whose primary key starts with
  /// `prefix` (inclusive of exact matches), in ascending primary-key order.
  #[inline]
  pub fn iter_prefix<Q>(&self, prefix: &Q) -> RowIter<'_, <Pk::Key as RadixKey>::Owned, Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = prefix.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        RowIter::descendants(table.primary_ref().descendants_inclusive(q))
      }
      Some(TxnInner::Dirty(dirty)) => RowIter::descendants(dirty.primary.descendants_inclusive(q)),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  /// Returns the currently visible row whose primary key is the longest prefix of `key`
  /// (inclusive of exact match).
  #[inline]
  pub fn longest_prefix<Q>(&self, key: &Q) -> Option<&Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = key.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => table.primary_ref().get_ancestor(q),
      Some(TxnInner::Dirty(dirty)) => dirty.primary.get_ancestor(q),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  fn ensure_dirty_mut(&mut self) -> &mut DirtyState<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    if let Some(TxnInner::Clean(table)) = &self.inner {
      let primary = table.primary_ref().clone();
      let indexes = table.indexes_ref().begin();
      let Some(TxnInner::Clean(base_table)) = self.inner.take() else {
        unreachable!()
      };
      self.inner = Some(TxnInner::Dirty(DirtyState {
        primary,
        indexes,
        cleanup: DeferredCleanup::from_base(base_table),
      }));
    }
    match self.inner.as_mut() {
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        dirty
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
      Some(TxnInner::Clean(_)) => unreachable!(),
    }
  }

  fn promote_clean_with_staged_candidate(&mut self) {
    if self.invalidated {
      txn_invalidated();
    }
    let primary = match &self.inner {
      Some(TxnInner::Clean(table)) => table.primary_ref().clone(),
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
      Some(TxnInner::Dirty(_)) => unreachable!(),
    };
    let Some(TxnInner::Clean(base_table)) = self.inner.take() else {
      unreachable!()
    };
    let indexes = self
      .staging
      .pending_candidate
      .take()
      .expect("staged validation candidate");
    self.inner = Some(TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup: DeferredCleanup::from_base(base_table),
    }));
    self.invalidated = true;
  }

  /// Atomically inserts or replaces a row, keeping primary and all secondary indexes consistent.
  ///
  /// Runs read-only Phase 1 validation across every index before promoting a clean table or
  /// mutating any trie. On failure, the table stays clean if untouched, zero state is modified,
  /// and ownership of `row` is returned inside [`InsertError`].
  pub fn insert(&mut self, row: Row) -> Result<Option<Row>, InsertError<Row>>
  where
    Row: CheapClone,
  {
    self.staging.stage_row(row);
    if self.invalidated {
      txn_invalidated();
    }
    let pk_owned: Vec<<Pk::Key as RadixKey>::Owned> = {
      let row_ref = self
        .staging
        .pending_row
        .as_ref()
        .expect("staged incoming row");
      let pk = Pk::extract(row_ref);
      pk.components().map(Pk::Key::to_owned).collect()
    };
    let (has_pending_candidate, is_update) = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        if Idx::SUPPORTS_CLEAN_VALIDATION {
          let row_ref = self
            .staging
            .pending_row
            .as_ref()
            .expect("staged incoming row");
          let res = match table.primary_ref().get(pk_owned.as_slice()) {
            Some(old) => table
              .indexes_ref()
              .validate_update_clean(&pk_owned, old, row_ref)
              .map(|()| (false, true)),
            None => table
              .indexes_ref()
              .validate_insert_clean(&pk_owned, row_ref)
              .map(|()| (false, false)),
          };
          match res {
            Ok(outcome) => outcome,
            Err(kind) => {
              drop(pk_owned);
              return Err(InsertError::new(self.staging.take_pending_row(), kind));
            }
          }
        } else {
          let candidate = table.indexes_ref().begin();
          self.staging.stage_candidate(candidate);
          let cand_ref = self
            .staging
            .pending_candidate
            .as_ref()
            .expect("staged validation candidate");
          let row_ref = self
            .staging
            .pending_row
            .as_ref()
            .expect("staged incoming row");
          let res = match table.primary_ref().get(pk_owned.as_slice()) {
            Some(old) => {
              Idx::validate_update(cand_ref, &pk_owned, old, row_ref).map(|()| (true, true))
            }
            None => Idx::validate_insert(cand_ref, &pk_owned, row_ref).map(|()| (true, false)),
          };
          match res {
            Ok(outcome) => outcome,
            Err(kind) => {
              self.staging.defer_pending_candidate();
              drop(pk_owned);
              return Err(InsertError::new(self.staging.take_pending_row(), kind));
            }
          }
        }
      }
      Some(TxnInner::Dirty(dirty)) => {
        let row_ref = self
          .staging
          .pending_row
          .as_ref()
          .expect("staged incoming row");
        let res = match dirty.primary.get(pk_owned.as_slice()) {
          Some(old) => {
            Idx::validate_update(&dirty.indexes, &pk_owned, old, row_ref).map(|()| (false, true))
          }
          None => Idx::validate_insert(&dirty.indexes, &pk_owned, row_ref).map(|()| (false, false)),
        };
        match res {
          Ok(outcome) => outcome,
          Err(kind) => {
            drop(pk_owned);
            return Err(InsertError::new(self.staging.take_pending_row(), kind));
          }
        }
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };

    if has_pending_candidate {
      self.promote_clean_with_staged_candidate();
    } else {
      let _ = self.ensure_dirty_mut();
    }
    let Some(TxnInner::Dirty(DirtyState {
      primary, indexes, ..
    })) = self.inner.as_mut()
    else {
      unreachable!()
    };
    let new_ref = self
      .staging
      .pending_row
      .as_ref()
      .expect("staged incoming row");
    if is_update {
      let old_ref = primary
        .get(pk_owned.as_slice())
        .expect("validated existing row present");
      Idx::apply_update(indexes, &pk_owned, old_ref, new_ref);
    } else {
      Idx::apply_insert(indexes, &pk_owned, new_ref);
    }
    let row = self.staging.take_pending_row();
    let displaced = primary.insert(pk_owned.as_slice(), row);
    if core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>()
      && let Some(old_row) = displaced
    {
      self.staging.stage_row(old_row);
      drop(pk_owned);
      self.invalidated = false;
      return Ok(Some(self.staging.take_pending_row()));
    }
    drop(pk_owned);
    self.invalidated = false;
    Ok(displaced)
  }

  /// Removes the row identified by `pk` from the primary and all secondary indexes.
  pub fn remove<Q>(&mut self, pk: &Q) -> Option<Row>
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let pk = pk.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        table.primary_ref().get(pk)?;
      }
      Some(TxnInner::Dirty(dirty)) => {
        dirty.primary.get(pk)?;
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
    let _ = self.ensure_dirty_mut();
    let Some(TxnInner::Dirty(DirtyState {
      primary,
      indexes,
      cleanup,
    })) = self.inner.as_mut()
    else {
      unreachable!()
    };
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let staged_via_prefix = if needs_root_defer
      && let Some(cur) = primary.get(pk)
      && primary.descendants_inclusive(pk).nth(1).is_none()
    {
      let retained = cleanup
        .deferred_roots
        .last()
        .unwrap_or_else(|| cleanup.base_primary())
        .get(pk)
        .is_some_and(|orig| core::ptr::eq(orig, cur));
      let old_row = cur.cheap_clone();
      self.staging.stage_row(old_row);
      if !retained {
        cleanup.deferred_roots.push(primary.clone());
      }
      let _ = primary.delete_prefix(pk);
      true
    } else {
      false
    };
    if staged_via_prefix {
      if Idx::NEEDS_PER_ROW_REMOVE {
        let old_ref = self
          .staging
          .pending_row
          .as_ref()
          .expect("staged removed row");
        let old_pk: Vec<<Pk::Key as RadixKey>::Owned> = {
          let extracted = Pk::extract(old_ref);
          extracted.components().map(Pk::Key::to_owned).collect()
        };
        Idx::remove(indexes, &old_pk, old_ref);
        drop(old_pk);
      }
      self.invalidated = false;
      return Some(self.staging.take_pending_row());
    }
    let old = primary.remove(pk);
    if Idx::NEEDS_PER_ROW_REMOVE
      && let Some(old_row) = old
    {
      let old_ref = self.staging.stage_row(old_row);
      let old_pk: Vec<<Pk::Key as RadixKey>::Owned> = {
        let extracted = Pk::extract(old_ref);
        extracted.components().map(Pk::Key::to_owned).collect()
      };
      Idx::remove(indexes, &old_pk, old_ref);
      drop(old_pk);
      self.invalidated = false;
      return Some(self.staging.take_pending_row());
    }
    self.invalidated = false;
    old
  }

  /// Removes every row whose primary key starts with `prefix` (inclusive of exact matches) from
  /// the primary and all secondary indexes, returning the number of rows removed.
  ///
  /// Keeps a clean table clean if no rows match `prefix`.
  pub fn remove_prefix<Q>(&mut self, prefix: &Q) -> usize
  where
    Q: QueryKey<Pk::Key> + ?Sized,
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let q = prefix.as_query_key();
    match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        if table
          .primary_ref()
          .descendants_inclusive(q)
          .next()
          .is_none()
        {
          return 0;
        }
      }
      Some(TxnInner::Dirty(dirty)) => {
        if dirty.primary.descendants_inclusive(q).next().is_none() {
          return 0;
        }
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let removed_count = if !Idx::NEEDS_PER_ROW_REMOVE {
      if needs_root_defer {
        cleanup.deferred_roots.push(primary.clone());
      }
      primary.delete_prefix(q)
    } else {
      let snap = primary.clone();
      let mut pk_buf = Vec::new();
      if needs_root_defer {
        cleanup.deferred_roots.push(snap);
        let snap_ref = cleanup
          .deferred_roots
          .last()
          .expect("just pushed pre-prefix snapshot");
        for old in snap_ref.descendants_inclusive(q) {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      } else {
        for old in snap.descendants_inclusive(q) {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      }
      primary.delete_prefix(q)
    };
    self.invalidated = false;
    removed_count
  }

  /// Removes every row matching `predicate` from the primary and all secondary indexes, returning
  /// the number of rows removed.
  ///
  /// Keeps a clean table clean if no rows match `predicate`.
  pub fn remove_where(&mut self, predicate: impl FnMut(&Row) -> bool) -> usize
  where
    Row: CheapClone,
  {
    if self.invalidated {
      txn_invalidated();
    }
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    let mut selected_ordinals = Vec::new();
    let collect_ordinals = Idx::NEEDS_PER_ROW_REMOVE.then_some(&mut selected_ordinals);
    let plan = match self.inner.as_ref() {
      Some(TxnInner::Clean(table)) => {
        plan_removals::<Row, Pk>(table.primary_ref().values(), predicate, collect_ordinals)
      }
      Some(TxnInner::Dirty(dirty)) => {
        plan_removals::<Row, Pk>(dirty.primary.values(), predicate, collect_ordinals)
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    };
    match plan {
      RemovalPlan::Empty => 0,
      RemovalPlan::RemoveAll => {
        let DirtyState {
          primary,
          indexes,
          cleanup,
        } = self.ensure_dirty_mut();
        let count = primary.len();
        let old_snap = core::mem::replace(primary, Radix::new());
        if needs_root_defer {
          cleanup.deferred_roots.push(old_snap);
          if Idx::NEEDS_PER_ROW_REMOVE {
            let old_snap_ref = cleanup
              .deferred_roots
              .last()
              .expect("just pushed pre-remove snapshot");
            let mut pk_buf = Vec::new();
            for old in old_snap_ref.values() {
              pk_buf.clear();
              {
                let extracted = Pk::extract(old);
                pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
              }
              Idx::remove(indexes, &pk_buf, old);
            }
          }
        } else if Idx::NEEDS_PER_ROW_REMOVE {
          let mut pk_buf = Vec::new();
          for old in old_snap.values() {
            pk_buf.clear();
            {
              let extracted = Pk::extract(old);
              pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
            }
            Idx::remove(indexes, &pk_buf, old);
          }
        }
        self.invalidated = false;
        count
      }
      RemovalPlan::Ops(ops) => {
        let DirtyState {
          primary,
          indexes,
          cleanup,
        } = self.ensure_dirty_mut();
        if needs_root_defer || Idx::NEEDS_PER_ROW_REMOVE {
          let snap = primary.clone();
          if needs_root_defer {
            cleanup.deferred_roots.push(snap);
            if Idx::NEEDS_PER_ROW_REMOVE {
              let snap_ref = cleanup
                .deferred_roots
                .last()
                .expect("just pushed pre-remove snapshot");
              remove_selected_from_indexes::<Row, Pk, Idx>(
                indexes,
                snap_ref.values(),
                &selected_ordinals,
              );
            }
          } else {
            remove_selected_from_indexes::<Row, Pk, Idx>(
              indexes,
              snap.values(),
              &selected_ordinals,
            );
          }
        }
        let mut removed = 0;
        ops.for_each_op(|key, exact| {
          if exact {
            // Mixed subtree (selected node with surviving descendants): `iradix 0.3` lacks a
            // non-cloning exact-node deletion; switch once `iradix::delete_exact` lands.
            if let Some(old) = primary.remove(key) {
              if core::mem::needs_drop::<Row>() {
                cleanup.deferred_rows.push(old);
              }
              removed += 1;
            }
          } else {
            removed += primary.delete_prefix(key);
          }
        });
        drop(ops);
        self.invalidated = false;
        removed
      }
    }
  }

  /// Removes every row from the primary and all secondary indexes, returning the number of rows
  /// removed.
  ///
  /// Keeps an already-empty clean table clean.
  pub fn clear(&mut self) -> usize
  where
    Row: CheapClone,
  {
    if self.is_empty() {
      return 0;
    }
    let DirtyState {
      primary,
      indexes,
      cleanup,
    } = self.ensure_dirty_mut();
    let old_snap = core::mem::replace(primary, Radix::new());
    let removed_count = old_snap.len();
    let needs_root_defer =
      core::mem::needs_drop::<Row>() || core::mem::needs_drop::<<Pk::Key as RadixKey>::Owned>();
    if needs_root_defer {
      cleanup.deferred_roots.push(old_snap);
      if Idx::NEEDS_PER_ROW_REMOVE {
        let old_snap_ref = cleanup
          .deferred_roots
          .last()
          .expect("just pushed pre-clear snapshot");
        let mut pk_buf = Vec::new();
        for old in old_snap_ref.values() {
          pk_buf.clear();
          {
            let extracted = Pk::extract(old);
            pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
          }
          Idx::remove(indexes, &pk_buf, old);
        }
      }
    } else if Idx::NEEDS_PER_ROW_REMOVE {
      let mut pk_buf = Vec::new();
      for old in old_snap.values() {
        pk_buf.clear();
        {
          let extracted = Pk::extract(old);
          pk_buf.extend(extracted.components().map(Pk::Key::to_owned));
        }
        Idx::remove(indexes, &pk_buf, old);
      }
    }
    self.invalidated = false;
    removed_count
  }

  /// Commits staged mutations into the next immutable [`Table`], returning the original untouched
  /// if no writes occurred.
  #[inline]
  pub fn commit(self) -> Table<Row, Pk, Idx> {
    #[cfg(feature = "std")]
    let _pause = crate::DropScopePauseGuard::enter();
    self.commit_inner()
  }

  #[inline]
  fn commit_inner(mut self) -> Table<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
        #[cfg(feature = "std")]
        if !self.staging.is_empty() {
          let mut first_panic = None;
          self
            .staging
            .drop_isolated(&mut first_panic, true, Idx::__drop_txn_isolated);
          if let Some(payload) = first_panic {
            let mut resume = Some(payload);
            crate::catch_first_panic_scoped(&mut resume, || drop(table));
            std::panic::resume_unwind(resume.expect("first panic payload preserved"));
          }
        }
        table
      }
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        let committed_indexes = Idx::commit(&mut dirty.indexes);
        let Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup,
        })) = self.inner.take()
        else {
          unreachable!()
        };
        let committed = Table {
          primary: Some(primary),
          indexes: Some(committed_indexes),
          _marker: PhantomData,
        };
        #[cfg(feature = "std")]
        {
          let mut first_panic = None;
          if core::mem::needs_drop::<Idx::Txn>() {
            crate::catch_first_panic_scoped_explicit(&mut first_panic, || {
              Idx::__drop_txn_isolated(indexes)
            });
          }
          crate::catch_first_panic_scoped_explicit(&mut first_panic, || drop(cleanup));
          self
            .staging
            .drop_isolated(&mut first_panic, true, Idx::__drop_txn_isolated);
          self.invalidated = false;
          if let Some(payload) = first_panic {
            let mut resume = Some(payload);
            crate::catch_first_panic_scoped(&mut resume, || drop(committed));
            std::panic::resume_unwind(resume.expect("first panic payload preserved"));
          }
        }
        #[cfg(not(feature = "std"))]
        {
          let _cleanup = cleanup;
          let _indexes = indexes;
          self.invalidated = false;
        }
        committed
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }

  #[inline]
  pub(crate) fn commit_in_place(&mut self) -> Table<Row, Pk, Idx> {
    if self.invalidated {
      txn_invalidated();
    }
    match self.inner.as_mut() {
      Some(TxnInner::Clean(_)) => {
        self.invalidated = true;
        let Some(TxnInner::Clean(table)) = self.inner.take() else {
          unreachable!()
        };
        let committed_primary = table.primary_ref().clone();
        self.inner = Some(TxnInner::Committed {
          _committed_primary: committed_primary,
          _indexes: None,
          _cleanup: None,
        });
        self.invalidated = false;
        table
      }
      Some(TxnInner::Dirty(dirty)) => {
        self.invalidated = true;
        let committed_indexes = Idx::commit(&mut dirty.indexes);
        let Some(TxnInner::Dirty(DirtyState {
          primary,
          indexes,
          cleanup,
        })) = self.inner.take()
        else {
          unreachable!()
        };
        let retained_primary = primary.clone();
        let committed = Table {
          primary: Some(primary),
          indexes: Some(committed_indexes),
          _marker: PhantomData,
        };
        self.inner = Some(TxnInner::Committed {
          _committed_primary: retained_primary,
          _indexes: Some(indexes),
          _cleanup: Some(cleanup),
        });
        self.invalidated = false;
        committed
      }
      Some(TxnInner::Committed { .. }) | None => txn_committed(),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn repeated_intra_txn_terminal_table_removals_reuse_latest_deferred_snapshot() {
    #[cfg(miri)]
    const COUNT: u64 = 32;
    #[cfg(not(miri))]
    const COUNT: u64 = 128;

    struct ArcU64Pk;
    impl PrimaryKey<std::sync::Arc<u64>> for ArcU64Pk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &std::sync::Arc<u64>) -> Self::Ref<'_> {
        row
      }
    }

    let tbl = Table::<std::sync::Arc<u64>, ArcU64Pk>::new();
    let mut txn = tbl.txn();
    for i in 0..COUNT {
      assert!(txn.insert(std::sync::Arc::new(i)).unwrap().is_none());
    }
    for i in 0..COUNT {
      assert!(txn.remove(&i).is_some());
    }
    match txn.inner.as_ref() {
      Some(TxnInner::Dirty(dirty)) => {
        assert!(dirty.primary.is_empty());
        assert_eq!(dirty.cleanup.deferred_roots.len(), 1);
      }
      _ => panic!("expected dirty unsync table transaction"),
    }
  }
}
