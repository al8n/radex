/// A multi-table database state snapshot managed by `sync::Radex` (with the `std` feature) or
/// [`unsync::Radex`](crate::unsync::Radex).
///
/// Implement `Schema` on a user-defined struct whose fields are [`Table`](crate::Table)s (or
/// derive it with `#[derive(Schema)]` when the `derive` feature is enabled). No `Send`, `Sync`,
/// `'static`, or `Clone` supertraits are imposed here; concurrency and snapshot-cloning bounds
/// live only on the specific [`Radex`](crate::unsync::Radex) operations that require them.
pub trait Schema {
  /// Working transaction state opened for a single writer.
  ///
  /// Per-table [`TableTxn`](crate::TableTxn)s are lazy by default, so untouched tables incur
  /// zero copy-on-write or watch-notification overhead on commit.
  type Txn;

  /// Opens a working write transaction against this snapshot.
  fn begin(&self) -> Self::Txn;

  /// Finalizes the working write transaction into the next immutable snapshot.
  ///
  /// Takes `txn` by mutable reference so displaced rows, pre-deletion snapshots, and an `O(1)`
  /// clone of any committed tables stay owned by `txn` until the outer database wrapper drops
  /// `txn` strictly after releasing its writer lock (both on normal commit and on panic).
  ///
  /// This performs the **commit** phase only and must not fire watch notifications;
  /// [`notify_changes_since`](Self::notify_changes_since) is called after publication.
  fn commit(txn: &mut Self::Txn) -> Self;

  /// Fires watch notifications for every table and index that changed between `old` and `self`.
  ///
  /// Called strictly **after** `self` has been atomically published as the live snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);

  #[doc(hidden)]
  #[inline]
  fn __drop_txn_isolated(txn: Self::Txn) {
    drop(txn);
  }
}

/// Bridge trait implemented by [`Table`](crate::Table) (and any custom sub-schema) so
/// `#[derive(Schema)]` can drive fields uniformly, including through type aliases.
pub trait SchemaTable {
  /// Per-table transaction handle.
  type Txn;

  /// Opens a per-table transaction against this table snapshot.
  fn begin_table(&self) -> Self::Txn;

  /// Finalizes the per-table transaction into the next immutable table snapshot, retaining any
  /// displaced rows and pre-deletion snapshots inside `txn` until `txn` is dropped after unlock.
  fn commit_table(txn: &mut Self::Txn) -> Self;

  /// Fires watch notifications for changes between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_table_changes_since(&self, old: &Self);

  #[doc(hidden)]
  #[inline]
  fn __drop_txn_isolated(txn: Self::Txn) {
    drop(txn);
  }
}
