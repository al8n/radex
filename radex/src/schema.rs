/// A multi-table database state snapshot managed by `sync::Radex` (with the `std` feature) or
/// [`unsync::Radex`](crate::unsync::Radex).
///
/// Implement `Schema` on a user-defined struct whose fields are [`Table`](crate::Table)s.
/// No `Send`, `Sync`, `'static`, or `Clone` supertraits are imposed here; concurrency and
/// snapshot-cloning bounds live only on the specific [`Radex`](crate::unsync::Radex) operations
/// that require them.
pub trait Schema {
  /// Working transaction state opened for a single writer.
  ///
  /// Wrap per-table transactions in [`LazyTableTxn`](crate::LazyTableTxn) so untouched tables
  /// incur zero copy-on-write or watch-notification overhead on commit.
  type Txn;

  /// Opens a working write transaction against this snapshot.
  fn begin(&self) -> Self::Txn;

  /// Finalizes the working write transaction into the next immutable snapshot.
  ///
  /// This performs the **commit** phase only and must not fire watch notifications;
  /// [`notify_changes_since`](Self::notify_changes_since) is called after publication.
  fn commit(txn: Self::Txn) -> Self;

  /// Fires watch notifications for every table and index that changed between `old` and `self`.
  ///
  /// Called strictly **after** `self` has been atomically published as the live snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}
