/// A multi-table database state snapshot managed by [`Radex`](crate::unsync::Radex).
///
/// Implement `Schema` on a user-defined struct whose fields are [`Table`](crate::Table)s.
/// Cloning a `Schema` is expected to be `O(1)` via structural sharing of the underlying
/// `iradix` tries.
pub trait Schema: Clone + Send + Sync + 'static {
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
