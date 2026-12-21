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
  /// This performs the **commit** phase only and must not fire watch notifications;
  /// [`notify_changes_since`](Self::notify_changes_since) is called after publication.
  fn commit(txn: Self::Txn) -> Self;

  /// Returns `true` if any table inside `txn` was poisoned by an earlier panic during mutation.
  ///
  /// Checked by reference before [`commit_with_cleanup`](Self::commit_with_cleanup) consumes
  /// `txn`, allowing the database wrapper to release any writer lock before dropping retained
  /// staged rows. Manual implementations wrapping [`TableTxn`](crate::TableTxn) should delegate
  /// to [`SchemaTable::is_table_txn_poisoned`]; `#[derive(Schema)]` generates this automatically.
  #[inline]
  fn is_txn_poisoned(_txn: &Self::Txn) -> bool {
    false
  }

  /// Finalizes `txn` into the next immutable snapshot and passes it to `publish`, keeping any
  /// displaced rows and detached trie snapshots alive until after `publish` returns.
  ///
  /// `sync::Radex` releases its writer lock inside `publish` before returning, ensuring row
  /// destructors never run while the writer lock is held. Manual implementations wrapping
  /// [`TableTxn`](crate::TableTxn) should delegate to [`SchemaTable::commit_table_with_cleanup`];
  /// `#[derive(Schema)]` generates this automatically.
  #[inline]
  fn commit_with_cleanup<R>(txn: Self::Txn, publish: impl FnOnce(Self) -> R) -> R
  where
    Self: Sized,
  {
    publish(Self::commit(txn))
  }

  /// Fires watch notifications for every table and index that changed between `old` and `self`.
  ///
  /// Called strictly **after** `self` has been atomically published as the live snapshot.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_changes_since(&self, old: &Self);
}

/// Bridge trait implemented by [`Table`](crate::Table) (and any custom sub-schema) so
/// `#[derive(Schema)]` can drive fields uniformly, including through type aliases.
pub trait SchemaTable {
  /// Per-table transaction handle.
  type Txn;

  /// Opens a per-table transaction against this table snapshot.
  fn begin_table(&self) -> Self::Txn;

  /// Finalizes the per-table transaction into the next immutable table snapshot.
  fn commit_table(txn: Self::Txn) -> Self;

  /// Returns `true` if `txn` was poisoned by an earlier panic during mutation.
  #[inline]
  fn is_table_txn_poisoned(_txn: &Self::Txn) -> bool {
    false
  }

  /// Finalizes `txn` into the next immutable table snapshot and passes it to `publish`, keeping
  /// any displaced rows and detached trie snapshots alive until after `publish` returns.
  #[inline]
  fn commit_table_with_cleanup<R>(txn: Self::Txn, publish: impl FnOnce(Self) -> R) -> R
  where
    Self: Sized,
  {
    publish(Self::commit_table(txn))
  }

  /// Fires watch notifications for changes between `old` and `self`.
  #[cfg(feature = "watch")]
  #[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
  fn notify_table_changes_since(&self, old: &Self);
}
