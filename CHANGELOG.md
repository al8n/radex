# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0] - Unreleased

### Breaking Changes

- Raised MSRV to Rust `1.100` to adopt the stabilized `core::alloc::Allocator` API.
- Upgraded `iradix` to `0.5`, removed the obsolete `triomphe` feature, and separated independent
  `std` and `alloc` feature tiers.
- Replaced `arc-swap` with epoch-based reclamation (`sdd 4.x`) inside `radex::sync::Radex` (with
  zero `sdd` types exposed in `radex`'s public API):
  - `sync::Radex::read(&self)` now returns `ReadGuard<'_, S>` (`!Send + !Sync`, zero root
    refcount atomics on hot short reads).
  - Added `sync::Radex::snapshot(&self) -> Snapshot<S>` (`O(1)` owned snapshot, `Send + Sync`
    when `S: Send + Sync`, for long-lived and cross-`.await` reads).
  - `sync::Txn::commit(self)` now returns `Snapshot<S>`.
  - `sync::Radex::{new, Default}` and `sync::Txn::commit` now require `S: Send + 'static` for
    deferred cross-thread epoch reclamation.

### Added

- Propagated `A: Allocator = Global` across `Table`, `TableTxn`, `Bucket`, `BucketIter`,
  `UniqueIndex`, `UniqueIndexTxn`, `SecondaryIndex`, `SecondaryIndexTxn`, `MultiIndex`,
  `MultiIndexTxn`, `RowIter`, `ExactBucketIter`, and `BucketedIter` (both `sync` and `unsync`)
  with `new_in` / `with_indexes_in` / `single_in` constructors and `allocator(&self) -> &A`.
- Added allocator-aware strong-only bucket storage owners so custom allocators propagate through
  all `Bucket` tiers (`Single`, `Small`, and `Tree`) with zero hidden `Global` allocations.
- Preserved generic parameter defaults (such as `<A: Allocator = Global>`) on generated `*Txn`
  structs in `#[derive(Schema)]` and `#[derive(TableIndex)]`.
- Re-exported `iradix::BorrowedKey` and `iradix::BorrowedKeyIter` at the crate root, adopted
  `iradix 0.5`'s `Clone`/`Debug` and specialized `size_hint`/`count`/`last`/`fold`/`rfold`
  iterator methods across `RowIter`, `BucketedIter`, `ExactBucketIter`, and `BucketIter`, added
  `TableTxn::last()`, and implemented `IntoIterator` for `&Table`, `&TableTxn`, `&UniqueIndex`,
  `&SecondaryIndex`, and `&MultiIndex` (both `sync` and `unsync`).
- Added a head-to-head `sdd` vs `arc-swap` multi-threaded Criterion benchmark (`sdd_vs_arc_swap`).

### Changed

- Eliminated clone-then-reallocate on shared `Small` bucket copy-on-write mutations by
  pre-sizing the replacement vector in a single pass.
- Switched index-free `TableTxn::remove_where` exact-node deletions to `iradix 0.5`'s
  non-cloning `delete_exact`.
- A key of a secondary or multi index stays the one that was stored first, as in the maps of the
  standard library. Before, a later row with an equal key could put its own in the place.

## [0.1.0]

- Initial workspace scaffold (`radex` + `radex-derive`): `Bucket`, `OwnedKey`, `PrimaryKey`,
  `KeyExtractor`, `MultiKeyExtractor`, `TableIndex`, `UniqueIndex`, `SecondaryIndex`, `MultiIndex`,
  `Table`, lazy `TableTxn`, `Schema`, `sync::{Radex, Txn}`, and `unsync::{Radex, Txn}`.
