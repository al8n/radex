# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0] - Unreleased

### Breaking Changes

- Raised MSRV to Rust `1.100` to adopt the stabilized `core::alloc::Allocator` API.
- Upgraded `iradix` to `0.5`, removed the obsolete `triomphe` feature, and separated independent
  `std` and `alloc` feature tiers.
- Replaced `sdd` epoch-based reclamation with an `Arc`/`RwLock`-backed versioned root in
  `radex::sync` (zero `unsafe` code, no `sdd` runtime dependency) and gave `radex::unsync` the
  same handle shape (`Rc`/`RefCell`/`Cell`):
  - `Radex<S>` (`sync` and `unsync`) is now a cheaply `Clone` handle; `unsync::Radex::new` is no
    longer `const` and no longer requires `S: Clone`; `sync::Radex::{new, Default}` and
    `sync::Txn::commit` no longer require `S: Send + 'static`.
  - Removed `sync::Radex::read` and `sync::ReadGuard`; added `Radex::reader() -> Reader<S>`
    (`Reader::read(&mut self) -> &Snapshot<S>`, `Reader::release(&mut self)`) in both halves.
  - `unsync::Radex::snapshot()` and `unsync::Txn::commit()` now return `unsync::Snapshot<S>`
    (with `version() -> u64` in both halves); `Txn::base()` now returns `&Snapshot<S>`.
  - `sync::Radex::write()` now panics instead of deadlocking when called twice on the same thread;
    added `sync::Radex::try_write() -> Option<Txn<'_, S>>`.
  - Added `unsync::Txn::try_commit(self) -> Result<Snapshot<S>, Stale>` and `unsync::Stale`.
  - Untouched transactions (never mutably dereferenced) no longer publish, advance the version
    number, or become/make overlapping `unsync` transactions stale while still running deferred
    callbacks.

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
- Replaced `sdd_vs_arc_swap` with the `root` Criterion benchmark comparing `reader`, `snapshot`,
  `sdd_guard`, `arc_swap_guard`, and `arc_swap_load_full` across quiet, continuous-writer,
  1 kHz-writer, and first-read-after-publish workloads.

### Changed

- Eliminated clone-then-reallocate on shared `Small` bucket copy-on-write mutations by
  pre-sizing the replacement vector in a single pass.
- Switched index-free `TableTxn::remove_where` exact-node deletions to `iradix 0.5`'s
  non-cloning `delete_exact`.

## [0.1.0]

- Initial workspace scaffold (`radex` + `radex-derive`): `Bucket`, `OwnedKey`, `PrimaryKey`,
  `KeyExtractor`, `MultiKeyExtractor`, `TableIndex`, `UniqueIndex`, `SecondaryIndex`, `MultiIndex`,
  `Table`, lazy `TableTxn`, `Schema`, `sync::{Radex, Txn}`, and `unsync::{Radex, Txn}`.
