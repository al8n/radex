use core::{
  alloc::{AllocError, Allocator, GlobalAlloc, Layout},
  cell::Cell,
  ptr::NonNull,
  sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use std::{alloc::System, sync::Arc};

use radex::{
  Bucket, CheapClone, Error, KeyExtractor, MultiIndex, MultiKeyExtractor, OwnedKey, PrimaryKey,
  SecondaryIndex, Table, UniqueIndex, unsync,
};

thread_local! {
  static TRACK_DEPTH: Cell<usize> = const { Cell::new(0) };
  static GLOBAL_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: TrackingGlobal = TrackingGlobal;

struct TrackingGlobal;

fn record_global_alloc() {
  if TRACK_DEPTH.try_with(Cell::get).unwrap_or(0) != 0 {
    let _ = GLOBAL_ALLOCS.try_with(|calls| calls.set(calls.get().wrapping_add(1)));
  }
}

// SAFETY: Every request forwards unmodified to `System`. The counters use only const-initialized,
// destructor-free thread locals and never allocate.
unsafe impl GlobalAlloc for TrackingGlobal {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    record_global_alloc();
    // SAFETY: Caller supplies a valid nonzero layout.
    unsafe { System.alloc(layout) }
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    record_global_alloc();
    // SAFETY: Caller supplies a valid nonzero layout.
    unsafe { System.alloc_zeroed(layout) }
  }

  unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    record_global_alloc();
    // SAFETY: `ptr` belongs to `System` and caller guarantees `size` fits.
    unsafe { System.realloc(ptr, layout, size) }
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    // SAFETY: Every global allocation originates from `System`.
    unsafe { System.dealloc(ptr, layout) }
  }
}

fn assert_zero_global_allocs(run: impl FnOnce()) {
  struct Scope;
  impl Drop for Scope {
    fn drop(&mut self) {
      TRACK_DEPTH.set(TRACK_DEPTH.get() - 1);
    }
  }

  if TRACK_DEPTH.get() == 0 {
    GLOBAL_ALLOCS.set(0);
  }
  TRACK_DEPTH.set(TRACK_DEPTH.get() + 1);
  let guard = Scope;
  run();
  drop(guard);
  assert_eq!(GLOBAL_ALLOCS.get(), 0);
}

#[derive(Default)]
struct Counts {
  alloc_calls: AtomicUsize,
  dealloc_calls: AtomicUsize,
  live_allocs: AtomicUsize,
  live_bytes: AtomicUsize,
}

#[derive(Clone, Default)]
struct CountingAlloc {
  counts: Arc<Counts>,
  _state: [u64; 4],
}

impl CountingAlloc {
  fn alloc_calls(&self) -> usize {
    self.counts.alloc_calls.load(Relaxed)
  }

  fn assert_empty(&self) {
    let allocated = self.counts.alloc_calls.load(Relaxed);
    assert!(allocated > 0);
    assert_eq!(self.counts.dealloc_calls.load(Relaxed), allocated);
    assert_eq!(self.counts.live_allocs.load(Relaxed), 0);
    assert_eq!(self.counts.live_bytes.load(Relaxed), 0);
    assert_eq!(Arc::strong_count(&self.counts), 1);
  }

  fn assert_same(&self, other: &Self) {
    assert!(Arc::ptr_eq(&self.counts, &other.counts));
  }
}

// SAFETY: Clones share counters and delegate to `System` directly, keeping tracked allocations
// outside the global allocator path.
unsafe impl Allocator for CountingAlloc {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let block = System.allocate(layout)?;
    self.counts.alloc_calls.fetch_add(1, Relaxed);
    self.counts.live_allocs.fetch_add(1, Relaxed);
    self.counts.live_bytes.fetch_add(layout.size(), Relaxed);
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: Caller returns a live `System` allocation and matching layout.
    unsafe { System.deallocate(ptr, layout) };
    self.counts.dealloc_calls.fetch_add(1, Relaxed);
    self.counts.live_allocs.fetch_sub(1, Relaxed);
    self.counts.live_bytes.fetch_sub(layout.size(), Relaxed);
  }
}

struct NoCloneAlloc;

// SAFETY: Stateless delegating allocator forwarding directly to `System`.
unsafe impl Allocator for NoCloneAlloc {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    System.allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: Caller returns a live `System` allocation and matching layout.
    unsafe { System.deallocate(ptr, layout) }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
  id: u64,
  code: u64,
  group: u64,
  tag_base: u64,
  tag_count: u8,
}

impl CheapClone for Record {}

struct RecordId;

impl PrimaryKey<Record> for RecordId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &Record) -> Self::Ref<'_> {
    &row.id
  }
}

struct ByCode;

impl KeyExtractor<Record> for ByCode {
  const NAME: &'static str = "records.code";
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &Record) -> Option<Self::Ref<'_>> {
    Some(&row.code)
  }
}

struct ByGroup;

impl KeyExtractor<Record> for ByGroup {
  const NAME: &'static str = "records.group";
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &Record) -> Option<Self::Ref<'_>> {
    Some(&row.group)
  }
}

struct TagIter {
  base: u64,
  idx: u8,
  total: u8,
}

impl Iterator for TagIter {
  type Item = OwnedKey<u64>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.idx >= self.total {
      return None;
    }
    // Emit duplicates for the first few keys so `OwnedKeySet` exercises deduplication both below
    // and above its linear-scan threshold (16 unique keys).
    let unique_span = (self.total / 2).max(1);
    let key = self.base + u64::from(self.idx % unique_span);
    self.idx += 1;
    Some(OwnedKey(key))
  }
}

struct ByTags;

impl MultiKeyExtractor<Record> for ByTags {
  const NAME: &'static str = "records.tags";
  type Key = u64;
  type Ref<'a> = OwnedKey<u64>;
  type Iter<'a> = TagIter;

  fn extract(row: &Record) -> Self::Iter<'_> {
    TagIter {
      base: row.tag_base,
      idx: 0,
      total: row.tag_count,
    }
  }
}

struct U64Pk;

impl PrimaryKey<u64> for U64Pk {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &u64) -> Self::Ref<'_> {
    row
  }
}

macro_rules! check_bucket_allocator_lifecycle {
  ($bucket_ty:ty) => {{
    let alloc = CountingAlloc::default();
    let tree_target: u64 = if cfg!(miri) { 80 } else { 160 };

    assert_zero_global_allocs(|| {
      let mut b = <$bucket_ty>::single_in(10u64, alloc.clone());
      alloc.assert_same(b.allocator());
      assert_eq!(alloc.alloc_calls(), 0);
      assert_eq!(b.len(), 1);
      assert_eq!(b.get::<U64Pk, _>(&10u64), Some(&10));

      // Promote `Single` -> `Small`.
      for i in 1..8u64 {
        let key = (i + 1) * 10;
        b = b.insert::<U64Pk, _>(&key, key);
      }
      assert_eq!(b.len(), 8);
      alloc.assert_same(b.allocator());

      // Shared `Small` COW insert allocates exactly 2 blocks: one `Vec` buffer sized to `len + 1`
      // and one owner control block (no clone-then-reallocate).
      let snap_small = b.clone();
      let before_insert = alloc.alloc_calls();
      b = b.insert::<U64Pk, _>(&45u64, 45u64);
      assert_eq!(alloc.alloc_calls() - before_insert, 2);
      assert_eq!(snap_small.len(), 8);
      assert_eq!(b.len(), 9);
      assert_eq!(b.get::<U64Pk, _>(&45u64), Some(&45));
      assert_eq!(snap_small.get::<U64Pk, _>(&45u64), None);

      // Shared `Small` COW replace also allocates exactly 2 blocks.
      let snap_replace = b.clone();
      let before_replace = alloc.alloc_calls();
      b = b.insert::<U64Pk, _>(&45u64, 45u64);
      assert_eq!(alloc.alloc_calls() - before_replace, 2);
      drop(snap_replace);

      // Shared `Small` COW remove allocates exactly 2 blocks: one `Vec` buffer sized to `len - 1`
      // and one owner control block.
      let snap_remove = b.clone();
      let before_remove = alloc.alloc_calls();
      b = b.remove::<U64Pk, _>(&45u64).unwrap();
      assert_eq!(alloc.alloc_calls() - before_remove, 2);
      assert_eq!(snap_remove.len(), 9);
      assert_eq!(b.len(), 8);
      drop(snap_remove);
      drop(snap_small);

      // Promote `Small` -> `Tree` (past 64 entries) while sharing snapshots.
      let mut snap_pre_tree = None;
      for key in 1..=tree_target {
        if key == 64 {
          snap_pre_tree = Some(b.clone());
        }
        b = b.insert::<U64Pk, _>(&key, key);
      }
      alloc.assert_same(b.allocator());
      assert_eq!(b.len(), tree_target as usize);
      assert_eq!(b.first(), Some(&1));
      assert_eq!(b.last(), Some(&tree_target));

      // Shared `Tree` COW insert/update/remove and double-ended iteration.
      let snap_tree = b.clone();
      b = b.insert::<U64Pk, _>(&(tree_target + 1), tree_target + 1);
      assert_eq!(snap_tree.len(), tree_target as usize);
      assert_eq!(b.len(), tree_target as usize + 1);
      assert_eq!(b.iter().count(), tree_target as usize + 1);
      assert_eq!(b.iter().rev().next(), Some(&(tree_target + 1)));
      b = b.remove::<U64Pk, _>(&(tree_target + 1)).unwrap();

      // Demote `Tree` -> `Small` (<= 16) -> `Single` (1) -> `None` (0).
      for key in 2..=tree_target {
        b = b.remove::<U64Pk, _>(&key).unwrap();
      }
      assert_eq!(b.len(), 1);
      assert_eq!(b.first(), Some(&1));
      alloc.assert_same(b.allocator());
      assert!(b.remove::<U64Pk, _>(&1u64).is_none());

      drop(snap_tree);
      drop(snap_pre_tree);
    });

    alloc.assert_empty();
  }};
}

#[test]
fn bucket_tiers_and_shared_small_cow_use_only_custom_allocator() {
  check_bucket_allocator_lifecycle!(Bucket<u64, CountingAlloc>);
  check_bucket_allocator_lifecycle!(unsync::Bucket<u64, CountingAlloc>);
}

macro_rules! check_table_allocator_lifecycle {
  ($table:ty, $bare_table:ty, $uniq:ty, $sec:ty, $multi:ty) => {{
    let alloc = CountingAlloc::default();
    let count: u64 = if cfg!(miri) { 70 } else { 96 };

    assert_zero_global_allocs(|| {
      let indexes = (
        <$uniq>::new_in(alloc.clone()),
        <$sec>::new_in(alloc.clone()),
        <$multi>::new_in(alloc.clone()),
      );
      let table = <$table>::with_indexes_in(indexes, alloc.clone());
      alloc.assert_same(table.allocator());
      alloc.assert_same(table.indexes().0.allocator());
      alloc.assert_same(table.indexes().1.allocator());
      alloc.assert_same(table.indexes().2.allocator());

      let mut tx = table.txn();
      alloc.assert_same(tx.allocator());

      // Populate enough rows sharing `group == 7` to promote the secondary bucket to `Tree`, and
      // give one row > 16 unique tags (plus duplicates) so `OwnedKeySet` builds its internal
      // deduplication trie using the custom allocator.
      for id in 1..=count {
        let tag_count = if id == 1 { 40 } else { 4 };
        tx.insert(Record {
          id,
          code: 1_000 + id,
          group: if id <= 70 { 7 } else { 8 },
          tag_base: 10_000,
          tag_count,
        })
        .unwrap();
      }

      // Unique violation on a dirty transaction returns the row with zero global allocations.
      let dup = Record {
        id: 999_999,
        code: 1_001,
        group: 7,
        tag_base: 10_000,
        tag_count: 2,
      };
      let err = tx.insert(dup).unwrap_err();
      assert_eq!(err.kind(), Error::unique_violation("records.code"));
      assert_eq!(err.into_row().id, 999_999);

      let snap1 = tx.commit();
      #[cfg(feature = "watch")]
      snap1.notify_changes_since(&table);

      assert_eq!(snap1.len(), count as usize);
      assert_eq!(snap1.first().unwrap().id, 1);
      assert_eq!(snap1.last().unwrap().id, count);
      assert_eq!(snap1.longest_prefix(&1u64).unwrap().id, 1);
      assert_eq!(snap1.iter().count(), count as usize);
      assert_eq!(snap1.iter_rev().count(), count as usize);
      assert_eq!(snap1.iter_lower_bound(&1u64).count(), count as usize);
      assert_eq!(
        snap1.iter_reverse_lower_bound(&count).count(),
        count as usize
      );

      let (uniq, sec, multi) = snap1.indexes();
      assert_eq!(uniq.get(&1_001u64).unwrap().id, 1);
      assert_eq!(uniq.first().unwrap().id, 1);
      assert_eq!(uniq.last().unwrap().id, count);
      assert_eq!(uniq.iter().count(), count as usize);
      assert_eq!(uniq.iter_rev().count(), count as usize);
      assert_eq!(sec.count_exact(&7u64), 70);
      assert_eq!(sec.first_exact(&7u64).unwrap().id, 1);
      assert_eq!(sec.last_exact(&7u64).unwrap().id, 70);
      assert_eq!(sec.iter_exact(&7u64).count(), 70);
      assert_eq!(sec.iter_exact_rev(&7u64).count(), 70);
      assert_eq!(sec.iter().count(), count as usize);
      assert_eq!(sec.iter_rev().count(), count as usize);
      assert_eq!(multi.len(), 20);
      assert_eq!(multi.iter_exact(&10_000u64).count(), count as usize);

      // Clean-table unique-violation rejection must stay clean with zero global allocations.
      let mut clean_tx = snap1.txn();
      let err = clean_tx
        .insert(Record {
          id: 888_888,
          code: 1_002,
          group: 7,
          tag_base: 10_000,
          tag_count: 2,
        })
        .unwrap_err();
      assert_eq!(err.kind(), Error::unique_violation("records.code"));
      assert!(!clean_tx.is_dirty());

      // Update row 1 (diffing > 16 multi-index keys + changing unique code and secondary group).
      clean_tx
        .insert(Record {
          id: 1,
          code: 5_001,
          group: 9,
          tag_base: 10_010,
          tag_count: 40,
        })
        .unwrap();
      assert_eq!(clean_tx.remove(&2u64).unwrap().id, 2);
      let removed_even = clean_tx.remove_where(|r| r.id % 2 == 0);
      assert!(removed_even > 0);
      let snap2 = clean_tx.commit();
      #[cfg(feature = "watch")]
      snap2.notify_changes_since(&snap1);
      assert_eq!(snap2.indexes().0.get(&1_001u64), None);
      assert_eq!(snap2.indexes().0.get(&5_001u64).unwrap().id, 1);
      assert_eq!(snap2.indexes().1.count_exact(&9u64), 1);

      let mut clear_tx = snap2.txn();
      assert!(clear_tx.clear() > 0);
      let empty = clear_tx.commit();
      assert!(empty.is_empty());
      assert!(empty.indexes().0.is_empty());
      assert!(empty.indexes().1.is_empty());
      assert!(empty.indexes().2.is_empty());

      // Index-free table with `new_in`: exercises `remove_prefix`, `remove_where` (both
      // `delete_prefix` and exact-node `delete_exact`), and `clear`.
      let bare = <$bare_table>::new_in(alloc.clone());
      let mut btx = bare.txn();
      for id in 0..16u64 {
        btx
          .insert(Record {
            id,
            code: id,
            group: 0,
            tag_base: 0,
            tag_count: 0,
          })
          .unwrap();
      }
      assert_eq!(btx.remove_where(|r| r.id % 3 == 0), 6);
      assert_eq!(btx.remove_prefix(&0u64), 0);
      let bsnap = btx.commit();
      assert_eq!(bsnap.len(), 10);
    });

    alloc.assert_empty();
  }};
}

#[test]
fn sync_and_unsync_tables_and_all_indexes_use_only_custom_allocator() {
  check_table_allocator_lifecycle!(
    Table<
      Record,
      RecordId,
      (
        UniqueIndex<Record, ByCode, CountingAlloc>,
        SecondaryIndex<Record, ByGroup, CountingAlloc>,
        MultiIndex<Record, ByTags, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    Table<Record, RecordId, (), CountingAlloc>,
    UniqueIndex<Record, ByCode, CountingAlloc>,
    SecondaryIndex<Record, ByGroup, CountingAlloc>,
    MultiIndex<Record, ByTags, CountingAlloc>
  );

  check_table_allocator_lifecycle!(
    unsync::Table<
      Record,
      RecordId,
      (
        unsync::UniqueIndex<Record, ByCode, CountingAlloc>,
        unsync::SecondaryIndex<Record, ByGroup, CountingAlloc>,
        unsync::MultiIndex<Record, ByTags, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    unsync::Table<Record, RecordId, (), CountingAlloc>,
    unsync::UniqueIndex<Record, ByCode, CountingAlloc>,
    unsync::SecondaryIndex<Record, ByGroup, CountingAlloc>,
    unsync::MultiIndex<Record, ByTags, CountingAlloc>
  );
}

#[test]
fn index_free_remove_where_uses_delete_exact_without_cloning_removed_rows() {
  #[derive(Debug)]
  struct CountedRow {
    key: &'static [u8],
    clones: Arc<AtomicUsize>,
  }

  impl Clone for CountedRow {
    fn clone(&self) -> Self {
      self.clones.fetch_add(1, Relaxed);
      Self {
        key: self.key,
        clones: Arc::clone(&self.clones),
      }
    }
  }

  impl CheapClone for CountedRow {}

  struct BytesPk;

  impl PrimaryKey<CountedRow> for BytesPk {
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(row: &CountedRow) -> Self::Ref<'_> {
      row.key
    }
  }

  // Sync Table: selected ancestor `b"a"` has surviving descendant `b"ab"`. Removing `b"a"` via
  // `remove_where` on an index-free table must use `delete_exact` and never clone the removed row,
  // even when the node is shared with an older snapshot.
  {
    let removed_clones = Arc::new(AtomicUsize::new(0));
    let kept_clones = Arc::new(AtomicUsize::new(0));
    let alloc = CountingAlloc::default();
    let table = Table::<CountedRow, BytesPk, (), CountingAlloc>::new_in(alloc.clone());
    let mut tx = table.txn();
    tx.insert(CountedRow {
      key: b"a",
      clones: Arc::clone(&removed_clones),
    })
    .unwrap();
    tx.insert(CountedRow {
      key: b"ab",
      clones: Arc::clone(&kept_clones),
    })
    .unwrap();
    let snap = tx.commit();
    let clones_before = removed_clones.load(Relaxed);

    let mut rm_tx = snap.txn();
    assert_eq!(rm_tx.remove_where(|r| r.key == b"a"), 1);
    let next = rm_tx.commit();
    assert_eq!(removed_clones.load(Relaxed), clones_before);
    assert!(next.get(b"a".as_slice()).is_none());
    assert!(next.get(b"ab".as_slice()).is_some());
    assert!(snap.get(b"a".as_slice()).is_some());
    drop(next);
    drop(snap);
    drop(table);
    alloc.assert_empty();
  }

  // Unsync Table: same non-cloning `delete_exact` contract.
  {
    let removed_clones = Arc::new(AtomicUsize::new(0));
    let kept_clones = Arc::new(AtomicUsize::new(0));
    let alloc = CountingAlloc::default();
    let table = unsync::Table::<CountedRow, BytesPk, (), CountingAlloc>::new_in(alloc.clone());
    let mut tx = table.txn();
    tx.insert(CountedRow {
      key: b"a",
      clones: Arc::clone(&removed_clones),
    })
    .unwrap();
    tx.insert(CountedRow {
      key: b"ab",
      clones: Arc::clone(&kept_clones),
    })
    .unwrap();
    let snap = tx.commit();
    let clones_before = removed_clones.load(Relaxed);

    let mut rm_tx = snap.txn();
    assert_eq!(rm_tx.remove_where(|r| r.key == b"a"), 1);
    let next = rm_tx.commit();
    assert_eq!(removed_clones.load(Relaxed), clones_before);
    assert!(next.get(b"a".as_slice()).is_none());
    assert!(next.get(b"ab".as_slice()).is_some());
    assert!(snap.get(b"a".as_slice()).is_some());
    drop(next);
    drop(snap);
    drop(table);
    alloc.assert_empty();
  }
}

#[test]
fn borrowed_allocator_and_non_clone_read_bounds() {
  // Non-'static borrowed `&CountingAlloc` works across both sync and unsync tables/buckets.
  let alloc = CountingAlloc::default();
  assert_zero_global_allocs(|| {
    let idx = (
      UniqueIndex::<Record, ByCode, &CountingAlloc>::new_in(&alloc),
      SecondaryIndex::<Record, ByGroup, &CountingAlloc>::new_in(&alloc),
      MultiIndex::<Record, ByTags, &CountingAlloc>::new_in(&alloc),
    );
    let table = Table::<Record, RecordId, _, &CountingAlloc>::with_indexes_in(idx, &alloc);
    let mut tx = table.txn();
    tx.insert(Record {
      id: 1,
      code: 10,
      group: 2,
      tag_base: 100,
      tag_count: 4,
    })
    .unwrap();
    let snap = tx.commit();
    assert_eq!(snap.get(&1u64).unwrap().code, 10);
    assert_eq!(snap.indexes().0.get(&10u64).unwrap().id, 1);
    assert_eq!(snap.indexes().1.count_exact(&2u64), 1);
    assert_eq!(snap.indexes().2.count_exact(&100u64), 1);

    let uidx = (
      unsync::UniqueIndex::<Record, ByCode, &CountingAlloc>::new_in(&alloc),
      unsync::SecondaryIndex::<Record, ByGroup, &CountingAlloc>::new_in(&alloc),
      unsync::MultiIndex::<Record, ByTags, &CountingAlloc>::new_in(&alloc),
    );
    let utable =
      unsync::Table::<Record, RecordId, _, &CountingAlloc>::with_indexes_in(uidx, &alloc);
    let mut utx = utable.txn();
    utx
      .insert(Record {
        id: 2,
        code: 20,
        group: 3,
        tag_base: 200,
        tag_count: 4,
      })
      .unwrap();
    let usnap = utx.commit();
    assert_eq!(usnap.get(&2u64).unwrap().code, 20);
  });
  alloc.assert_empty();

  // `!Clone` allocator compiles for construction and non-cloning read methods.
  let b = Bucket::single_in(42u64, NoCloneAlloc);
  let _ = b.allocator();
  assert_eq!(b.len(), 1);
  assert!(!b.is_empty());
  assert_eq!(b.first(), Some(&42));
  assert_eq!(b.last(), Some(&42));
  assert_eq!(b.get::<U64Pk, _>(&42u64), Some(&42));

  let ub = unsync::Bucket::single_in(42u64, NoCloneAlloc);
  let _ = ub.allocator();
  assert_eq!(ub.get::<U64Pk, _>(&42u64), Some(&42));

  let ut = unsync::Table::<Record, RecordId, (), NoCloneAlloc>::new_in(NoCloneAlloc);
  let _ = ut.allocator();
  assert!(ut.is_empty());
  assert!(ut.get(&1u64).is_none());
  assert!(ut.longest_prefix(&1u64).is_none());

  let uu = unsync::UniqueIndex::<Record, ByCode, NoCloneAlloc>::new_in(NoCloneAlloc);
  assert!(uu.get(&1u64).is_none());
  assert!(uu.longest_prefix(&1u64).is_none());

  let us = unsync::SecondaryIndex::<Record, ByGroup, NoCloneAlloc>::new_in(NoCloneAlloc);
  assert_eq!(us.count_exact(&1u64), 0);
  assert!(us.get_bucket(&1u64).is_none());
  assert!(us.first_exact(&1u64).is_none());
  assert!(us.last_exact(&1u64).is_none());

  let um = unsync::MultiIndex::<Record, ByTags, NoCloneAlloc>::new_in(NoCloneAlloc);
  assert_eq!(um.count_exact(&1u64), 0);

  #[cfg(not(feature = "watch"))]
  {
    let st = Table::<Record, RecordId, (), NoCloneAlloc>::new_in(NoCloneAlloc);
    let _ = st.allocator();
    assert!(st.get(&1u64).is_none());
    assert!(st.longest_prefix(&1u64).is_none());

    let su = UniqueIndex::<Record, ByCode, NoCloneAlloc>::new_in(NoCloneAlloc);
    assert!(su.get(&1u64).is_none());

    let ss = SecondaryIndex::<Record, ByGroup, NoCloneAlloc>::new_in(NoCloneAlloc);
    assert_eq!(ss.count_exact(&1u64), 0);

    let sm = MultiIndex::<Record, ByTags, NoCloneAlloc>::new_in(NoCloneAlloc);
    assert_eq!(sm.count_exact(&1u64), 0);
  }
}

#[cfg(feature = "derive")]
#[test]
fn derive_schema_and_table_index_with_custom_allocator() {
  use std::alloc::Global;

  use radex::{Schema, TableIndex};

  #[derive(Clone, TableIndex)]
  #[radex(row = Record, pk = RecordId, bound = "A: Clone")]
  struct DerivedIndexes<A: Allocator = Global> {
    code: UniqueIndex<Record, ByCode, A>,
    group: SecondaryIndex<Record, ByGroup, A>,
    tags: MultiIndex<Record, ByTags, A>,
  }

  impl Default for DerivedIndexes<Global> {
    fn default() -> Self {
      Self {
        code: UniqueIndex::new(),
        group: SecondaryIndex::new(),
        tags: MultiIndex::new(),
      }
    }
  }

  impl<A: Allocator + Clone> DerivedIndexes<A> {
    fn new_in(alloc: A) -> Self {
      Self {
        code: UniqueIndex::new_in(alloc.clone()),
        group: SecondaryIndex::new_in(alloc.clone()),
        tags: MultiIndex::new_in(alloc),
      }
    }
  }

  #[derive(Clone, Schema)]
  #[radex(bound = "A: Clone")]
  struct DerivedSchema<A: Allocator = Global> {
    records: Table<Record, RecordId, DerivedIndexes<A>, A>,
  }

  impl Default for DerivedSchema<Global> {
    fn default() -> Self {
      Self {
        records: Table::new(),
      }
    }
  }

  impl<A: Allocator + Clone> DerivedSchema<A> {
    fn new_in(alloc: A) -> Self {
      Self {
        records: Table::with_indexes_in(DerivedIndexes::new_in(alloc.clone()), alloc),
      }
    }
  }

  // Default type parameter `= Global` works on both derived structs and generated `*Txn` structs.
  let default_schema: DerivedSchema = DerivedSchema::default();
  let mut default_txn: DerivedSchemaTxn = default_schema.begin();
  default_txn
    .records
    .insert(Record {
      id: 1,
      code: 101,
      group: 1,
      tag_base: 10,
      tag_count: 2,
    })
    .unwrap();
  let default_next = DerivedSchema::commit(default_txn);
  assert_eq!(
    default_next.records.indexes().code.get(&101u64).unwrap().id,
    1
  );

  // Custom allocator propagates through `#[derive(Schema)]` + `#[derive(TableIndex)]` with zero
  // global allocations.
  let alloc = CountingAlloc::default();
  assert_zero_global_allocs(|| {
    let schema = DerivedSchema::new_in(alloc.clone());
    let mut txn = schema.begin();
    txn
      .records
      .insert(Record {
        id: 7,
        code: 707,
        group: 3,
        tag_base: 50,
        tag_count: 6,
      })
      .unwrap();
    let next = DerivedSchema::commit(txn);
    alloc.assert_same(next.records.allocator());
    assert_eq!(next.records.indexes().code.get(&707u64).unwrap().id, 7);
    assert_eq!(next.records.indexes().group.count_exact(&3u64), 1);
    assert_eq!(next.records.indexes().tags.count_exact(&50u64), 1);
  });
  alloc.assert_empty();

  // Works end-to-end inside `sync::Radex` with `ReadGuard` and `Snapshot`.
  #[cfg(feature = "std")]
  {
    let sync_alloc = CountingAlloc::default();
    let db = radex::sync::Radex::new(DerivedSchema::new_in(sync_alloc.clone()));
    {
      let mut tx = db.write();
      tx.records
        .insert(Record {
          id: 42,
          code: 4242,
          group: 9,
          tag_base: 90,
          tag_count: 4,
        })
        .unwrap();
      let committed = tx.commit();
      assert_eq!(committed.records.get(&42u64).unwrap().code, 4242);
    }
    let guard = db.read();
    sync_alloc.assert_same(guard.records.allocator());
    assert_eq!(guard.records.indexes().code.get(&4242u64).unwrap().id, 42);
    drop(guard);

    let snap = db.snapshot();
    assert_eq!(snap.records.indexes().group.count_exact(&9u64), 1);
    assert!(sync_alloc.alloc_calls() > 0);
  }
}

#[test]
fn iradix_05_iter_clone_txn_last_and_borrowed_key_use_only_custom_allocator() {
  use radex::BorrowedKey;

  macro_rules! check_iter_allocs {
    ($table_ty:ty, $uniq_ty:ty, $sec_ty:ty, $multi_ty:ty) => {{
      let alloc = CountingAlloc::default();
      assert_zero_global_allocs(|| {
        let idx = (
          <$uniq_ty>::new_in(alloc.clone()),
          <$sec_ty>::new_in(alloc.clone()),
          <$multi_ty>::new_in(alloc.clone()),
        );
        let table = <$table_ty>::with_indexes_in(idx, alloc.clone());
        let mut tx = table.txn();
        for id in 1..=12u64 {
          tx.insert(Record {
            id,
            code: 100 + id,
            group: id % 3,
            tag_base: 500,
            tag_count: 4,
          })
          .unwrap();
        }
        assert_eq!(tx.last().unwrap().id, 12);
        let mut tx_sum = 0u64;
        for row in &tx {
          tx_sum += row.id;
        }
        assert_eq!(tx_sum, 78);

        let snap = tx.commit();
        let row_it = snap.iter();
        let row_it_clone = row_it.clone();
        assert_eq!(row_it.count(), 12);
        assert_eq!(row_it_clone.last().unwrap().id, 12);

        let (uniq, sec, multi) = snap.indexes();
        let uniq_it = uniq.iter_lower_bound(&105u64);
        let uniq_clone = uniq_it.clone();
        assert_eq!(uniq_it.count(), 8);
        assert_eq!(uniq_clone.last().unwrap().id, 12);

        let sec_it = sec.iter();
        let sec_clone = sec_it.clone();
        assert_eq!(sec_it.count(), 12);
        assert_eq!(sec_clone.last().unwrap().group, 2);

        let multi_it = multi.iter();
        let multi_clone = multi_it.clone();
        assert_eq!(multi_it.count(), 24);
        assert!(multi_clone.last().is_some());

        let mut for_in_sum = 0u64;
        for row in &snap {
          for_in_sum += row.id;
        }
        assert_eq!(for_in_sum, 78);
      });
      alloc.assert_empty();
    }};
  }

  check_iter_allocs!(
    Table<
      Record,
      RecordId,
      (
        UniqueIndex<Record, ByCode, CountingAlloc>,
        SecondaryIndex<Record, ByGroup, CountingAlloc>,
        MultiIndex<Record, ByTags, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    UniqueIndex<Record, ByCode, CountingAlloc>,
    SecondaryIndex<Record, ByGroup, CountingAlloc>,
    MultiIndex<Record, ByTags, CountingAlloc>
  );
  check_iter_allocs!(
    unsync::Table<
      Record,
      RecordId,
      (
        unsync::UniqueIndex<Record, ByCode, CountingAlloc>,
        unsync::SecondaryIndex<Record, ByGroup, CountingAlloc>,
        unsync::MultiIndex<Record, ByTags, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    unsync::UniqueIndex<Record, ByCode, CountingAlloc>,
    unsync::SecondaryIndex<Record, ByGroup, CountingAlloc>,
    unsync::MultiIndex<Record, ByTags, CountingAlloc>
  );

  // `BorrowedKey` lookups and prefix walks over `[String]` keys perform zero global allocations.
  #[derive(Debug, Clone)]
  struct SegRow {
    path: Vec<String>,
    val: u32,
  }
  impl CheapClone for SegRow {}

  struct SegPk;
  impl PrimaryKey<SegRow> for SegPk {
    type Key = [String];
    type Ref<'a> = &'a [String];
    fn extract(row: &SegRow) -> Self::Ref<'_> {
      row.path.as_slice()
    }
  }

  let alloc = CountingAlloc::default();
  let table = Table::<SegRow, SegPk, (), CountingAlloc>::new_in(alloc.clone());
  let mut tx = table.txn();
  tx.insert(SegRow {
    path: vec!["api".into(), "v1".into()],
    val: 1,
  })
  .unwrap();
  tx.insert(SegRow {
    path: vec!["api".into(), "v1".into(), "users".into()],
    val: 2,
  })
  .unwrap();
  let snap = tx.commit();

  assert_zero_global_allocs(|| {
    assert_eq!(
      snap
        .primary()
        .get(BorrowedKey::new(&["api", "v1", "users"]))
        .unwrap()
        .val,
      2
    );
    assert_eq!(
      snap
        .primary()
        .get_ancestor(BorrowedKey::new(&["api", "v1", "posts"]))
        .unwrap()
        .val,
      1
    );
    assert_eq!(
      snap
        .primary()
        .descendants_inclusive(BorrowedKey::new(&["api", "v1"]))
        .count(),
      2
    );
  });

  drop(snap);
  drop(table);
  alloc.assert_empty();
}

#[test]
fn bucket_small_and_tree_unwind_in_row_drop_and_clone_leaks_zero_blocks() {
  use core::sync::atomic::AtomicBool;
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct UnwindRow {
    id: u64,
    arm_clone: Arc<AtomicBool>,
    arm_drop: Arc<AtomicBool>,
  }

  impl Clone for UnwindRow {
    fn clone(&self) -> Self {
      if self.arm_clone.swap(false, Relaxed) {
        panic!("bucket-row-clone-boom");
      }
      Self {
        id: self.id,
        arm_clone: Arc::clone(&self.arm_clone),
        arm_drop: Arc::clone(&self.arm_drop),
      }
    }
  }

  impl CheapClone for UnwindRow {}

  impl Drop for UnwindRow {
    fn drop(&mut self) {
      if self.arm_drop.swap(false, Relaxed) {
        panic!("bucket-row-drop-boom");
      }
    }
  }

  struct UnwindPk;
  impl PrimaryKey<UnwindRow> for UnwindPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &UnwindRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  macro_rules! check_bucket_unwinds {
    ($bucket_ty:ty) => {{
      let alloc = CountingAlloc::default();
      let arm_clone = Arc::new(AtomicBool::new(false));
      let arm_drop = Arc::new(AtomicBool::new(false));
      let mk = |id: u64| UnwindRow {
        id,
        arm_clone: Arc::clone(&arm_clone),
        arm_drop: Arc::clone(&arm_drop),
      };

      // 1. Small tier: clone panic during COW leaves snapshot untouched and leaks 0 blocks.
      let mut small = <$bucket_ty>::single_in(mk(1), alloc.clone());
      for id in 2..=8u64 {
        small = small.insert::<UnwindPk, _>(&id, mk(id));
      }
      let snap_small = small.clone();
      arm_clone.store(true, Relaxed);
      let res = catch_unwind(AssertUnwindSafe(move || {
        let _ = small.insert::<UnwindPk, _>(&99u64, mk(99));
      }));
      assert!(res.is_err());
      assert_eq!(snap_small.len(), 8);

      // 2. Small tier: Row::drop panic during teardown still frees all allocator blocks.
      arm_drop.store(true, Relaxed);
      let drop_res = catch_unwind(AssertUnwindSafe(move || drop(snap_small)));
      assert!(drop_res.is_err());
      alloc.assert_empty();

      // 3. Tree tier (> 64 rows): clone panic during COW leaves snapshot untouched.
      let mut tree = <$bucket_ty>::single_in(mk(1), alloc.clone());
      for id in 2..=70u64 {
        tree = tree.insert::<UnwindPk, _>(&id, mk(id));
      }
      let snap_tree = tree.clone();
      arm_clone.store(true, Relaxed);
      let tree_clone_res = catch_unwind(AssertUnwindSafe(move || {
        let _ = tree.insert::<UnwindPk, _>(&999u64, mk(999));
      }));
      assert!(tree_clone_res.is_err());
      assert_eq!(snap_tree.len(), 70);

      // 4. Tree tier: Row::drop panic during teardown still frees every BTreeNode block.
      arm_drop.store(true, Relaxed);
      let tree_drop_res = catch_unwind(AssertUnwindSafe(move || drop(snap_tree)));
      assert!(tree_drop_res.is_err());
      alloc.assert_empty();
    }};
  }

  check_bucket_unwinds!(Bucket<UnwindRow, CountingAlloc>);
  check_bucket_unwinds!(unsync::Bucket<UnwindRow, CountingAlloc>);
}

#[test]
fn oversized_keys_trigger_scratch_trim_across_table_and_all_indexes() {
  struct BigKeyRow {
    id: Vec<u8>,
    code: Vec<u8>,
    group: Vec<u8>,
  }

  type BigKeyArc = Arc<BigKeyRow>;

  struct BigPk;
  impl PrimaryKey<BigKeyArc> for BigPk {
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    fn extract(row: &BigKeyArc) -> Self::Ref<'_> {
      row.id.as_slice()
    }
  }

  struct BigCode;
  impl KeyExtractor<BigKeyArc> for BigCode {
    const NAME: &'static str = "big.code";
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    fn extract(row: &BigKeyArc) -> Option<Self::Ref<'_>> {
      Some(row.code.as_slice())
    }
  }

  struct BigGroup;
  impl KeyExtractor<BigKeyArc> for BigGroup {
    const NAME: &'static str = "big.group";
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    fn extract(row: &BigKeyArc) -> Option<Self::Ref<'_>> {
      Some(row.group.as_slice())
    }
  }

  // Exceeds `MAX_RETAINED_SCRATCH_BYTES` (4096) so `trim_scratch` releases buffers after each op.
  let big_len = 8_192usize;
  let big_row1 = Arc::new(BigKeyRow {
    id: vec![0x11u8; big_len],
    code: vec![0x22u8; big_len],
    group: vec![0x33u8; big_len],
  });
  let big_row2 = Arc::new(BigKeyRow {
    id: vec![0x11u8; big_len],
    code: vec![0x44u8; big_len],
    group: vec![0x55u8; big_len],
  });
  let small_row = Arc::new(BigKeyRow {
    id: vec![0x01u8; 4],
    code: vec![0x02u8; 4],
    group: vec![0x03u8; 4],
  });

  macro_rules! check_scratch_trim {
    ($table_ty:ty, $uniq_ty:ty, $sec_ty:ty) => {{
      let alloc = CountingAlloc::default();
      assert_zero_global_allocs(|| {
        let idx = (
          <$uniq_ty>::new_in(alloc.clone()),
          <$sec_ty>::new_in(alloc.clone()),
        );
        let tbl = <$table_ty>::with_indexes_in(idx, alloc.clone());
        let mut tx = tbl.txn();
        // Insert and update with >4 KiB keys (exercises `pk_buf`, `key_buf`, and `alt_key_buf`).
        tx.insert(Arc::clone(&big_row1)).unwrap();
        tx.insert(Arc::clone(&big_row2)).unwrap();
        assert!(tx.remove(big_row2.id.as_slice()).is_some());
        tx.insert(Arc::clone(&small_row)).unwrap();
        assert!(tx.remove(small_row.id.as_slice()).is_some());
        // With the table now empty, all 8 KiB scratch buffers must have been trimmed below 4 KiB.
        assert!(
          alloc.counts.live_bytes.load(Relaxed) < 4_096,
          "oversized scratch buffers were not trimmed: {} live bytes",
          alloc.counts.live_bytes.load(Relaxed)
        );
        let empty = tx.commit();
        assert!(empty.is_empty());
      });
      alloc.assert_empty();
    }};
  }

  check_scratch_trim!(
    Table<
      BigKeyArc,
      BigPk,
      (
        UniqueIndex<BigKeyArc, BigCode, CountingAlloc>,
        SecondaryIndex<BigKeyArc, BigGroup, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    UniqueIndex<BigKeyArc, BigCode, CountingAlloc>,
    SecondaryIndex<BigKeyArc, BigGroup, CountingAlloc>
  );
  check_scratch_trim!(
    unsync::Table<
      BigKeyArc,
      BigPk,
      (
        unsync::UniqueIndex<BigKeyArc, BigCode, CountingAlloc>,
        unsync::SecondaryIndex<BigKeyArc, BigGroup, CountingAlloc>,
      ),
      CountingAlloc,
    >,
    unsync::UniqueIndex<BigKeyArc, BigCode, CountingAlloc>,
    unsync::SecondaryIndex<BigKeyArc, BigGroup, CountingAlloc>
  );
}
