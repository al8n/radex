//! Deterministic instruction-count and zero-noise allocation benchmark driver for `radex`.
//!
//! Exercises snapshot reads, prefix and secondary-index queries, multi-index transactions, unique
//! validation rejection, and low-cardinality churn for `ci/bench/icount_run.py` under Valgrind
//! Callgrind (two-point `k1`/`k2` iteration differencing) and for exact zero-noise allocation
//! counting.

#[cfg(not(miri))]
mod driver {
  use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    env,
    hint::black_box,
    process,
    sync::{
      Arc,
      atomic::{AtomicBool, Ordering},
    },
  };

  use radex::{
    CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SecondaryIndex,
    Table, TableTxn, UniqueIndex, sync::Radex, unsync,
  };

  const WARMUP_ITERS: usize = 8;
  const REGIONS: [&str; 4] = ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1"];
  const PROTOS: [&str; 4] = ["grpc", "http2", "http3", "quic"];
  const TIERS: [&str; 4] = ["edge", "core", "batch", "archive"];

  /// Disables thread-local bookkeeping outside `--alloc` measurement windows so Callgrind runs pay
  /// only a single relaxed atomic load on allocations and never touch TLS.
  static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);

  thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<usize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<usize> = const { Cell::new(0) };
  }

  struct CountingAllocator;

  // SAFETY: Every method forwards directly to `std::alloc::System` with identical arguments,
  // upholding `GlobalAlloc`'s contract exactly as `System` does. Bookkeeping runs only while
  // `COUNTING_ACTIVE` is true and accesses `const`-initialized `Cell` thread-locals via `try_with`,
  // never allocating or re-entering the global allocator.
  unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::alloc`'s contract, forwarded verbatim to `System`.
      let ptr = unsafe { System.alloc(layout) };
      if !ptr.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_alloc(layout.size());
      }
      ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed`'s contract, forwarded verbatim to
      // `System`.
      let ptr = unsafe { System.alloc_zeroed(layout) };
      if !ptr.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_alloc(layout.size());
      }
      ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
      // SAFETY: Caller upholds `GlobalAlloc::realloc`'s contract (`ptr` originated from `System`
      // with `layout`), forwarded verbatim to `System`.
      let out = unsafe { System.realloc(ptr, layout, new_size) };
      if !out.is_null() && COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_realloc(layout.size(), new_size);
      }
      out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
      if COUNTING_ACTIVE.load(Ordering::Relaxed) {
        record_dealloc(layout.size());
      }
      // SAFETY: Caller upholds `GlobalAlloc::dealloc`'s contract (`ptr` originated from `System`
      // with `layout`), forwarded verbatim to `System`.
      unsafe { System.dealloc(ptr, layout) }
    }
  }

  #[global_allocator]
  static ALLOCATOR: CountingAllocator = CountingAllocator;

  fn record_alloc(size: usize) {
    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(size)));
    let _ = LIVE_BYTES.try_with(|live| {
      let now = live.get().saturating_add(size);
      live.set(now);
      let _ = PEAK_BYTES.try_with(|peak| {
        if now > peak.get() {
          peak.set(now);
        }
      });
    });
  }

  fn record_realloc(old_size: usize, new_size: usize) {
    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
    let _ = LIVE_BYTES.try_with(|live| {
      let now = if new_size >= old_size {
        live.get().saturating_add(new_size - old_size)
      } else {
        live.get().saturating_sub(old_size - new_size)
      };
      live.set(now);
      let _ = PEAK_BYTES.try_with(|peak| {
        if now > peak.get() {
          peak.set(now);
        }
      });
    });
  }

  fn record_dealloc(size: usize) {
    let _ = LIVE_BYTES.try_with(|live| live.set(live.get().saturating_sub(size)));
  }

  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct AllocStats {
    alloc_count: usize,
    alloc_bytes: usize,
    peak_bytes: usize,
  }

  struct CountingGuard;

  impl Drop for CountingGuard {
    fn drop(&mut self) {
      COUNTING_ACTIVE.store(false, Ordering::Relaxed);
    }
  }

  fn measure_alloc(body: impl FnOnce() -> u64) -> (u64, AllocStats) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    LIVE_BYTES.with(|l| l.set(0));
    PEAK_BYTES.with(|p| p.set(0));

    COUNTING_ACTIVE.store(true, Ordering::Relaxed);
    let guard = CountingGuard;
    let checksum = black_box(body());
    drop(guard);

    let stats = AllocStats {
      alloc_count: ALLOC_COUNT.with(Cell::get),
      alloc_bytes: ALLOC_BYTES.with(Cell::get),
      peak_bytes: PEAK_BYTES.with(Cell::get),
    };
    (checksum, stats)
  }

  struct SplitMix64 {
    state: u64,
  }

  impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
      Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
      self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
      let mut z = self.state;
      z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
      z ^ (z >> 31)
    }
  }

  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct Order {
    id: u64,
    bucket: &'static str,
    price: u64,
  }

  impl CheapClone for Order {}

  struct OrderId;

  impl PrimaryKey<Order> for OrderId {
    type Key = u64;
    type Ref<'a> = &'a u64;

    #[inline]
    fn extract(row: &Order) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct OrderBucket;

  impl KeyExtractor<Order> for OrderBucket {
    const NAME: &'static str = "orders.bucket";
    type Key = str;
    type Ref<'a> = &'a str;

    #[inline]
    fn extract(row: &Order) -> Option<Self::Ref<'_>> {
      Some(row.bucket)
    }
  }

  #[derive(Clone, Default)]
  struct PrimaryOnlySchema {
    orders: Table<Order, OrderId>,
  }

  struct PrimaryOnlySchemaTxn {
    orders: TableTxn<Order, OrderId, ()>,
  }

  impl Schema for PrimaryOnlySchema {
    type Txn = PrimaryOnlySchemaTxn;

    fn begin(&self) -> Self::Txn {
      PrimaryOnlySchemaTxn {
        orders: self.orders.txn(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        orders: txn.orders.commit(),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.orders.notify_changes_since(&old.orders);
    }
  }

  type ChurnIndexes = SecondaryIndex<Order, OrderBucket>;

  #[derive(Clone, Default)]
  struct ChurnSchema {
    orders: Table<Order, OrderId, ChurnIndexes>,
  }

  struct ChurnSchemaTxn {
    orders: TableTxn<Order, OrderId, ChurnIndexes>,
  }

  impl Schema for ChurnSchema {
    type Txn = ChurnSchemaTxn;

    fn begin(&self) -> Self::Txn {
      ChurnSchemaTxn {
        orders: self.orders.txn(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        orders: txn.orders.commit(),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.orders.notify_changes_since(&old.orders);
    }
  }

  #[derive(Debug)]
  struct Service {
    key: String,
    email: String,
    region: String,
    tags: Vec<String>,
    generation: u64,
  }

  type ServiceRow = Arc<Service>;

  struct ServiceKey;

  impl PrimaryKey<ServiceRow> for ServiceKey {
    type Key = str;
    type Ref<'a> = &'a str;

    #[inline]
    fn extract(row: &ServiceRow) -> Self::Ref<'_> {
      row.key.as_str()
    }
  }

  struct ByEmail;

  impl KeyExtractor<ServiceRow> for ByEmail {
    const NAME: &'static str = "services.email";
    type Key = str;
    type Ref<'a> = &'a str;

    #[inline]
    fn extract(row: &ServiceRow) -> Option<Self::Ref<'_>> {
      (!row.email.is_empty()).then_some(row.email.as_str())
    }
  }

  struct ByRegion;

  impl KeyExtractor<ServiceRow> for ByRegion {
    const NAME: &'static str = "services.region";
    type Key = str;
    type Ref<'a> = &'a str;

    #[inline]
    fn extract(row: &ServiceRow) -> Option<Self::Ref<'_>> {
      (!row.region.is_empty()).then_some(row.region.as_str())
    }
  }

  struct ByTag;

  impl MultiKeyExtractor<ServiceRow> for ByTag {
    const NAME: &'static str = "services.tags";
    type Key = str;
    type Ref<'a> = &'a str;
    type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

    #[inline]
    fn extract(row: &ServiceRow) -> Self::Iter<'_> {
      row.tags.iter().map(String::as_str as fn(&String) -> &str)
    }
  }

  type ServiceIndexes = (
    UniqueIndex<ServiceRow, ByEmail>,
    SecondaryIndex<ServiceRow, ByRegion>,
    MultiIndex<ServiceRow, ByTag>,
  );

  #[derive(Clone, Default)]
  struct ServiceSchema {
    services: Table<ServiceRow, ServiceKey, ServiceIndexes>,
  }

  struct ServiceSchemaTxn {
    services: TableTxn<ServiceRow, ServiceKey, ServiceIndexes>,
  }

  impl Schema for ServiceSchema {
    type Txn = ServiceSchemaTxn;

    fn begin(&self) -> Self::Txn {
      ServiceSchemaTxn {
        services: self.services.txn(),
      }
    }

    fn commit(txn: Self::Txn) -> Self {
      Self {
        services: txn.services.commit(),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, old: &Self) {
      self.services.notify_changes_since(&old.services);
    }
  }

  fn make_service_row(i: usize, generation: u64) -> ServiceRow {
    let region = REGIONS[i % REGIONS.len()];
    let team = i % 32;
    let proto = PROTOS[(i / 4) % PROTOS.len()];
    let tier = TIERS[(i / 16) % TIERS.len()];
    Arc::new(Service {
      key: format!("svc/{region}/team-{team:02}/id-{i:06}"),
      email: format!("team-{team:02}/user-{i:06}@example.com"),
      region: region.to_owned(),
      tags: vec![
        format!("proto:{proto}"),
        format!("tier:{tier}"),
        format!("team:{team:02}"),
      ],
      generation,
    })
  }

  fn make_updated_service_row(i: usize, generation: u64) -> ServiceRow {
    let orig_region = REGIONS[i % REGIONS.len()];
    let new_region = REGIONS[(i + 1) % REGIONS.len()];
    let team = i % 32;
    let proto = PROTOS[(i / 4 + 1) % PROTOS.len()];
    let tier = TIERS[(i / 16) % TIERS.len()];
    Arc::new(Service {
      key: format!("svc/{orig_region}/team-{team:02}/id-{i:06}"),
      email: format!("team-{team:02}/user-{i:06}@example.com"),
      region: new_region.to_owned(),
      tags: vec![
        format!("proto:{proto}"),
        format!("tier:{tier}"),
        format!("team:{team:02}"),
      ],
      generation,
    })
  }

  fn build_primary_schema(count: usize) -> PrimaryOnlySchema {
    let base = PrimaryOnlySchema::default();
    let mut tx = base.begin();
    for id in 0..count as u64 {
      tx.orders
        .insert(Order {
          id,
          bucket: "hot",
          price: id.wrapping_mul(31).wrapping_add(7),
        })
        .expect("primary insert succeeds");
    }
    PrimaryOnlySchema::commit(tx)
  }

  fn build_churn_schema(count: usize) -> ChurnSchema {
    let base = ChurnSchema::default();
    let mut tx = base.begin();
    for i in 0..count as u64 {
      let id = i * 2;
      tx.orders
        .insert(Order {
          id,
          bucket: "hot",
          price: id.wrapping_mul(17),
        })
        .expect("churn insert succeeds");
    }
    ChurnSchema::commit(tx)
  }

  fn build_service_schema(count: usize) -> ServiceSchema {
    let base = ServiceSchema::default();
    let mut tx = base.begin();
    for i in 0..count {
      tx.services
        .insert(make_service_row(i, 1))
        .expect("service insert succeeds");
    }
    ServiceSchema::commit(tx)
  }

  #[inline(never)]
  fn step_snapshot_read_get(db: &Radex<PrimaryOnlySchema>, keys: &[u64; 16]) -> u64 {
    let mut acc = 0u64;
    for key in keys {
      let snap = db.read();
      if let Some(order) = snap.orders.get(black_box(key)) {
        acc = acc.wrapping_add(order.price);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_unsync_snapshot_get(db: &unsync::Radex<PrimaryOnlySchema>, keys: &[u64; 16]) -> u64 {
    let mut acc = 0u64;
    for key in keys {
      let snap = db.snapshot();
      if let Some(order) = snap.orders.get(black_box(key)) {
        acc = acc.wrapping_add(order.price);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_query_primary_prefix(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .primary()
      .descendants_inclusive(black_box("svc/us-east-1/team-04/"))
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_query_secondary_exact(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.services.indexes().1.iter_exact(black_box("us-east-1")) {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_query_secondary_prefix(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.services.indexes().1.iter_prefix(black_box("us-")) {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_txn_insert_primary(base: &PrimaryOnlySchema, batch: &[Order; 8]) -> u64 {
    let mut tx = base.begin();
    for &row in batch {
      tx.orders.insert(row).expect("primary insert succeeds");
    }
    let committed = PrimaryOnlySchema::commit(tx);
    let len = committed.orders.len() as u64;
    drop(committed);
    black_box(len)
  }

  #[inline(never)]
  fn step_txn_insert_multi_index(
    base: &ServiceSchema,
    inserts: &[ServiceRow],
    updates: &[ServiceRow],
  ) -> u64 {
    let mut tx = base.begin();
    for row in inserts {
      tx.services
        .insert(Arc::clone(row))
        .expect("multi-index insert succeeds");
    }
    for row in updates {
      tx.services
        .insert(Arc::clone(row))
        .expect("multi-index update succeeds");
    }
    let committed = ServiceSchema::commit(tx);
    let len = committed.services.len() as u64;
    drop(committed);
    black_box(len)
  }

  #[inline(never)]
  fn step_clean_validation_reject(base: &ServiceSchema, dup: &ServiceRow) -> u64 {
    let mut tx = base.begin();
    let err = tx
      .services
      .insert(Arc::clone(dup))
      .expect_err("duplicate email must be rejected");
    let rejected = u64::from(err.kind().is_unique_violation());
    let committed = ServiceSchema::commit(tx);
    let len = committed.services.len() as u64;
    drop(committed);
    black_box(rejected + len)
  }

  #[inline(never)]
  fn step_low_cardinality_churn_256(base: &ChurnSchema) -> u64 {
    let probe_id = 257u64;
    let mid = {
      let mut tx = base.begin();
      tx.orders
        .insert(Order {
          id: probe_id,
          bucket: "hot",
          price: probe_id,
        })
        .expect("churn insert succeeds");
      ChurnSchema::commit(tx)
    };
    let after = {
      let mut tx = mid.begin();
      let removed = tx.orders.remove(&probe_id);
      black_box(removed);
      ChurnSchema::commit(tx)
    };
    let len = after.orders.len() as u64 + mid.orders.len() as u64;
    drop(after);
    drop(mid);
    black_box(len)
  }

  #[inline(never)]
  fn step_snapshot_clone_get(db: &Radex<PrimaryOnlySchema>, keys: &[u64; 16]) -> u64 {
    let mut acc = 0u64;
    for key in keys {
      let snap = db.snapshot();
      if let Some(order) = snap.orders.get(black_box(key)) {
        acc = acc.wrapping_add(order.price);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_sync_write_abort(db: &Radex<PrimaryOnlySchema>, batch: &[Order; 8]) -> u64 {
    let mut tx = db.write();
    for &row in batch {
      tx.orders.insert(row).expect("write insert succeeds");
    }
    let base_len = tx.base().orders.len() as u64;
    tx.abort();
    black_box(base_len)
  }

  #[inline(never)]
  fn step_table_get_miss(snap: &PrimaryOnlySchema, misses: &[u64; 16]) -> u64 {
    let mut miss_count = 0u64;
    for key in misses {
      if black_box(snap.orders.get(black_box(key))).is_none() {
        miss_count += 1;
      }
    }
    black_box(miss_count)
  }

  #[inline(never)]
  fn step_table_longest_prefix(snap: &ServiceSchema, queries: &[String]) -> u64 {
    let mut acc = 0u64;
    for q in queries {
      if let Some(row) = snap.services.longest_prefix(black_box(q.as_str())) {
        acc = acc.wrapping_add(row.generation);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_first_last(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for _ in 0..16 {
      if let Some(first) = black_box(snap.services.first()) {
        acc = acc
          .wrapping_add(first.generation)
          .wrapping_add(first.key.len() as u64);
      }
      if let Some(last) = black_box(snap.services.last()) {
        acc = acc
          .wrapping_add(last.generation)
          .wrapping_add(last.key.len() as u64);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_full(snap: &PrimaryOnlySchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.orders.iter() {
      acc = acc.wrapping_add(black_box(row.price));
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_rev(snap: &PrimaryOnlySchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.orders.iter_rev() {
      acc = acc.wrapping_add(black_box(row.price));
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_prefix(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .iter_prefix(black_box("svc/us-east-1/team-04/"))
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_prefix_rev(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .iter_prefix_rev(black_box("svc/us-east-1/team-04/"))
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_lower_bound(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .iter_lower_bound(black_box("svc/us-east-1/team-04/"))
      .take(16)
    {
      acc = acc
        .wrapping_add(row.generation)
        .wrapping_add(row.key.len() as u64);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_table_iter_reverse_lower_bound(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .iter_reverse_lower_bound(black_box("svc/us-east-1/team-04/z"))
      .take(16)
    {
      acc = acc
        .wrapping_add(row.generation)
        .wrapping_add(row.key.len() as u64);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_unique_index_get(snap: &ServiceSchema, emails: &[String]) -> u64 {
    let mut acc = 0u64;
    for email in emails {
      if let Some(row) = snap.services.indexes().0.get(black_box(email.as_str())) {
        acc = acc.wrapping_add(row.generation);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_unique_index_iter_prefix(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.services.indexes().0.iter_prefix(black_box("team-00/")) {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_secondary_index_count_first_last(snap: &ServiceSchema) -> u64 {
    let idx = &snap.services.indexes().1;
    let mut acc = 0u64;
    for region in black_box(REGIONS) {
      acc = acc.wrapping_add(idx.count_exact(black_box(region)) as u64);
      if let Some(first) = idx.first_exact(black_box(region)) {
        acc = acc.wrapping_add(first.generation);
      }
      if let Some(last) = idx.last_exact(black_box(region)) {
        acc = acc.wrapping_add(last.generation);
      }
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_secondary_index_iter_exact_rev(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .indexes()
      .1
      .iter_exact_rev(black_box("us-east-1"))
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_secondary_index_iter_prefix_rev(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.services.indexes().1.iter_prefix_rev(black_box("us-")) {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_secondary_index_iter_lower_bound(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .indexes()
      .1
      .iter_lower_bound(black_box("eu-west-1"))
      .take(32)
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_multi_index_iter_exact(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap
      .services
      .indexes()
      .2
      .iter_exact(black_box("proto:grpc"))
    {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_multi_index_iter_prefix(snap: &ServiceSchema) -> u64 {
    let mut acc = 0u64;
    for row in snap.services.indexes().2.iter_prefix(black_box("tier:")) {
      acc = acc.wrapping_add(row.generation);
    }
    black_box(acc)
  }

  #[inline(never)]
  fn step_txn_remove_multi_index(base: &ServiceSchema, keys: &[String]) -> u64 {
    let mut tx = base.begin();
    let mut removed = 0u64;
    for key in keys {
      if tx.services.remove(black_box(key.as_str())).is_some() {
        removed += 1;
      }
    }
    let committed = ServiceSchema::commit(tx);
    let len = committed.services.len() as u64;
    drop(committed);
    black_box(removed + len)
  }

  #[inline(never)]
  fn step_txn_remove_prefix(base: &ServiceSchema) -> u64 {
    let mut tx = base.begin();
    let removed = tx
      .services
      .remove_prefix(black_box("svc/us-east-1/team-00/")) as u64;
    let committed = ServiceSchema::commit(tx);
    let len = committed.services.len() as u64;
    drop(committed);
    black_box(removed + len)
  }

  #[inline(never)]
  fn step_txn_remove_where(base: &PrimaryOnlySchema) -> u64 {
    let mut tx = base.begin();
    let removed = tx.orders.remove_where(|row| row.id % 16 == 0) as u64;
    let committed = PrimaryOnlySchema::commit(tx);
    let len = committed.orders.len() as u64;
    drop(committed);
    black_box(removed + len)
  }

  #[inline(never)]
  fn step_txn_clear(base: &PrimaryOnlySchema) -> u64 {
    let mut tx = base.begin();
    let cleared = tx.orders.clear() as u64;
    let committed = PrimaryOnlySchema::commit(tx);
    let len = committed.orders.len() as u64;
    drop(committed);
    black_box(cleared + len)
  }

  #[inline(never)]
  fn step_unsync_write_commit(db: &unsync::Radex<PrimaryOnlySchema>) -> u64 {
    let probe_id = 10_001u64;
    let mid = {
      let mut tx = db.write();
      tx.orders
        .insert(Order {
          id: probe_id,
          bucket: "hot",
          price: probe_id,
        })
        .expect("unsync write insert succeeds");
      tx.commit()
    };
    let after = {
      let mut tx = db.write();
      let removed = tx.orders.remove(&probe_id);
      black_box(removed);
      tx.commit()
    };
    let len = mid.orders.len() as u64 + after.orders.len() as u64;
    drop(after);
    drop(mid);
    black_box(len)
  }

  /// Immutable per-case state built once before any warmup, measurement window, or counted loop.
  enum Fixture {
    Snapshot {
      db: Radex<PrimaryOnlySchema>,
      keys: [u64; 16],
    },
    UnsyncSnapshot {
      db: unsync::Radex<PrimaryOnlySchema>,
      keys: [u64; 16],
    },
    Services(ServiceSchema),
    TxnPrimary {
      base: PrimaryOnlySchema,
      batch: [Order; 8],
    },
    TxnMulti {
      base: ServiceSchema,
      inserts: Vec<ServiceRow>,
      updates: Vec<ServiceRow>,
    },
    Reject {
      base: ServiceSchema,
      dup: ServiceRow,
    },
    Churn(ChurnSchema),
    SyncWrite {
      db: Radex<PrimaryOnlySchema>,
      batch: [Order; 8],
    },
    PrimaryMiss {
      snap: PrimaryOnlySchema,
      misses: [u64; 16],
    },
    PrimarySnap(PrimaryOnlySchema),
    ServicesQueries {
      snap: ServiceSchema,
      queries: Vec<String>,
    },
    TxnRemoveMulti {
      base: ServiceSchema,
      keys: Vec<String>,
    },
    ServicesBase256(ServiceSchema),
    UnsyncDb(unsync::Radex<PrimaryOnlySchema>),
  }

  fn random_keys(seed: u64) -> [u64; 16] {
    let mut rng = SplitMix64::new(seed);
    let mut keys = [0u64; 16];
    for slot in &mut keys {
      *slot = rng.next_u64() % 1_024;
    }
    keys
  }

  fn build_snapshot_read_get() -> Fixture {
    Fixture::Snapshot {
      db: Radex::new(build_primary_schema(1_024)),
      keys: random_keys(0x1C00_0001),
    }
  }

  fn build_unsync_snapshot_get() -> Fixture {
    Fixture::UnsyncSnapshot {
      db: unsync::Radex::new(build_primary_schema(1_024)),
      keys: random_keys(0x1C00_0002),
    }
  }

  fn build_services_1024() -> Fixture {
    Fixture::Services(build_service_schema(1_024))
  }

  fn build_txn_insert_primary() -> Fixture {
    Fixture::TxnPrimary {
      base: build_primary_schema(256),
      batch: core::array::from_fn(|i| Order {
        id: 256 + i as u64,
        bucket: "hot",
        price: (i as u64).wrapping_mul(13),
      }),
    }
  }

  fn build_txn_insert_multi_index() -> Fixture {
    Fixture::TxnMulti {
      base: build_service_schema(256),
      inserts: (256..260).map(|i| make_service_row(i, 1)).collect(),
      updates: (0..4)
        .map(|i| make_updated_service_row(i * 16, 2))
        .collect(),
    }
  }

  fn build_clean_validation_reject() -> Fixture {
    Fixture::Reject {
      base: build_service_schema(256),
      dup: Arc::new(Service {
        key: "svc/us-east-1/team-00/id-999999".to_owned(),
        email: "team-00/user-000000@example.com".to_owned(),
        region: "us-east-1".to_owned(),
        tags: vec!["proto:grpc".to_owned(), "tier:edge".to_owned()],
        generation: 1,
      }),
    }
  }

  fn build_low_cardinality_churn() -> Fixture {
    Fixture::Churn(build_churn_schema(256))
  }

  fn build_sync_write_abort() -> Fixture {
    Fixture::SyncWrite {
      db: Radex::new(build_primary_schema(256)),
      batch: core::array::from_fn(|i| Order {
        id: 256 + i as u64,
        bucket: "hot",
        price: (i as u64).wrapping_mul(19),
      }),
    }
  }

  fn build_table_get_miss() -> Fixture {
    Fixture::PrimaryMiss {
      snap: build_primary_schema(1_024),
      misses: core::array::from_fn(|i| 10_000 + i as u64),
    }
  }

  fn build_primary_snap_256() -> Fixture {
    Fixture::PrimarySnap(build_primary_schema(256))
  }

  fn build_table_longest_prefix() -> Fixture {
    let snap = build_service_schema(1_024);
    let queries = (0..16)
      .map(|i| {
        let region = REGIONS[i % REGIONS.len()];
        let team = i % 32;
        format!("svc/{region}/team-{team:02}/id-{i:06}/endpoint/v1")
      })
      .collect();
    Fixture::ServicesQueries { snap, queries }
  }

  fn build_unique_index_get() -> Fixture {
    let snap = build_service_schema(1_024);
    let queries = (0..16)
      .map(|i| {
        let team = (i * 7) % 32;
        let idx = i * 7;
        format!("team-{team:02}/user-{idx:06}@example.com")
      })
      .collect();
    Fixture::ServicesQueries { snap, queries }
  }

  fn build_txn_remove_multi_index() -> Fixture {
    let base = build_service_schema(256);
    let keys = (0..8)
      .map(|i| {
        let idx = i * 16;
        let region = REGIONS[idx % REGIONS.len()];
        let team = idx % 32;
        format!("svc/{region}/team-{team:02}/id-{idx:06}")
      })
      .collect();
    Fixture::TxnRemoveMulti { base, keys }
  }

  fn build_services_base_256() -> Fixture {
    Fixture::ServicesBase256(build_service_schema(256))
  }

  fn build_unsync_write_commit() -> Fixture {
    Fixture::UnsyncDb(unsync::Radex::new(build_primary_schema(256)))
  }

  fn run_snapshot_read_get(f: &Fixture) -> u64 {
    let Fixture::Snapshot { db, keys } = f else {
      unreachable!("fixture matches case");
    };
    step_snapshot_read_get(db, keys)
  }

  fn run_unsync_snapshot_get(f: &Fixture) -> u64 {
    let Fixture::UnsyncSnapshot { db, keys } = f else {
      unreachable!("fixture matches case");
    };
    step_unsync_snapshot_get(db, keys)
  }

  fn run_query_primary_prefix(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_query_primary_prefix(snap)
  }

  fn run_query_secondary_exact(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_query_secondary_exact(snap)
  }

  fn run_query_secondary_prefix(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_query_secondary_prefix(snap)
  }

  fn run_txn_insert_primary(f: &Fixture) -> u64 {
    let Fixture::TxnPrimary { base, batch } = f else {
      unreachable!("fixture matches case");
    };
    step_txn_insert_primary(base, batch)
  }

  fn run_txn_insert_multi_index(f: &Fixture) -> u64 {
    let Fixture::TxnMulti {
      base,
      inserts,
      updates,
    } = f
    else {
      unreachable!("fixture matches case");
    };
    step_txn_insert_multi_index(base, inserts, updates)
  }

  fn run_clean_validation_reject(f: &Fixture) -> u64 {
    let Fixture::Reject { base, dup } = f else {
      unreachable!("fixture matches case");
    };
    step_clean_validation_reject(base, dup)
  }

  fn run_low_cardinality_churn(f: &Fixture) -> u64 {
    let Fixture::Churn(base) = f else {
      unreachable!("fixture matches case");
    };
    step_low_cardinality_churn_256(base)
  }

  fn run_snapshot_clone_get(f: &Fixture) -> u64 {
    let Fixture::Snapshot { db, keys } = f else {
      unreachable!("fixture matches case");
    };
    step_snapshot_clone_get(db, keys)
  }

  fn run_sync_write_abort(f: &Fixture) -> u64 {
    let Fixture::SyncWrite { db, batch } = f else {
      unreachable!("fixture matches case");
    };
    step_sync_write_abort(db, batch)
  }

  fn run_table_get_miss(f: &Fixture) -> u64 {
    let Fixture::PrimaryMiss { snap, misses } = f else {
      unreachable!("fixture matches case");
    };
    step_table_get_miss(snap, misses)
  }

  fn run_table_longest_prefix(f: &Fixture) -> u64 {
    let Fixture::ServicesQueries { snap, queries } = f else {
      unreachable!("fixture matches case");
    };
    step_table_longest_prefix(snap, queries)
  }

  fn run_table_first_last(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_first_last(snap)
  }

  fn run_table_iter_full(f: &Fixture) -> u64 {
    let Fixture::PrimarySnap(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_full(snap)
  }

  fn run_table_iter_rev(f: &Fixture) -> u64 {
    let Fixture::PrimarySnap(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_rev(snap)
  }

  fn run_table_iter_prefix(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_prefix(snap)
  }

  fn run_table_iter_prefix_rev(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_prefix_rev(snap)
  }

  fn run_table_iter_lower_bound(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_lower_bound(snap)
  }

  fn run_table_iter_reverse_lower_bound(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_table_iter_reverse_lower_bound(snap)
  }

  fn run_unique_index_get(f: &Fixture) -> u64 {
    let Fixture::ServicesQueries { snap, queries } = f else {
      unreachable!("fixture matches case");
    };
    step_unique_index_get(snap, queries)
  }

  fn run_unique_index_iter_prefix(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_unique_index_iter_prefix(snap)
  }

  fn run_secondary_index_count_first_last(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_secondary_index_count_first_last(snap)
  }

  fn run_secondary_index_iter_exact_rev(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_secondary_index_iter_exact_rev(snap)
  }

  fn run_secondary_index_iter_prefix_rev(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_secondary_index_iter_prefix_rev(snap)
  }

  fn run_secondary_index_iter_lower_bound(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_secondary_index_iter_lower_bound(snap)
  }

  fn run_multi_index_iter_exact(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_multi_index_iter_exact(snap)
  }

  fn run_multi_index_iter_prefix(f: &Fixture) -> u64 {
    let Fixture::Services(snap) = f else {
      unreachable!("fixture matches case");
    };
    step_multi_index_iter_prefix(snap)
  }

  fn run_txn_remove_multi_index(f: &Fixture) -> u64 {
    let Fixture::TxnRemoveMulti { base, keys } = f else {
      unreachable!("fixture matches case");
    };
    step_txn_remove_multi_index(base, keys)
  }

  fn run_txn_remove_prefix(f: &Fixture) -> u64 {
    let Fixture::ServicesBase256(base) = f else {
      unreachable!("fixture matches case");
    };
    step_txn_remove_prefix(base)
  }

  fn run_txn_remove_where(f: &Fixture) -> u64 {
    let Fixture::PrimarySnap(base) = f else {
      unreachable!("fixture matches case");
    };
    step_txn_remove_where(base)
  }

  fn run_txn_clear(f: &Fixture) -> u64 {
    let Fixture::PrimarySnap(base) = f else {
      unreachable!("fixture matches case");
    };
    step_txn_clear(base)
  }

  fn run_unsync_write_commit(f: &Fixture) -> u64 {
    let Fixture::UnsyncDb(db) = f else {
      unreachable!("fixture matches case");
    };
    step_unsync_write_commit(db)
  }

  struct Case {
    name: &'static str,
    expect_zero_alloc: bool,
    build: fn() -> Fixture,
    run: fn(&Fixture) -> u64,
  }

  const CASES: &[Case] = &[
    Case {
      name: "snapshot_read_get",
      expect_zero_alloc: true,
      build: build_snapshot_read_get,
      run: run_snapshot_read_get,
    },
    Case {
      name: "unsync_snapshot_get",
      expect_zero_alloc: true,
      build: build_unsync_snapshot_get,
      run: run_unsync_snapshot_get,
    },
    Case {
      name: "query_primary_prefix",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_query_primary_prefix,
    },
    Case {
      name: "query_secondary_exact",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_query_secondary_exact,
    },
    Case {
      name: "query_secondary_prefix",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_query_secondary_prefix,
    },
    Case {
      name: "txn_insert_primary",
      expect_zero_alloc: false,
      build: build_txn_insert_primary,
      run: run_txn_insert_primary,
    },
    Case {
      name: "txn_insert_multi_index",
      expect_zero_alloc: false,
      build: build_txn_insert_multi_index,
      run: run_txn_insert_multi_index,
    },
    Case {
      name: "clean_validation_reject",
      expect_zero_alloc: false,
      build: build_clean_validation_reject,
      run: run_clean_validation_reject,
    },
    Case {
      name: "low_cardinality_churn_256",
      expect_zero_alloc: false,
      build: build_low_cardinality_churn,
      run: run_low_cardinality_churn,
    },
    Case {
      name: "snapshot_clone_get",
      expect_zero_alloc: true,
      build: build_snapshot_read_get,
      run: run_snapshot_clone_get,
    },
    Case {
      name: "sync_write_abort",
      expect_zero_alloc: false,
      build: build_sync_write_abort,
      run: run_sync_write_abort,
    },
    Case {
      name: "table_get_miss",
      expect_zero_alloc: true,
      build: build_table_get_miss,
      run: run_table_get_miss,
    },
    Case {
      name: "table_longest_prefix",
      expect_zero_alloc: true,
      build: build_table_longest_prefix,
      run: run_table_longest_prefix,
    },
    Case {
      name: "table_first_last",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_table_first_last,
    },
    Case {
      name: "table_iter_full",
      expect_zero_alloc: false,
      build: build_primary_snap_256,
      run: run_table_iter_full,
    },
    Case {
      name: "table_iter_rev",
      expect_zero_alloc: false,
      build: build_primary_snap_256,
      run: run_table_iter_rev,
    },
    Case {
      name: "table_iter_prefix",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_table_iter_prefix,
    },
    Case {
      name: "table_iter_prefix_rev",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_table_iter_prefix_rev,
    },
    Case {
      name: "table_iter_lower_bound",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_table_iter_lower_bound,
    },
    Case {
      name: "table_iter_reverse_lower_bound",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_table_iter_reverse_lower_bound,
    },
    Case {
      name: "unique_index_get",
      expect_zero_alloc: true,
      build: build_unique_index_get,
      run: run_unique_index_get,
    },
    Case {
      name: "unique_index_iter_prefix",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_unique_index_iter_prefix,
    },
    Case {
      name: "secondary_index_count_first_last",
      expect_zero_alloc: true,
      build: build_services_1024,
      run: run_secondary_index_count_first_last,
    },
    Case {
      name: "secondary_index_iter_exact_rev",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_secondary_index_iter_exact_rev,
    },
    Case {
      name: "secondary_index_iter_prefix_rev",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_secondary_index_iter_prefix_rev,
    },
    Case {
      name: "secondary_index_iter_lower_bound",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_secondary_index_iter_lower_bound,
    },
    Case {
      name: "multi_index_iter_exact",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_multi_index_iter_exact,
    },
    Case {
      name: "multi_index_iter_prefix",
      expect_zero_alloc: false,
      build: build_services_1024,
      run: run_multi_index_iter_prefix,
    },
    Case {
      name: "txn_remove_multi_index",
      expect_zero_alloc: false,
      build: build_txn_remove_multi_index,
      run: run_txn_remove_multi_index,
    },
    Case {
      name: "txn_remove_prefix",
      expect_zero_alloc: false,
      build: build_services_base_256,
      run: run_txn_remove_prefix,
    },
    Case {
      name: "txn_remove_where",
      expect_zero_alloc: false,
      build: build_primary_snap_256,
      run: run_txn_remove_where,
    },
    Case {
      name: "txn_clear",
      expect_zero_alloc: false,
      build: build_primary_snap_256,
      run: run_txn_clear,
    },
    Case {
      name: "unsync_write_commit",
      expect_zero_alloc: false,
      build: build_unsync_write_commit,
      run: run_unsync_write_commit,
    },
  ];

  fn find_case(name: &str) -> &'static Case {
    CASES.iter().find(|c| c.name == name).unwrap_or_else(|| {
      eprintln!("unknown icount case: `{name}`");
      process::exit(2);
    })
  }

  fn check_cases() {
    for case in CASES {
      let fixture = (case.build)();
      let first = (case.run)(black_box(&fixture));
      let second = (case.run)(black_box(&fixture));
      if first == 0 || first != second {
        eprintln!(
          "icount check failed for `{}`: checksums ({first:#x}, {second:#x}) must be deterministic and non-zero",
          case.name
        );
        process::exit(1);
      }
    }
    println!("icount check ok ({} cases)", CASES.len());
  }

  fn check_alloc_cases() {
    // Prime thread-local storage once before opening any measurement window.
    let _ = measure_alloc(|| 0);
    let mut observed_alloc = false;

    for case in CASES {
      let fixture = (case.build)();
      for _ in 0..WARMUP_ITERS {
        black_box((case.run)(black_box(&fixture)));
      }
      let (sum1, stats1) = measure_alloc(|| (case.run)(black_box(&fixture)));
      let (sum2, stats2) = measure_alloc(|| (case.run)(black_box(&fixture)));
      if sum1 == 0 || sum1 != sum2 {
        eprintln!(
          "icount alloc check failed for `{}`: checksum ({sum1:#x}, {sum2:#x}) must be deterministic and non-zero",
          case.name
        );
        process::exit(1);
      }
      if stats1 != stats2 {
        eprintln!(
          "icount alloc check failed for `{}`: non-deterministic allocations ({stats1:?} vs {stats2:?})",
          case.name
        );
        process::exit(1);
      }
      if stats1.peak_bytes > stats1.alloc_bytes {
        eprintln!(
          "icount alloc check failed for `{}`: peak_bytes ({}) > alloc_bytes ({})",
          case.name, stats1.peak_bytes, stats1.alloc_bytes
        );
        process::exit(1);
      }
      if case.expect_zero_alloc
        && (stats1.alloc_count != 0 || stats1.alloc_bytes != 0 || stats1.peak_bytes != 0)
      {
        eprintln!(
          "icount alloc check failed for `{}`: expected 0 allocations, got {stats1:?}",
          case.name
        );
        process::exit(1);
      }
      if stats1.alloc_count > 0 {
        observed_alloc = true;
      }
    }
    if !observed_alloc {
      eprintln!("icount alloc check failed: no benchmark case recorded any heap allocation");
      process::exit(1);
    }
    println!("icount alloc check ok ({} cases)", CASES.len());
  }

  fn emit_alloc_json(selected: Option<&str>) {
    let _ = measure_alloc(|| 0);

    let targets: Vec<&'static Case> = match selected {
      Some(name) => vec![find_case(name)],
      None => CASES.iter().collect(),
    };

    println!("{{");
    println!("  \"cases\": {{");
    for (idx, case) in targets.iter().enumerate() {
      let fixture = (case.build)();
      for _ in 0..WARMUP_ITERS {
        black_box((case.run)(black_box(&fixture)));
      }
      let (_, stats) = measure_alloc(|| (case.run)(black_box(&fixture)));
      let comma = if idx + 1 < targets.len() { "," } else { "" };
      println!(
        "    \"{}\": {{\"alloc_count\": {}, \"alloc_bytes\": {}, \"peak_bytes\": {}}}{comma}",
        case.name, stats.alloc_count, stats.alloc_bytes, stats.peak_bytes
      );
    }
    println!("  }}");
    println!("}}");
  }

  fn run_counted(name: &str, iters: usize) {
    let case = find_case(name);
    let fixture = (case.build)();
    for _ in 0..WARMUP_ITERS {
      black_box((case.run)(black_box(&fixture)));
    }
    let mut checksum = 0u64;
    for _ in 0..iters {
      checksum = checksum.wrapping_add(black_box((case.run)(black_box(&fixture))));
    }
    black_box(checksum);
    // Fixed-width formatting keeps stdout length identical across k1 and k2 runs.
    println!("{name} {iters:08} {checksum:016x}");
  }

  fn usage() -> ! {
    eprintln!(
      "usage: icount --list | --check | --alloc [--check | <case>] | <case> <iters> | --only <case> --iterations <iters>"
    );
    process::exit(2);
  }

  pub(super) fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
      check_cases();
      return;
    }

    let mut list = false;
    let mut check = false;
    let mut alloc = false;
    let mut only: Option<String> = None;
    let mut iterations: Option<usize> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut idx = 0;
    while idx < args.len() {
      match args[idx].as_str() {
        "--list" => {
          list = true;
          idx += 1;
        }
        "--check" | "--test" => {
          check = true;
          idx += 1;
        }
        "--alloc" => {
          alloc = true;
          idx += 1;
        }
        "--only" => {
          idx += 1;
          if idx >= args.len() {
            usage();
          }
          only = Some(args[idx].clone());
          idx += 1;
        }
        "--iterations" => {
          idx += 1;
          if idx >= args.len() {
            usage();
          }
          iterations = Some(args[idx].parse::<usize>().unwrap_or_else(|_| usage()));
          idx += 1;
        }
        "--bench" => {
          idx += 1;
        }
        flag if flag.starts_with('-') => usage(),
        value => {
          positional.push(value.to_owned());
          idx += 1;
        }
      }
    }

    if list {
      if check || alloc || only.is_some() || iterations.is_some() || !positional.is_empty() {
        usage();
      }
      for case in CASES {
        println!("{}", case.name);
      }
      return;
    }

    if alloc {
      if iterations.is_some() {
        usage();
      }
      if check {
        if only.is_some() || !positional.is_empty() {
          usage();
        }
        check_alloc_cases();
        return;
      }
      let selected = match (only.as_deref(), positional.as_slice()) {
        (Some(name), []) => Some(name),
        (None, [name]) => Some(name.as_str()),
        (None, []) => None,
        _ => usage(),
      };
      emit_alloc_json(selected);
      return;
    }

    if check {
      if only.is_some() || iterations.is_some() || !positional.is_empty() {
        usage();
      }
      check_cases();
      return;
    }

    if only.is_none() && iterations.is_none() && positional.is_empty() {
      check_cases();
      return;
    }

    let (case_name, iters) = match (only, iterations, positional.as_slice()) {
      (Some(name), Some(n), []) => (name, n),
      (None, None, [name, n_str]) => {
        let n = n_str.parse::<usize>().unwrap_or_else(|_| usage());
        (name.clone(), n)
      }
      _ => usage(),
    };

    if iters == 0 {
      eprintln!("iterations must be positive");
      process::exit(2);
    }

    run_counted(&case_name, iters);
  }
}

#[cfg(not(miri))]
fn main() {
  driver::main();
}

#[cfg(miri)]
fn main() {}
