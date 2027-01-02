//! Criterion 0.8 benchmark suite for `radex`.
//!
//! Covers five deterministic workload groups designed to track regressions and A/B deltas across
//! storage, bucket, validation, and MVCC snapshot-holder implementations:
//!
//! 1. `snapshot_read_st` & `snapshot_read_mt`: single-threaded and 1/4/8-thread concurrent
//!    `reader.read()` + primary point lookup (directly exercises snapshot-holder contention).
//! 2. `txn_insert_primary` & `txn_insert_multi_index`: primary-only and unique + secondary +
//!    multi-index batch inserts, updates, and clean-table validation rejection.
//! 3. `low_cardinality_secondary_churn`: insert/delete COW cycles on a shared low-cardinality
//!    secondary bucket while live snapshots are held.
//! 4. `query_exact_and_prefix`: exact lookup and prefix range iteration across primary, unique,
//!    secondary, and multi-value indexes.
//! 5. `mixed_rw_mvcc`: 1/4/8 concurrent reader threads under continuous single-writer `commit()`
//!    publication pressure.

#[cfg(not(miri))]
mod bench_impl {
  use std::{
    hint::black_box,
    sync::{
      Arc, Condvar, Mutex,
      atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
  };

  use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
  use radex::{
    CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SecondaryIndex,
    Table, TableTxn, UniqueIndex, sync::Radex, unsync,
  };

  const PROBE_LEN: usize = 256;
  const MT_READS_PER_ITER: usize = 256;
  const REGIONS: [&str; 4] = ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1"];
  const PROTOS: [&str; 4] = ["grpc", "http2", "http3", "quic"];
  const TIERS: [&str; 4] = ["edge", "core", "batch", "archive"];

  /// Inline deterministic PRNG (SplitMix64) so benchmark datasets are reproducible without
  /// external RNG dependencies.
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

  fn deterministic_u64_probes(seed: u64, upper: u64) -> [u64; PROBE_LEN] {
    let mut rng = SplitMix64::new(seed);
    let mut keys = [0u64; PROBE_LEN];
    for slot in &mut keys {
      *slot = rng.next_u64() % upper;
    }
    keys
  }

  struct PoolState {
    epoch: u64,
    iters: u64,
    ready: usize,
    done: usize,
    stop: bool,
    failed: bool,
  }

  /// Panic-safe coordinator/worker synchronization for persistent thread pools.
  ///
  /// Workers register readiness before each epoch, the coordinator starts `Instant::now()`
  /// strictly before waking them, and any participant panic immediately aborts waiting/spinning
  /// peers instead of stranding a barrier.
  struct PoolSync {
    threads: usize,
    state: Mutex<PoolState>,
    cv: Condvar,
    readers_remaining: AtomicUsize,
    failed_fast: AtomicBool,
  }

  impl PoolSync {
    fn new(threads: usize) -> Self {
      Self {
        threads,
        state: Mutex::new(PoolState {
          epoch: 0,
          iters: 0,
          ready: 0,
          done: 0,
          stop: false,
          failed: false,
        }),
        cv: Condvar::new(),
        readers_remaining: AtomicUsize::new(0),
        failed_fast: AtomicBool::new(false),
      }
    }

    fn signal_failure(&self) {
      self.failed_fast.store(true, Ordering::Release);
      self.readers_remaining.store(0, Ordering::Release);
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      state.failed = true;
      state.stop = true;
      self.cv.notify_all();
    }

    fn stop_and_wake(&self) {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      state.stop = true;
      self.cv.notify_all();
    }

    fn begin_batch(&self, iters: u64, track_remaining: bool) -> Instant {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      while state.ready < self.threads && !state.failed && !state.stop {
        state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
      }
      assert!(!state.failed, "benchmark participant panicked");
      state.ready = 0;
      state.done = 0;
      state.iters = iters;
      state.epoch = state.epoch.wrapping_add(1);
      if track_remaining {
        self
          .readers_remaining
          .store(self.threads, Ordering::Release);
      }
      // Capture `Instant::now()` before waking workers so no measured work runs outside timing.
      let start = Instant::now();
      self.cv.notify_all();
      drop(state);
      start
    }

    fn finish_batch(&self) {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      while state.done < self.threads && !state.failed {
        state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
      }
      assert!(!state.failed, "benchmark participant panicked");
    }
  }

  struct PanicSignalGuard<'a> {
    sync: &'a PoolSync,
    armed: bool,
  }

  impl<'a> PanicSignalGuard<'a> {
    fn new(sync: &'a PoolSync) -> Self {
      Self { sync, armed: true }
    }

    fn disarm(&mut self) {
      self.armed = false;
    }
  }

  impl Drop for PanicSignalGuard<'_> {
    fn drop(&mut self) {
      if self.armed {
        self.sync.signal_failure();
      }
    }
  }

  fn spawn_reader_workers(
    db: &Arc<Radex<PrimaryOnlySchema>>,
    sync: &Arc<PoolSync>,
    threads: usize,
    keys: [u64; PROBE_LEN],
    stride: usize,
    track_remaining: bool,
  ) -> Vec<JoinHandle<()>> {
    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
      let db = Arc::clone(db);
      let sync = Arc::clone(sync);
      let offset = (tid * stride) & (PROBE_LEN - 1);

      handles.push(thread::spawn(move || {
        let mut guard = PanicSignalGuard::new(&sync);
        let mut reader = db.reader();
        let _ = reader.read();
        let mut local_epoch = 0u64;
        loop {
          let iters = {
            let mut state = sync.state.lock().unwrap_or_else(|e| e.into_inner());
            state.ready += 1;
            if state.ready == sync.threads {
              sync.cv.notify_all();
            }
            while state.epoch == local_epoch && !state.stop && !state.failed {
              state = sync.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            if state.stop || state.failed {
              break;
            }
            local_epoch = state.epoch;
            state.iters
          };

          let total_ops = iters.saturating_mul(MT_READS_PER_ITER as u64);
          let mut acc = 0u64;
          for step in 0..total_ops {
            let key = keys[((step as usize).wrapping_add(offset)) & (PROBE_LEN - 1)];
            let snap = reader.read();
            if let Some(order) = snap.orders.get(&key) {
              acc = acc.wrapping_add(order.price);
            }
          }
          black_box(acc);
          if track_remaining {
            sync.readers_remaining.fetch_sub(1, Ordering::AcqRel);
          }

          let mut state = sync.state.lock().unwrap_or_else(|e| e.into_inner());
          state.done += 1;
          if state.done == sync.threads {
            sync.cv.notify_all();
          }
        }
        guard.disarm();
      }));
    }
    handles
  }

  /// Persistent reader pool so multi-threaded benchmarks measure concurrent `reader.read()` + lookup
  /// contention rather than OS thread spawn/join overhead.
  struct ReaderPool {
    sync: Arc<PoolSync>,
    handles: Vec<JoinHandle<()>>,
  }

  impl ReaderPool {
    fn new(db: Arc<Radex<PrimaryOnlySchema>>, threads: usize, keys: [u64; PROBE_LEN]) -> Self {
      let sync = Arc::new(PoolSync::new(threads));
      let handles = spawn_reader_workers(&db, &sync, threads, keys, 37, false);
      Self { sync, handles }
    }

    fn run_batch(&self, iters: u64) -> Duration {
      let mut guard = PanicSignalGuard::new(&self.sync);
      let start = self.sync.begin_batch(iters, false);
      self.sync.finish_batch();
      let elapsed = start.elapsed();
      guard.disarm();
      elapsed
    }
  }

  impl Drop for ReaderPool {
    fn drop(&mut self) {
      self.sync.stop_and_wake();
      for handle in self.handles.drain(..) {
        let _ = handle.join();
      }
    }
  }

  /// Persistent reader pool paired with main-thread periodic `commit()` publication so every
  /// iteration overlaps concurrent readers with active writer snapshot publication.
  struct MixedRwPool {
    db: Arc<Radex<PrimaryOnlySchema>>,
    writer_keys: [u64; PROBE_LEN],
    write_cursor: usize,
    write_seq: u64,
    sync: Arc<PoolSync>,
    handles: Vec<JoinHandle<()>>,
  }

  impl MixedRwPool {
    fn new(
      db: Arc<Radex<PrimaryOnlySchema>>,
      readers: usize,
      reader_keys: [u64; PROBE_LEN],
      writer_keys: [u64; PROBE_LEN],
    ) -> Self {
      let sync = Arc::new(PoolSync::new(readers));
      let handles = spawn_reader_workers(&db, &sync, readers, reader_keys, 53, true);
      Self {
        db,
        writer_keys,
        write_cursor: 0,
        write_seq: 0,
        sync,
        handles,
      }
    }

    fn run_batch(&mut self, iters: u64) -> Duration {
      let mut guard = PanicSignalGuard::new(&self.sync);
      let start = self.sync.begin_batch(iters, true);
      let mut did_write = false;
      while (!did_write || self.sync.readers_remaining.load(Ordering::Acquire) > 0)
        && !self.sync.failed_fast.load(Ordering::Acquire)
      {
        let mut tx = self.db.write();
        let id = self.writer_keys[self.write_cursor & (PROBE_LEN - 1)];
        self.write_cursor = self.write_cursor.wrapping_add(1);
        self.write_seq = self.write_seq.wrapping_add(1);
        tx.orders
          .insert(Order {
            id,
            bucket: "hot",
            price: self.write_seq,
          })
          .expect("mixed rw update succeeds");
        black_box(tx.commit());
        did_write = true;
      }
      self.sync.finish_batch();
      let elapsed = start.elapsed();
      guard.disarm();
      elapsed
    }
  }

  impl Drop for MixedRwPool {
    fn drop(&mut self) {
      self.sync.stop_and_wake();
      for handle in self.handles.drain(..) {
        let _ = handle.join();
      }
    }
  }

  pub fn bench_snapshot_read_st(c: &mut Criterion) {
    let schema = build_primary_schema(4_096);
    let sync_db = Radex::new(schema.clone());
    let mut reader = sync_db.reader();
    let _ = reader.read();
    let unsync_db = unsync::Radex::new(schema);
    let keys = deterministic_u64_probes(0xA11C_E001, 4_096);

    let mut group = c.benchmark_group("snapshot_read_st");
    group.throughput(Throughput::Elements(1));

    group.bench_function("read_only", |b| {
      b.iter(|| black_box(reader.read()));
    });

    let mut cursor = 0usize;
    group.bench_function("read_and_get", |b| {
      b.iter(|| {
        let key = keys[cursor & (PROBE_LEN - 1)];
        cursor = cursor.wrapping_add(1);
        let snap = reader.read();
        black_box(snap.orders.get(black_box(&key)).map(|o| o.price))
      });
    });

    let mut unsync_cursor = 0usize;
    group.bench_function("unsync_snapshot_and_get", |b| {
      b.iter(|| {
        let key = keys[unsync_cursor & (PROBE_LEN - 1)];
        unsync_cursor = unsync_cursor.wrapping_add(1);
        let snap = unsync_db.snapshot();
        black_box(snap.orders.get(black_box(&key)).map(|o| o.price))
      });
    });

    group.finish();
  }

  pub fn bench_snapshot_read_mt(c: &mut Criterion) {
    let db = Arc::new(Radex::new(build_primary_schema(4_096)));
    let keys = deterministic_u64_probes(0xB0B0_0002, 4_096);

    let mut group = c.benchmark_group("snapshot_read_mt");
    for threads in [1usize, 4, 8] {
      group.throughput(Throughput::Elements((threads * MT_READS_PER_ITER) as u64));
      let pool = ReaderPool::new(Arc::clone(&db), threads, keys);
      group.bench_with_input(BenchmarkId::new("threads", threads), &threads, |b, _| {
        b.iter_custom(|iters| pool.run_batch(iters));
      });
    }
    group.finish();
  }

  pub fn bench_txn_insert_primary(c: &mut Criterion) {
    const BASE_ROWS: usize = 1_024;
    const BATCH: usize = 256;

    let base = build_primary_schema(BASE_ROWS);
    let insert_rows: Vec<Order> = (0..BATCH as u64)
      .map(|i| Order {
        id: BASE_ROWS as u64 + i,
        bucket: "hot",
        price: i.wrapping_mul(13),
      })
      .collect();
    let update_rows: Vec<Order> = (0..BATCH as u64)
      .map(|i| Order {
        id: i * 4,
        bucket: "hot",
        price: 900_000 + i,
      })
      .collect();

    let mut group = c.benchmark_group("txn_insert_primary");
    group.throughput(Throughput::Elements(BATCH as u64));

    group.bench_function("insert_batch_256", |b| {
      b.iter_batched(
        || Radex::new(base.clone()),
        |db| {
          let mut tx = db.write();
          for &row in &insert_rows {
            tx.orders.insert(row).expect("primary insert succeeds");
          }
          black_box(tx.commit())
        },
        BatchSize::SmallInput,
      );
    });

    group.bench_function("update_batch_256", |b| {
      b.iter_batched(
        || Radex::new(base.clone()),
        |db| {
          let mut tx = db.write();
          for &row in &update_rows {
            tx.orders.insert(row).expect("primary update succeeds");
          }
          black_box(tx.commit())
        },
        BatchSize::SmallInput,
      );
    });

    group.bench_function("unsync_insert_batch_256", |b| {
      b.iter_batched(
        || unsync::Radex::new(base.clone()),
        |db| {
          let mut tx = db.write();
          for &row in &insert_rows {
            tx.orders.insert(row).expect("primary insert succeeds");
          }
          black_box(tx.commit())
        },
        BatchSize::SmallInput,
      );
    });

    group.finish();
  }

  pub fn bench_txn_insert_multi_index(c: &mut Criterion) {
    const BASE_ROWS: usize = 1_024;
    const BATCH: usize = 128;

    let base = build_service_schema(BASE_ROWS);
    let insert_rows: Vec<ServiceRow> = (BASE_ROWS..BASE_ROWS + BATCH)
      .map(|i| make_service_row(i, 1))
      .collect();
    let update_rows: Vec<ServiceRow> = (0..BATCH)
      .map(|i| make_updated_service_row(i * 8, 2))
      .collect();
    // Duplicate email colliding with row 0 while using a fresh primary key, testing clean-table
    // Phase 1 validation rejection before mutation.
    let duplicate_email_row = Arc::new(Service {
      key: "svc/us-east-1/team-00/id-999999".to_owned(),
      email: "team-00/user-000000@example.com".to_owned(),
      region: "us-east-1".to_owned(),
      tags: vec!["proto:grpc".to_owned(), "tier:edge".to_owned()],
      generation: 1,
    });

    let mut group = c.benchmark_group("txn_insert_multi_index");
    group.throughput(Throughput::Elements(BATCH as u64));

    group.bench_function("insert_batch_128", |b| {
      b.iter_batched(
        || Radex::new(base.clone()),
        |db| {
          let mut tx = db.write();
          for row in &insert_rows {
            tx.services
              .insert(Arc::clone(row))
              .expect("multi-index insert succeeds");
          }
          black_box(tx.commit())
        },
        BatchSize::SmallInput,
      );
    });

    group.bench_function("update_batch_128", |b| {
      b.iter_batched(
        || Radex::new(base.clone()),
        |db| {
          let mut tx = db.write();
          for row in &update_rows {
            tx.services
              .insert(Arc::clone(row))
              .expect("multi-index update succeeds");
          }
          black_box(tx.commit())
        },
        BatchSize::SmallInput,
      );
    });

    group.throughput(Throughput::Elements(1));
    group.bench_function("clean_validation_reject", |b| {
      let db = Radex::new(base.clone());
      b.iter(|| {
        let mut tx = db.write();
        let err = tx
          .services
          .insert(Arc::clone(&duplicate_email_row))
          .expect_err("duplicate email must be rejected");
        debug_assert!(err.kind().is_unique_violation());
        black_box(err);
        black_box(tx.commit())
      });
    });

    group.finish();
  }

  pub fn bench_low_cardinality_secondary_churn(c: &mut Criterion) {
    let mut group = c.benchmark_group("low_cardinality_secondary_churn");

    for bucket_size in [64usize, 512, 4_096] {
      let db = Radex::new(build_churn_schema(bucket_size));
      let mut rng = SplitMix64::new(0xC000_0000 ^ bucket_size as u64);
      let mut probe_ids = [0u64; PROBE_LEN];
      let lo = (bucket_size / 2) as u64;
      let span = bucket_size as u64;
      for slot in &mut probe_ids {
        // Odd primary keys fall strictly between the pre-populated even keys `0, 2, ..., 2*(N-1)`
        // near the middle of the sorted bucket, exercising real COW shifts/splits.
        *slot = (lo + (rng.next_u64() % span)) | 1;
      }

      let mut cursor = 0usize;
      group.bench_with_input(
        BenchmarkId::new("insert_delete_cow", bucket_size),
        &bucket_size,
        |b, _| {
          b.iter(|| {
            let probe_id = probe_ids[cursor & (PROBE_LEN - 1)];
            cursor = cursor.wrapping_add(1);

            let snap_before_insert = db.snapshot();
            let mid = {
              let mut tx = db.write();
              tx.orders
                .insert(Order {
                  id: probe_id,
                  bucket: "hot",
                  price: probe_id,
                })
                .expect("churn insert succeeds");
              tx.commit()
            };

            let after = {
              let mut tx = db.write();
              let removed = tx.orders.remove(&probe_id);
              black_box(removed);
              tx.commit()
            };

            black_box((snap_before_insert, mid, after));
          });
        },
      );
    }

    group.finish();
  }

  pub fn bench_query_exact_and_prefix(c: &mut Criterion) {
    const ROWS: usize = 4_096;
    const EXACT_BATCH: usize = 64;

    let db = Radex::new(build_service_schema(ROWS));
    let snap = db.snapshot();

    let mut rng = SplitMix64::new(0xD00D_0004);
    let mut hit_pks = Vec::with_capacity(EXACT_BATCH);
    let mut hit_emails = Vec::with_capacity(EXACT_BATCH);
    let mut miss_pks = Vec::with_capacity(EXACT_BATCH);
    for idx in 0..EXACT_BATCH {
      let i = (rng.next_u64() as usize) % ROWS;
      let region = REGIONS[i % REGIONS.len()];
      let team = i % 32;
      hit_pks.push(format!("svc/{region}/team-{team:02}/id-{i:06}"));
      hit_emails.push(format!("team-{team:02}/user-{i:06}@example.com"));
      miss_pks.push(format!("svc/{region}/team-{team:02}/id-{:06}", ROWS + idx));
    }

    let mut group = c.benchmark_group("query_exact_and_prefix");

    group.bench_function("primary_exact_hit_64", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for pk in &hit_pks {
          if let Some(row) = snap.services.get(black_box(pk.as_str())) {
            sum = sum.wrapping_add(row.generation);
          }
        }
        black_box(sum)
      });
    });

    group.bench_function("primary_exact_miss_64", |b| {
      b.iter(|| {
        let mut hits = 0usize;
        for pk in &miss_pks {
          if snap.services.get(black_box(pk.as_str())).is_some() {
            hits += 1;
          }
        }
        black_box(hits)
      });
    });

    group.bench_function("primary_prefix_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap
          .services
          .primary()
          .descendants_inclusive(black_box("svc/us-east-1/team-04/"))
        {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.bench_function("unique_exact_hit_64", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for email in &hit_emails {
          if let Some(row) = snap.services.indexes().0.get(black_box(email.as_str())) {
            sum = sum.wrapping_add(row.generation);
          }
        }
        black_box(sum)
      });
    });

    group.bench_function("unique_prefix_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap.services.indexes().0.iter_prefix(black_box("team-03/")) {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.bench_function("secondary_exact_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap.services.indexes().1.iter_exact(black_box("us-east-1")) {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.bench_function("secondary_prefix_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap.services.indexes().1.iter_prefix(black_box("us-")) {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.bench_function("multi_exact_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap.services.indexes().2.iter_exact(black_box("team:03")) {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.bench_function("multi_prefix_iter", |b| {
      b.iter(|| {
        let mut sum = 0u64;
        for row in snap.services.indexes().2.iter_prefix(black_box("tier:")) {
          sum = sum.wrapping_add(row.generation);
        }
        black_box(sum)
      });
    });

    group.finish();
  }

  pub fn bench_mixed_rw_mvcc(c: &mut Criterion) {
    let reader_keys = deterministic_u64_probes(0xE111_0005, 4_096);
    let writer_keys = deterministic_u64_probes(0xF222_0006, 4_096);

    let mut group = c.benchmark_group("mixed_rw_mvcc");
    for readers in [1usize, 4, 8] {
      group.throughput(Throughput::Elements((readers * MT_READS_PER_ITER) as u64));
      let db = Arc::new(Radex::new(build_primary_schema(4_096)));
      let mut pool = MixedRwPool::new(db, readers, reader_keys, writer_keys);
      group.bench_with_input(BenchmarkId::new("readers", readers), &readers, |b, _| {
        b.iter_custom(|iters| pool.run_batch(iters));
      });
    }
    group.finish();
  }
}

#[cfg(not(miri))]
criterion::criterion_group!(
  benches,
  bench_impl::bench_snapshot_read_st,
  bench_impl::bench_snapshot_read_mt,
  bench_impl::bench_txn_insert_primary,
  bench_impl::bench_txn_insert_multi_index,
  bench_impl::bench_low_cardinality_secondary_churn,
  bench_impl::bench_query_exact_and_prefix,
  bench_impl::bench_mixed_rw_mvcc,
);

// `cargo miri test --all-targets` runs this harness-less bench binary too, and
// Criterion's startup probes gnuplot through `Command::output` — a foreign call the
// interpreter cannot perform (and timing under an interpreter would be meaningless).
#[cfg(not(miri))]
criterion::criterion_main!(benches);

#[cfg(miri)]
fn main() {}
