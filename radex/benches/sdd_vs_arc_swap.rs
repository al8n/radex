//! Head-to-head Criterion benchmark comparing `radex::sync::Radex` (`sdd` EBR) against an
//! equivalent `arc_swap::ArcSwap`-backed MVCC holder on the exact same `Table` and workload.
//!
//! Run locally or in CI with:
//! `cargo bench -p radex --bench sdd_vs_arc_swap -- --quick`

#[cfg(not(miri))]
mod suite {
  use core::{
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::Duration,
  };
  use std::{
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::Instant,
  };

  use arc_swap::ArcSwap;
  use criterion::{BenchmarkId, Criterion, Throughput};
  use radex::{CheapClone, PrimaryKey, Schema, Table, TableTxn, sync::Radex};

  const PROBE_LEN: usize = 256;
  const MT_READS_PER_ITER: usize = 2_048;
  const MIXED_READS_PER_ITER: usize = 1_024;
  const READER_COUNTS: &[usize] = &[1, 4, 8];

  #[derive(Clone, Copy)]
  struct SplitMix64(u64);

  impl SplitMix64 {
    const fn new(seed: u64) -> Self {
      Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
      self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
      let mut z = self.0;
      z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
      z ^ (z >> 31)
    }
  }

  fn deterministic_u64_probes(seed: u64, upper: u64) -> [u64; PROBE_LEN] {
    let mut rng = SplitMix64::new(seed);
    let mut out = [0u64; PROBE_LEN];
    for slot in &mut out {
      *slot = rng.next_u64() % upper;
    }
    out
  }

  #[derive(Clone, Copy, Debug)]
  struct Order {
    id: u64,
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

  #[derive(Clone, Default)]
  struct BenchSchema {
    orders: Table<Order, OrderId>,
  }

  struct BenchSchemaTxn {
    orders: TableTxn<Order, OrderId>,
  }

  impl Schema for BenchSchema {
    type Txn = BenchSchemaTxn;

    #[inline]
    fn begin(&self) -> Self::Txn {
      BenchSchemaTxn {
        orders: self.orders.txn(),
      }
    }

    #[inline]
    fn commit(txn: Self::Txn) -> Self {
      Self {
        orders: txn.orders.commit(),
      }
    }

    #[cfg(feature = "watch")]
    #[inline]
    fn notify_changes_since(&self, old: &Self) {
      self.orders.notify_changes_since(&old.orders);
    }
  }

  fn build_schema(rows: usize) -> BenchSchema {
    let mut orders = Table::<Order, OrderId>::new().txn();
    for id in 0..rows as u64 {
      orders
        .insert(Order {
          id,
          price: 1_000 + id,
        })
        .expect("seed insert succeeds");
    }
    BenchSchema {
      orders: orders.commit(),
    }
  }

  /// Apples-to-apples `arc-swap` MVCC holder mirroring `radex::sync::Radex`'s single-writer
  /// publish discipline.
  struct ArcSwapRadex<S> {
    state: ArcSwap<S>,
    writer: Mutex<()>,
  }

  impl<S> ArcSwapRadex<S> {
    fn new(initial: S) -> Self {
      Self {
        state: ArcSwap::from_pointee(initial),
        writer: Mutex::new(()),
      }
    }

    #[inline]
    fn load_guard(&self) -> arc_swap::Guard<Arc<S>> {
      self.state.load()
    }

    #[inline]
    fn load_full(&self) -> Arc<S> {
      self.state.load_full()
    }
  }

  impl<S: Schema> ArcSwapRadex<S> {
    #[inline]
    fn write_commit(&self, f: impl FnOnce(&mut S::Txn)) -> Arc<S> {
      let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
      let base = self.state.load_full();
      let mut txn = base.begin();
      f(&mut txn);
      let next = Arc::new(S::commit(txn));
      let prev = self.state.swap(Arc::clone(&next));
      #[cfg(feature = "watch")]
      next.notify_changes_since(&prev);
      drop(guard);
      drop(prev);
      drop(base);
      next
    }
  }

  struct PoolState {
    epoch: u64,
    iters: u64,
    ready: usize,
    done: usize,
    stop: bool,
    failed: bool,
  }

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

    fn begin_batch(&self, iters: u64, track_remaining: bool) -> Instant {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      while state.ready < self.threads && !state.failed {
        state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
      }
      assert!(!state.failed, "benchmark worker pool aborted");
      state.ready = 0;
      state.done = 0;
      state.iters = iters;
      if track_remaining {
        self
          .readers_remaining
          .store(self.threads, Ordering::Release);
      }
      state.epoch = state.epoch.wrapping_add(1);
      let start = Instant::now();
      self.cv.notify_all();
      start
    }

    fn finish_batch(&self) {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      while state.done < self.threads && !state.failed {
        state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
      }
      assert!(!state.failed, "benchmark worker pool aborted");
    }

    fn fail_and_wake(&self) {
      self.failed_fast.store(true, Ordering::Release);
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      state.failed = true;
      self.cv.notify_all();
    }

    fn stop_and_wake(&self) {
      let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
      state.stop = true;
      self.cv.notify_all();
    }
  }

  struct PanicSignalGuard<'a> {
    sync: &'a PoolSync,
    armed: bool,
  }

  impl<'a> PanicSignalGuard<'a> {
    const fn new(sync: &'a PoolSync) -> Self {
      Self { sync, armed: true }
    }

    fn disarm(&mut self) {
      self.armed = false;
    }
  }

  impl Drop for PanicSignalGuard<'_> {
    fn drop(&mut self) {
      if self.armed {
        self.sync.fail_and_wake();
      }
    }
  }

  #[derive(Clone, Copy)]
  struct WorkerConfig {
    threads: usize,
    reads_per_iter: usize,
    stride: usize,
    track_remaining: bool,
  }

  fn spawn_workers<H, F>(
    holder: &Arc<H>,
    sync: &Arc<PoolSync>,
    keys: [u64; PROBE_LEN],
    cfg: WorkerConfig,
    read_op: F,
  ) -> Vec<JoinHandle<()>>
  where
    H: Send + Sync + 'static,
    F: Fn(&H, u64) -> u64 + Copy + Send + 'static,
  {
    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
      let holder = Arc::clone(holder);
      let sync = Arc::clone(sync);
      let offset = (tid * cfg.stride) & (PROBE_LEN - 1);

      handles.push(thread::spawn(move || {
        let mut guard = PanicSignalGuard::new(&sync);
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

          let total_ops = iters.saturating_mul(cfg.reads_per_iter as u64);
          let mut acc = 0u64;
          for step in 0..total_ops {
            let key = keys[((step as usize).wrapping_add(offset)) & (PROBE_LEN - 1)];
            acc = acc.wrapping_add(read_op(&holder, key));
          }
          black_box(acc);
          if cfg.track_remaining {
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

  struct ReadPool {
    sync: Arc<PoolSync>,
    handles: Vec<JoinHandle<()>>,
  }

  impl ReadPool {
    fn new<H, F>(holder: Arc<H>, threads: usize, keys: [u64; PROBE_LEN], read_op: F) -> Self
    where
      H: Send + Sync + 'static,
      F: Fn(&H, u64) -> u64 + Copy + Send + 'static,
    {
      let sync = Arc::new(PoolSync::new(threads));
      let handles = spawn_workers(
        &holder,
        &sync,
        keys,
        WorkerConfig {
          threads,
          reads_per_iter: MT_READS_PER_ITER,
          stride: 37,
          track_remaining: false,
        },
        read_op,
      );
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

  impl Drop for ReadPool {
    fn drop(&mut self) {
      self.sync.stop_and_wake();
      for handle in self.handles.drain(..) {
        let _ = handle.join();
      }
    }
  }

  struct MixedPool<H, W> {
    holder: Arc<H>,
    write_op: W,
    writer_keys: [u64; PROBE_LEN],
    write_cursor: usize,
    write_seq: u64,
    sync: Arc<PoolSync>,
    handles: Vec<JoinHandle<()>>,
  }

  impl<H, W> MixedPool<H, W>
  where
    H: Send + Sync + 'static,
    W: Fn(&H, u64, u64),
  {
    fn new<F>(
      holder: Arc<H>,
      readers: usize,
      reader_keys: [u64; PROBE_LEN],
      writer_keys: [u64; PROBE_LEN],
      read_op: F,
      write_op: W,
    ) -> Self
    where
      F: Fn(&H, u64) -> u64 + Copy + Send + 'static,
    {
      let sync = Arc::new(PoolSync::new(readers));
      let handles = spawn_workers(
        &holder,
        &sync,
        reader_keys,
        WorkerConfig {
          threads: readers,
          reads_per_iter: MIXED_READS_PER_ITER,
          stride: 53,
          track_remaining: true,
        },
        read_op,
      );
      Self {
        holder,
        write_op,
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
        let id = self.writer_keys[self.write_cursor & (PROBE_LEN - 1)];
        self.write_cursor = self.write_cursor.wrapping_add(1);
        self.write_seq = self.write_seq.wrapping_add(1);
        (self.write_op)(&self.holder, id, self.write_seq);
        did_write = true;
      }
      self.sync.finish_batch();
      let elapsed = start.elapsed();
      guard.disarm();
      elapsed
    }
  }

  impl<H, W> Drop for MixedPool<H, W> {
    fn drop(&mut self) {
      self.sync.stop_and_wake();
      for handle in self.handles.drain(..) {
        let _ = handle.join();
      }
    }
  }

  #[inline]
  fn sdd_read_lookup(db: &Radex<BenchSchema>, key: u64) -> u64 {
    let snap = db.read();
    snap.orders.get(&key).map_or(0, |o| o.price)
  }

  #[inline]
  fn sdd_snapshot_lookup(db: &Radex<BenchSchema>, key: u64) -> u64 {
    let snap = db.snapshot();
    snap.orders.get(&key).map_or(0, |o| o.price)
  }

  #[inline]
  fn arc_swap_guard_lookup(db: &ArcSwapRadex<BenchSchema>, key: u64) -> u64 {
    let snap = db.load_guard();
    snap.orders.get(&key).map_or(0, |o| o.price)
  }

  #[inline]
  fn arc_swap_full_lookup(db: &ArcSwapRadex<BenchSchema>, key: u64) -> u64 {
    let snap = db.load_full();
    snap.orders.get(&key).map_or(0, |o| o.price)
  }

  #[inline]
  fn sdd_write_update(db: &Radex<BenchSchema>, id: u64, seq: u64) {
    let mut tx = db.write();
    tx.orders
      .insert(Order { id, price: seq })
      .expect("sdd update succeeds");
    black_box(tx.commit());
  }

  #[inline]
  fn arc_swap_write_update(db: &ArcSwapRadex<BenchSchema>, id: u64, seq: u64) {
    black_box(db.write_commit(|tx| {
      tx.orders
        .insert(Order { id, price: seq })
        .expect("arc-swap update succeeds");
    }));
  }

  pub fn bench_short_read_st(c: &mut Criterion) {
    let schema = build_schema(4_096);
    let sdd_db = Radex::new(schema.clone());
    let as_db = ArcSwapRadex::new(schema);

    let mut group = c.benchmark_group("holder_short_read_st");
    group.throughput(Throughput::Elements(1));

    group.bench_function("sdd_read_guard", |b| {
      b.iter(|| black_box(sdd_db.read()));
    });
    group.bench_function("sdd_snapshot", |b| {
      b.iter(|| black_box(sdd_db.snapshot()));
    });
    group.bench_function("arc_swap_guard", |b| {
      b.iter(|| black_box(as_db.load_guard()));
    });
    group.bench_function("arc_swap_load_full", |b| {
      b.iter(|| black_box(as_db.load_full()));
    });

    group.finish();
  }

  pub fn bench_short_read_mt(c: &mut Criterion) {
    let schema = build_schema(4_096);
    let sdd_db = Arc::new(Radex::new(schema.clone()));
    let as_db = Arc::new(ArcSwapRadex::new(schema));
    let keys = deterministic_u64_probes(0x5DD0_0001, 4_096);

    let mut group = c.benchmark_group("holder_short_read_mt");
    for &threads in READER_COUNTS {
      group.throughput(Throughput::Elements((threads * MT_READS_PER_ITER) as u64));

      let sdd_pool = ReadPool::new(Arc::clone(&sdd_db), threads, keys, sdd_read_lookup);
      group.bench_with_input(
        BenchmarkId::new("sdd_read_guard", threads),
        &threads,
        |b, _| b.iter_custom(|iters| sdd_pool.run_batch(iters)),
      );
      drop(sdd_pool);

      let as_guard_pool = ReadPool::new(Arc::clone(&as_db), threads, keys, arc_swap_guard_lookup);
      group.bench_with_input(
        BenchmarkId::new("arc_swap_guard", threads),
        &threads,
        |b, _| b.iter_custom(|iters| as_guard_pool.run_batch(iters)),
      );
      drop(as_guard_pool);

      let as_full_pool = ReadPool::new(Arc::clone(&as_db), threads, keys, arc_swap_full_lookup);
      group.bench_with_input(
        BenchmarkId::new("arc_swap_load_full", threads),
        &threads,
        |b, _| b.iter_custom(|iters| as_full_pool.run_batch(iters)),
      );
      drop(as_full_pool);
    }
    group.finish();
  }

  pub fn bench_snapshot_clone_mt(c: &mut Criterion) {
    let schema = build_schema(4_096);
    let sdd_db = Arc::new(Radex::new(schema.clone()));
    let as_db = Arc::new(ArcSwapRadex::new(schema));
    let keys = deterministic_u64_probes(0x5DD0_0002, 4_096);

    let mut group = c.benchmark_group("holder_snapshot_clone_mt");
    for &threads in READER_COUNTS {
      group.throughput(Throughput::Elements((threads * MT_READS_PER_ITER) as u64));

      let sdd_pool = ReadPool::new(Arc::clone(&sdd_db), threads, keys, sdd_snapshot_lookup);
      group.bench_with_input(
        BenchmarkId::new("sdd_snapshot", threads),
        &threads,
        |b, _| b.iter_custom(|iters| sdd_pool.run_batch(iters)),
      );
      drop(sdd_pool);

      let as_full_pool = ReadPool::new(Arc::clone(&as_db), threads, keys, arc_swap_full_lookup);
      group.bench_with_input(
        BenchmarkId::new("arc_swap_load_full", threads),
        &threads,
        |b, _| b.iter_custom(|iters| as_full_pool.run_batch(iters)),
      );
      drop(as_full_pool);
    }
    group.finish();
  }

  pub fn bench_mixed_rw_mt(c: &mut Criterion) {
    let reader_keys = deterministic_u64_probes(0x5DD0_0003, 4_096);
    let writer_keys = deterministic_u64_probes(0x5DD0_0004, 4_096);

    let mut group = c.benchmark_group("holder_mixed_rw_mt");
    for &readers in READER_COUNTS {
      group.throughput(Throughput::Elements(
        (readers * MIXED_READS_PER_ITER) as u64,
      ));

      let sdd_db = Arc::new(Radex::new(build_schema(4_096)));
      let mut sdd_guard_pool = MixedPool::new(
        Arc::clone(&sdd_db),
        readers,
        reader_keys,
        writer_keys,
        sdd_read_lookup,
        sdd_write_update,
      );
      group.bench_with_input(
        BenchmarkId::new("sdd_read_guard", readers),
        &readers,
        |b, _| b.iter_custom(|iters| sdd_guard_pool.run_batch(iters)),
      );
      drop(sdd_guard_pool);

      let mut sdd_snap_pool = MixedPool::new(
        sdd_db,
        readers,
        reader_keys,
        writer_keys,
        sdd_snapshot_lookup,
        sdd_write_update,
      );
      group.bench_with_input(
        BenchmarkId::new("sdd_snapshot", readers),
        &readers,
        |b, _| b.iter_custom(|iters| sdd_snap_pool.run_batch(iters)),
      );
      drop(sdd_snap_pool);

      let as_db = Arc::new(ArcSwapRadex::new(build_schema(4_096)));
      let mut as_guard_pool = MixedPool::new(
        Arc::clone(&as_db),
        readers,
        reader_keys,
        writer_keys,
        arc_swap_guard_lookup,
        arc_swap_write_update,
      );
      group.bench_with_input(
        BenchmarkId::new("arc_swap_guard", readers),
        &readers,
        |b, _| b.iter_custom(|iters| as_guard_pool.run_batch(iters)),
      );
      drop(as_guard_pool);

      let mut as_full_pool = MixedPool::new(
        as_db,
        readers,
        reader_keys,
        writer_keys,
        arc_swap_full_lookup,
        arc_swap_write_update,
      );
      group.bench_with_input(
        BenchmarkId::new("arc_swap_load_full", readers),
        &readers,
        |b, _| b.iter_custom(|iters| as_full_pool.run_batch(iters)),
      );
      drop(as_full_pool);
    }
    group.finish();
  }
}

#[cfg(not(miri))]
criterion::criterion_group!(
  benches,
  suite::bench_short_read_st,
  suite::bench_short_read_mt,
  suite::bench_snapshot_clone_mt,
  suite::bench_mixed_rw_mt,
);

#[cfg(not(miri))]
criterion::criterion_main!(benches);

#[cfg(miri)]
fn main() {}
