//! Deterministic single-threaded instruction and branch counting harness for Valgrind Callgrind
//! (`ci/ab_icount.py`).
//!
//! Each row executes a fixed-work `radex` operation starting from an immutable fixture snapshot so
//! running at `n`, `2n`, and `3n` iterations yields strictly linear `Ir`, `Bct`, and `Jmp` totals.

#[cfg(not(miri))]
mod icount_impl {
  use std::{hint::black_box, process, sync::Arc};

  use radex::{
    CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SchemaTable,
    SecondaryIndex, Table, TableTxn, UniqueIndex, sync::Radex, unsync,
  };

  const WARMUP_ITERS: u64 = 8;
  const REGIONS: [&str; 4] = ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1"];
  const PROTOS: [&str; 4] = ["grpc", "http2", "http3", "quic"];
  const TIERS: [&str; 4] = ["edge", "core", "batch", "archive"];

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

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        orders: Table::commit_table(&mut txn.orders),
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

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        orders: Table::commit_table(&mut txn.orders),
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

    fn commit(txn: &mut Self::Txn) -> Self {
      Self {
        services: Table::commit_table(&mut txn.services),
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
    PrimaryOnlySchema::commit(&mut tx)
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
    ChurnSchema::commit(&mut tx)
  }

  fn build_service_schema(count: usize) -> ServiceSchema {
    let base = ServiceSchema::default();
    let mut tx = base.begin();
    for i in 0..count {
      tx.services
        .insert(make_service_row(i, 1))
        .expect("service insert succeeds");
    }
    ServiceSchema::commit(&mut tx)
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
    let committed = PrimaryOnlySchema::commit(&mut tx);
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
    let committed = ServiceSchema::commit(&mut tx);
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
    let committed = ServiceSchema::commit(&mut tx);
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
      ChurnSchema::commit(&mut tx)
    };
    let after = {
      let mut tx = mid.begin();
      let removed = tx.orders.remove(&probe_id);
      black_box(removed);
      ChurnSchema::commit(&mut tx)
    };
    let len = after.orders.len() as u64 + mid.orders.len() as u64;
    drop(after);
    drop(mid);
    black_box(len)
  }

  const ROWS: &[&str] = &[
    "snapshot_read_get",
    "unsync_snapshot_get",
    "query_primary_prefix",
    "query_secondary_exact",
    "query_secondary_prefix",
    "txn_insert_primary",
    "txn_insert_multi_index",
    "clean_validation_reject",
    "low_cardinality_churn_256",
  ];

  fn run_loop(iters: u64, mut f: impl FnMut() -> u64) -> u64 {
    // Fixed warm-up before the measured loop warms TLS (e.g. `arc-swap` debt slots) and
    // allocator tcache identically across `n`, `2n`, and `3n` runs so the constant offset cancels.
    for _ in 0..WARMUP_ITERS {
      black_box(f());
    }
    let mut checksum = 0u64;
    for _ in 0..iters {
      checksum = checksum.wrapping_add(black_box(f()));
    }
    black_box(checksum)
  }

  fn run_row(row_name: &str, iters: u64) -> Option<u64> {
    let checksum = match row_name {
      "snapshot_read_get" => {
        let db = Radex::new(build_primary_schema(1_024));
        let mut rng = SplitMix64::new(0x1C00_0001);
        let mut keys = [0u64; 16];
        for slot in &mut keys {
          *slot = rng.next_u64() % 1_024;
        }
        run_loop(iters, || step_snapshot_read_get(&db, &keys))
      }
      "unsync_snapshot_get" => {
        let db = unsync::Radex::new(build_primary_schema(1_024));
        let mut rng = SplitMix64::new(0x1C00_0002);
        let mut keys = [0u64; 16];
        for slot in &mut keys {
          *slot = rng.next_u64() % 1_024;
        }
        run_loop(iters, || step_unsync_snapshot_get(&db, &keys))
      }
      "query_primary_prefix" => {
        let snap = build_service_schema(1_024);
        run_loop(iters, || step_query_primary_prefix(&snap))
      }
      "query_secondary_exact" => {
        let snap = build_service_schema(1_024);
        run_loop(iters, || step_query_secondary_exact(&snap))
      }
      "query_secondary_prefix" => {
        let snap = build_service_schema(1_024);
        run_loop(iters, || step_query_secondary_prefix(&snap))
      }
      "txn_insert_primary" => {
        let base = build_primary_schema(256);
        let batch: [Order; 8] = core::array::from_fn(|i| Order {
          id: 256 + i as u64,
          bucket: "hot",
          price: (i as u64).wrapping_mul(13),
        });
        run_loop(iters, || step_txn_insert_primary(&base, &batch))
      }
      "txn_insert_multi_index" => {
        let base = build_service_schema(256);
        let inserts: Vec<ServiceRow> = (256..260).map(|i| make_service_row(i, 1)).collect();
        let updates: Vec<ServiceRow> = (0..4)
          .map(|i| make_updated_service_row(i * 16, 2))
          .collect();
        run_loop(iters, || {
          step_txn_insert_multi_index(&base, &inserts, &updates)
        })
      }
      "clean_validation_reject" => {
        let base = build_service_schema(256);
        let dup = Arc::new(Service {
          key: "svc/us-east-1/team-00/id-999999".to_owned(),
          email: "team-00/user-000000@example.com".to_owned(),
          region: "us-east-1".to_owned(),
          tags: vec!["proto:grpc".to_owned(), "tier:edge".to_owned()],
          generation: 1,
        });
        run_loop(iters, || step_clean_validation_reject(&base, &dup))
      }
      "low_cardinality_churn_256" => {
        let base = build_churn_schema(256);
        run_loop(iters, || step_low_cardinality_churn_256(&base))
      }
      _ => return None,
    };
    Some(checksum)
  }

  fn usage() -> ! {
    eprintln!("usage: icount --list | --test | --only <row> --iterations <n>");
    process::exit(2);
  }

  pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // `cargo test --all-targets` runs `harness = false` bench binaries with empty args
    // (or forwards user test flags such as `--test`). Run a 1-iteration smoke check.
    if args.is_empty() || args.iter().any(|arg| arg == "--test") {
      for &row in ROWS {
        let checksum = run_row(row, 1).expect("known icount row");
        black_box(checksum);
      }
      return;
    }

    let mut list = false;
    let mut only: Option<String> = None;
    let mut iterations: Option<u64> = None;
    let mut saw_bench = false;

    let mut i = 0;
    while i < args.len() {
      match args[i].as_str() {
        "--list" => {
          list = true;
          i += 1;
        }
        "--only" => {
          i += 1;
          if i >= args.len() {
            usage();
          }
          only = Some(args[i].clone());
          i += 1;
        }
        "--iterations" => {
          i += 1;
          if i >= args.len() {
            usage();
          }
          let Ok(n) = args[i].parse() else {
            usage();
          };
          iterations = Some(n);
          i += 1;
        }
        "--bench" => {
          saw_bench = true;
          i += 1;
        }
        _ if saw_bench => {
          // Ignore trailing Criterion flags when invoked via plain `cargo bench`.
          i += 1;
        }
        _ => usage(),
      }
    }

    if saw_bench && !list && only.is_none() {
      println!("icount: skipping under generic `cargo bench`; invoke via `ci/ab_icount.py`");
      return;
    }

    if usize::from(list) + usize::from(only.is_some()) != 1 {
      usage();
    }

    if list {
      if iterations.is_some() {
        usage();
      }
      for &row in ROWS {
        println!("{row}");
      }
      return;
    }

    let Some(row_name) = only else {
      usage();
    };
    let Some(iters) = iterations else {
      usage();
    };
    if iters == 0 {
      usage();
    }

    let Some(checksum) = run_row(&row_name, iters) else {
      eprintln!("unknown row `{row_name}`");
      process::exit(1);
    };
    println!("{row_name} {iters} {checksum}");
  }
}

#[cfg(not(miri))]
fn main() {
  icount_impl::run();
}

#[cfg(miri)]
fn main() {}
