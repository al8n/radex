//! End-to-end runnable example demonstrating reactive watches on [`radex::sync::Radex`]:
//!
//! 1. Single-key atomic read + arm (`Table::get_watch`)
//! 2. Composing multiple table/index/prefix watches with [`WatchSet`] and [`WatchSet::track`]
//! 3. Blocking waits across threads (`block_wait` / `block_wait_timeout`) and async waits
//!    (`changed().await`, plus `changed_timeout::<TokioRuntime>` when the `tokio` feature is
//!    enabled)
//!
//! ```sh
//! cargo run -p radex --features derive,watch --example watch
//! cargo run -p radex --features derive,tokio --example watch
//! ```

use std::{sync::Arc, thread, time::Duration};

use radex::{
  KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SecondaryIndex, Table,
  TableIndex, UniqueIndex, WatchSet, sync::Radex,
};

#[derive(Debug)]
struct Service {
  id: u64,
  name: String,
  datacenter: String,
  tags: Vec<String>,
}

type ServiceRow = Arc<Service>;

struct ServiceId;

impl PrimaryKey<ServiceRow> for ServiceId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &ServiceRow) -> Self::Ref<'_> {
    &row.id
  }
}

struct ByName;

impl KeyExtractor<ServiceRow> for ByName {
  const NAME: &'static str = "services.name";
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &ServiceRow) -> Option<Self::Ref<'_>> {
    (!row.name.is_empty()).then_some(row.name.as_str())
  }
}

struct ByDatacenter;

impl KeyExtractor<ServiceRow> for ByDatacenter {
  const NAME: &'static str = "services.datacenter";
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &ServiceRow) -> Option<Self::Ref<'_>> {
    (!row.datacenter.is_empty()).then_some(row.datacenter.as_str())
  }
}

struct ByTag;

impl MultiKeyExtractor<ServiceRow> for ByTag {
  const NAME: &'static str = "services.tags";
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &ServiceRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

#[derive(Clone, Default, TableIndex)]
#[radex(row = ServiceRow, pk = ServiceId)]
struct ServiceIndexes {
  name: UniqueIndex<ServiceRow, ByName>,
  datacenter: SecondaryIndex<ServiceRow, ByDatacenter>,
  tags: MultiIndex<ServiceRow, ByTag>,
}

#[derive(Clone, Default, Schema)]
struct CatalogSchema {
  services: Table<ServiceRow, ServiceId, ServiceIndexes>,
}

fn main() {
  let db = Radex::<CatalogSchema>::default();
  let mut reader = db.reader();

  // 1. Atomic read + arm on a single key, then wake from another thread after publish.
  let snap0 = db.snapshot();
  let watched_id1 = snap0.services.get_watch(&1u64);
  assert!(watched_id1.value().is_none());

  let writer_db = db.clone();
  let writer = thread::spawn(move || {
    thread::sleep(Duration::from_millis(20));
    let mut tx = writer_db.write();
    tx.services
      .insert(Arc::new(Service {
        id: 1,
        name: "api-gateway".into(),
        datacenter: "us-east".into(),
        tags: vec!["edge".into(), "tls-v1.3".into()],
      }))
      .unwrap();
    tx.commit();
  });

  watched_id1.into_watch().block_wait();
  writer.join().unwrap();
  assert_eq!(
    reader.read().services.get(&1u64).unwrap().name,
    "api-gateway"
  );

  // 2. Compose multiple watches (primary key + secondary exact + multi-index prefix) into one
  //    WatchSet using `Watched::track_in` / `WatchSet::track` — the go-memdb WatchSet pattern.
  let snap1 = db.snapshot();
  let mut ws = WatchSet::new();
  let _gateway = snap1
    .services
    .indexes()
    .name
    .get_watch("api-gateway")
    .track_in(&mut ws);
  let eu_count = ws
    .track(
      snap1
        .services
        .indexes()
        .datacenter
        .iter_exact_watch("eu-west"),
    )
    .count();
  let tls_count = snap1
    .services
    .indexes()
    .tags
    .iter_prefix_watch("tls-")
    .map(Iterator::count)
    .track_in(&mut ws);
  assert_eq!(eu_count, 0);
  assert_eq!(tls_count, 1);

  // Before any write lands, a zero-duration timeout returns false without blocking.
  let snap1_timeout_ws = WatchSet::from(snap1.services.watch_all());
  assert!(!snap1_timeout_ws.block_wait_timeout(Duration::ZERO));

  // Publish a new service matching the `eu-west` and `tls-` watches from a background thread.
  let writer_db = db.clone();
  let writer = thread::spawn(move || {
    thread::sleep(Duration::from_millis(20));
    let mut tx = writer_db.write();
    tx.services
      .insert(Arc::new(Service {
        id: 2,
        name: "billing".into(),
        datacenter: "eu-west".into(),
        tags: vec!["payments".into(), "tls-mtls".into()],
      }))
      .unwrap();
    tx.commit();
  });

  assert!(ws.block_wait_timeout(Duration::from_secs(2)));
  writer.join().unwrap();

  let snap2 = db.snapshot();
  assert_eq!(
    snap2.services.indexes().datacenter.count_exact("eu-west"),
    1
  );
  assert_eq!(snap2.services.indexes().tags.iter_prefix("tls-").count(), 2);

  // 3. Async `WatchSet::changed().await` (runtime-agnostic; works on tokio, smol, embassy, etc.).
  let rt = tokio::runtime::Builder::new_current_thread()
    .enable_time()
    .build()
    .unwrap();
  rt.block_on(async {
    let mut async_ws = WatchSet::new();
    async_ws.push(snap2.services.watch(&3u64));
    async_ws.push(snap2.services.indexes().datacenter.watch("ap-south"));

    let db_clone = db.clone();
    let handle = tokio::spawn(async move {
      tokio::time::sleep(Duration::from_millis(15)).await;
      let mut tx = db_clone.write();
      tx.services
        .insert(Arc::new(Service {
          id: 3,
          name: "search".into(),
          datacenter: "ap-south".into(),
          tags: vec!["rust".into()],
        }))
        .unwrap();
      tx.commit();
    });

    #[cfg(feature = "tokio")]
    async_ws
      .changed_timeout::<radex::TokioRuntime>(Duration::from_secs(2))
      .await
      .expect("watch set should wake before timeout");

    #[cfg(not(feature = "tokio"))]
    async_ws.changed().await;

    handle.await.unwrap();
  });

  let final_snap = reader.read();
  println!(
    "watched catalog converged: {} services (latest={})",
    final_snap.services.len(),
    final_snap.services.get(&3u64).unwrap().name,
  );
}
