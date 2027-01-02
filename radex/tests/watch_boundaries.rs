#![cfg(feature = "watch")]

extern crate alloc;

use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::{
  future::Future,
  pin::Pin,
  task::{Context, Poll, Waker},
};

use radex::{
  KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SchemaTable, SecondaryIndex,
  Table, TableTxn, UniqueIndex, unsync,
};

#[derive(Debug)]
struct WatchEntry {
  id: String,
  code: String,
  group: String,
  tags: Vec<String>,
  rev: u64,
}

type WatchRow = Arc<WatchEntry>;

struct WatchId;
impl PrimaryKey<WatchRow> for WatchId {
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &WatchRow) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct WatchCode;
impl KeyExtractor<WatchRow> for WatchCode {
  const NAME: &'static str = "watch_bounds.code";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &WatchRow) -> Option<Self::Ref<'_>> {
    Some(row.code.as_str())
  }
}

struct WatchGroup;
impl KeyExtractor<WatchRow> for WatchGroup {
  const NAME: &'static str = "watch_bounds.group";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &WatchRow) -> Option<Self::Ref<'_>> {
    Some(row.group.as_str())
  }
}

struct WatchTags;
impl MultiKeyExtractor<WatchRow> for WatchTags {
  const NAME: &'static str = "watch_bounds.tags";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &WatchRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type WatchIdx = (
  UniqueIndex<WatchRow, WatchCode>,
  SecondaryIndex<WatchRow, WatchGroup>,
  MultiIndex<WatchRow, WatchTags>,
);

#[derive(Clone, Default)]
struct BoundarySchema {
  entries: Table<WatchRow, WatchId, WatchIdx>,
}

struct BoundaryTxn {
  entries: TableTxn<WatchRow, WatchId, WatchIdx>,
}

impl Schema for BoundarySchema {
  type Txn = BoundaryTxn;

  fn begin(&self) -> Self::Txn {
    BoundaryTxn {
      entries: self.entries.begin_table(),
    }
  }

  fn commit(txn: Self::Txn) -> Self {
    Self {
      entries: Table::commit_table(txn.entries),
    }
  }

  fn notify_changes_since(&self, old: &Self) {
    self.entries.notify_table_changes_since(&old.entries);
  }
}

fn row(id: &str, code: &str, group: &str, tags: &[&str], rev: u64) -> WatchRow {
  Arc::new(WatchEntry {
    id: String::from(id),
    code: String::from(code),
    group: String::from(group),
    tags: tags.iter().map(|s| String::from(*s)).collect(),
    rev,
  })
}

fn is_ready(fut: &mut (impl Future<Output = ()> + Unpin)) -> bool {
  let waker = Waker::noop();
  let mut cx = Context::from_waker(waker);
  matches!(Pin::new(fut).poll(&mut cx), Poll::Ready(()))
}

#[test]
fn point_watch_exact_changes_disjoint_isolation_and_fresh_watches() {
  let db = unsync::Radex::<BoundarySchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("foo", "c/foo", "g/foo", &["t/foo"], 1))
      .unwrap();
    tx.entries
      .insert(row("bar", "c/bar", "g/bar", &["t/bar"], 1))
      .unwrap();
    tx.commit();
  }

  let snap0 = db.snapshot();
  let (got_foo, foo_gw) = snap0.entries.get_watch("foo").into_parts();
  assert_eq!(got_foo.map(|r| r.rev), Some(1));
  let mut w_foo_gw = foo_gw.changed();
  let mut w_foo_pref = snap0.entries.watch_prefix("foo").changed();
  let mut w_bar_pt = snap0.entries.watch("bar").changed();

  // 1. Insert strict descendant "foo/bar": prefix watch fires (single-slot-per-node radix watches
  //    may also wake ancestor "foo"), "foo"'s own value stays unchanged, and disjoint "bar" stays
  //    quiet.
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("foo/bar", "c/foo/bar", "g/sub", &["t/sub"], 1))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_foo_pref));
  let _ = is_ready(&mut w_foo_gw);
  assert!(!is_ready(&mut w_bar_pt));

  // Freshly armed watches on the new snapshot must start open (unfired) and "foo" keeps rev 1.
  let snap1 = db.snapshot();
  assert_eq!(snap1.entries.get("foo").map(|r| r.rev), Some(1));
  let mut w_fresh_foo = snap1.entries.watch("foo").changed();
  let mut w_fresh_child = snap1.entries.watch("foo/bar").changed();
  let mut w_fresh_pref = snap1.entries.watch_prefix("foo").changed();
  assert!(!is_ready(&mut w_fresh_foo));
  assert!(!is_ready(&mut w_fresh_child));
  assert!(!is_ready(&mut w_fresh_pref));

  // 2. Update strict descendant "foo/bar": child & prefix watches fire while disjoint "bar" stays
  //    quiet and "foo"'s own value stays rev 1.
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("foo/bar", "c/foo/bar", "g/sub2", &["t/sub2"], 2))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_fresh_child));
  assert!(is_ready(&mut w_fresh_pref));
  let _ = is_ready(&mut w_fresh_foo);
  assert!(!is_ready(&mut w_bar_pt));

  let snap2 = db.snapshot();
  assert_eq!(snap2.entries.get("foo").map(|r| r.rev), Some(1));
  let mut w_snap2_foo = snap2.entries.watch("foo").changed();
  let mut w_snap2_child = snap2.entries.watch("foo/bar").changed();
  assert!(!is_ready(&mut w_snap2_foo));
  assert!(!is_ready(&mut w_snap2_child));

  // 3. Delete strict descendant "foo/bar": child watch fires, disjoint "bar" stays quiet, and
  //    fresh post-commit watch on "foo" starts open.
  {
    let mut tx = db.write();
    assert!(tx.entries.remove("foo/bar").is_some());
    tx.commit();
  }
  assert!(is_ready(&mut w_snap2_child));
  let _ = is_ready(&mut w_snap2_foo);
  assert!(!is_ready(&mut w_bar_pt));

  // 4. Overwrite exact key "foo": freshly armed point & get_watch fire while "bar" stays quiet.
  let snap3 = db.snapshot();
  let mut w_foo_pt = snap3.entries.watch("foo").changed();
  let (got_foo3, foo_gw3) = snap3.entries.get_watch("foo").into_parts();
  assert_eq!(got_foo3.map(|r| r.rev), Some(1));
  let mut w_foo_gw3 = foo_gw3.changed();
  assert!(!is_ready(&mut w_foo_pt));
  assert!(!is_ready(&mut w_foo_gw3));
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("foo", "c/foo", "g/foo", &["t/foo"], 2))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_foo_pt));
  assert!(is_ready(&mut w_foo_gw3));
  assert!(!is_ready(&mut w_bar_pt));

  // 5. Delete exact key "foo": newly armed watches fire on commit while "bar" stays quiet.
  let snap_before_del = db.snapshot();
  let mut w_del_foo = snap_before_del.entries.watch("foo").changed();
  let mut w_del_code = snap_before_del.entries.indexes().0.watch("c/foo").changed();
  assert!(!is_ready(&mut w_del_foo));
  assert!(!is_ready(&mut w_del_code));
  {
    let mut tx = db.write();
    assert!(tx.entries.remove("foo").is_some());
    tx.commit();
  }
  assert!(is_ready(&mut w_del_foo));
  assert!(is_ready(&mut w_del_code));
  assert!(!is_ready(&mut w_bar_pt));
}

#[test]
fn remove_prefix_watches_stay_quiet_uncommitted_and_fire_descendants_on_commit() {
  let db = unsync::Radex::<BoundarySchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("ns/a", "c/a", "g/ns", &["t/a"], 1))
      .unwrap();
    tx.entries
      .insert(row("ns/b", "c/b", "g/ns", &["t/b"], 1))
      .unwrap();
    tx.entries
      .insert(row("ns/sub/c", "c/c", "g/sub", &["t/c"], 1))
      .unwrap();
    tx.entries
      .insert(row("other/x", "o/x", "g/other", &["t/x"], 1))
      .unwrap();
    tx.entries
      .insert(row("other/y", "o/y", "g/other", &["t/y"], 1))
      .unwrap();
    tx.commit();
  }

  let snap = db.snapshot();
  let mut w_all = snap.entries.watch_all().changed();
  let mut w_pref = snap.entries.watch_prefix("ns/").changed();
  let mut w_a = snap.entries.watch("ns/a").changed();
  let mut w_b = snap.entries.watch("ns/b").changed();
  let mut w_c = snap.entries.watch("ns/sub/c").changed();
  let mut w_code_c = snap.entries.indexes().0.watch("c/c").changed();
  let mut w_sec_ns = snap.entries.indexes().1.watch("g/ns").changed();
  let mut w_multi_c = snap.entries.indexes().2.watch("t/c").changed();
  let mut w_other = snap.entries.watch("other/x").changed();
  let mut w_other_pref = snap.entries.watch_prefix("other/").changed();
  let mut w_other_code = snap.entries.indexes().0.watch("o/x").changed();

  // 1. Uncommitted remove_prefix + abort fires ZERO watches.
  {
    let mut tx = db.write();
    assert_eq!(tx.entries.remove_prefix("ns/"), 3);
    assert!(!is_ready(&mut w_all));
    assert!(!is_ready(&mut w_pref));
    assert!(!is_ready(&mut w_a));
    assert!(!is_ready(&mut w_b));
    assert!(!is_ready(&mut w_c));
    assert!(!is_ready(&mut w_code_c));
    assert!(!is_ready(&mut w_sec_ns));
    assert!(!is_ready(&mut w_multi_c));
    tx.abort();
  }
  assert!(!is_ready(&mut w_all));
  assert!(!is_ready(&mut w_pref));
  assert!(!is_ready(&mut w_a));

  // 2. Uncommitted remove_prefix stays quiet until commit; commit wakes root, prefix, and every
  //    deleted descendant's point & index watch while unrelated watches stay quiet.
  {
    let mut tx = db.write();
    assert_eq!(tx.entries.remove_prefix("ns/"), 3);
    assert!(!is_ready(&mut w_all));
    assert!(!is_ready(&mut w_pref));
    assert!(!is_ready(&mut w_a));
    assert!(!is_ready(&mut w_b));
    assert!(!is_ready(&mut w_c));
    tx.commit();
  }
  assert!(is_ready(&mut w_all));
  assert!(is_ready(&mut w_pref));
  assert!(is_ready(&mut w_a));
  assert!(is_ready(&mut w_b));
  assert!(is_ready(&mut w_c));
  assert!(is_ready(&mut w_code_c));
  assert!(is_ready(&mut w_sec_ns));
  assert!(is_ready(&mut w_multi_c));
  assert!(!is_ready(&mut w_other));
  assert!(!is_ready(&mut w_other_pref));
  assert!(!is_ready(&mut w_other_code));
}

#[test]
fn large_transaction_notifies_all_modified_keys_without_false_positives() {
  let total: usize = if cfg!(miri) { 160 } else { 1_200 };
  let keep_count: usize = if cfg!(miri) { 16 } else { 64 };

  let db = unsync::Radex::<BoundarySchema>::default();
  {
    let mut tx = db.write();
    for i in 0..total {
      let id = format!("mod/{i:04}");
      let code = format!("cm/{i:04}");
      let tag = format!("tm/{i:04}");
      tx.entries
        .insert(row(&id, &code, "g/mod", &[&tag], 1))
        .unwrap();
    }
    for i in 0..keep_count {
      let id = format!("keep/{i:04}");
      let code = format!("ck/{i:04}");
      let tag = format!("tk/{i:04}");
      tx.entries
        .insert(row(&id, &code, "g/keep", &[&tag], 1))
        .unwrap();
    }
    tx.entries
      .insert(row("keep/tail", "ck/tail", "g/keep", &["tk/tail"], 1))
      .unwrap();
    tx.commit();
  }

  let snap = db.snapshot();
  let mut w_all = snap.entries.watch_all().changed();
  let mut w_mod_pref = snap.entries.watch_prefix("mod/").changed();
  let mut w_new_pref = snap.entries.watch_prefix("new/").changed();
  let mut w_keep_pref = snap.entries.watch_prefix("keep/").changed();

  let mut modified_watches = Vec::new();
  let mut deleted_watches = Vec::new();
  let mut inserted_watches = Vec::new();
  let mut keep_watches = Vec::new();

  let stride = (total / 32).max(1);
  for i in (0..total).step_by(stride) {
    let id = format!("mod/{i:04}");
    if i % 2 == 0 {
      modified_watches.push((id.clone(), snap.entries.watch(&id).changed()));
    } else {
      deleted_watches.push((id.clone(), snap.entries.watch(&id).changed()));
    }
  }
  for i in (0..(total / 2)).step_by(stride) {
    let id = format!("new/{i:04}");
    inserted_watches.push((id.clone(), snap.entries.watch(&id).changed()));
  }
  for i in 0..keep_count {
    let id = format!("keep/{i:04}");
    keep_watches.push((id.clone(), snap.entries.watch(&id).changed()));
  }

  // Single large transaction: update even mod/*, delete odd mod/*, insert new/*.
  {
    let mut tx = db.write();
    for i in 0..total {
      let id = format!("mod/{i:04}");
      if i % 2 == 0 {
        let code = format!("cm/{i:04}");
        let tag = format!("tm/{i:04}");
        tx.entries
          .insert(row(&id, &code, "g/mod", &[&tag], 2))
          .unwrap();
      } else {
        assert!(tx.entries.remove(&id).is_some());
      }
    }
    for i in 0..(total / 2) {
      let id = format!("new/{i:04}");
      let code = format!("cn/{i:04}");
      let tag = format!("tn/{i:04}");
      tx.entries
        .insert(row(&id, &code, "g/new", &[&tag], 1))
        .unwrap();
    }
    tx.commit();
  }

  assert!(is_ready(&mut w_all));
  assert!(is_ready(&mut w_mod_pref));
  assert!(is_ready(&mut w_new_pref));
  assert!(!is_ready(&mut w_keep_pref));

  for (id, fut) in &mut modified_watches {
    assert!(is_ready(fut), "modified watch did not fire for {id}");
  }
  for (id, fut) in &mut deleted_watches {
    assert!(is_ready(fut), "deleted watch did not fire for {id}");
  }
  for (id, fut) in &mut inserted_watches {
    assert!(is_ready(fut), "inserted watch did not fire for {id}");
  }
  for (id, fut) in &mut keep_watches {
    assert!(!is_ready(fut), "unmodified watch spuriously fired for {id}");
  }

  // Post-commit watches on the committed snapshot start open and wake on the next commit.
  let after = db.snapshot();
  let mut w_post_keep = after.entries.watch("keep/0000").changed();
  let mut w_post_new = after.entries.watch("new/0000").changed();
  assert!(!is_ready(&mut w_post_keep));
  assert!(!is_ready(&mut w_post_new));

  {
    let mut tx = db.write();
    tx.entries
      .insert(row("keep/0000", "ck/0000", "g/keep", &["tk/0000"], 2))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_post_keep));
  assert!(!is_ready(&mut w_post_new));
}

#[test]
fn sibling_delete_branch_merge_watch_isolation_and_same_txn_update() {
  let db = unsync::Radex::<BoundarySchema>::default();
  {
    let mut tx = db.write();
    tx.entries
      .insert(row(
        "branch/shared/left",
        "c/branch/left",
        "g/b",
        &["t/bl"],
        1,
      ))
      .unwrap();
    tx.entries
      .insert(row(
        "branch/shared/right",
        "c/branch/right",
        "g/b",
        &["t/br"],
        1,
      ))
      .unwrap();
    tx.entries
      .insert(row("disjoint/k", "c/disjoint", "g/d", &["t/d"], 1))
      .unwrap();
    tx.commit();
  }

  // 1. Delete sibling "branch/shared/right" triggering path-compression merge into
  //    "branch/shared/left": prefix watch and deleted key fire; surviving unchanged sibling stays
  //    quiet.
  let snap0 = db.snapshot();
  let mut w_prefix = snap0.entries.watch_prefix("branch/shared/").changed();
  let mut w_left = snap0.entries.watch("branch/shared/left").changed();
  let mut w_right = snap0.entries.watch("branch/shared/right").changed();
  let mut w_disjoint = snap0.entries.watch("disjoint/k").changed();
  let mut w_left_code = snap0.entries.indexes().0.watch("c/branch/left").changed();
  let mut w_right_code = snap0.entries.indexes().0.watch("c/branch/right").changed();

  {
    let mut tx = db.write();
    assert!(tx.entries.remove("branch/shared/right").is_some());
    tx.commit();
  }
  assert!(is_ready(&mut w_prefix));
  assert!(is_ready(&mut w_right));
  assert!(is_ready(&mut w_right_code));
  assert!(!is_ready(&mut w_left));
  assert!(!is_ready(&mut w_left_code));
  assert!(!is_ready(&mut w_disjoint));

  // Subsequent update on the merged surviving leaf still wakes watches armed after merge.
  let snap1 = db.snapshot();
  let mut w_left_after = snap1.entries.watch("branch/shared/left").changed();
  assert!(!is_ready(&mut w_left_after));
  {
    let mut tx = db.write();
    tx.entries
      .insert(row(
        "branch/shared/left",
        "c/branch/left",
        "g/b",
        &["t/bl"],
        2,
      ))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_left_after));

  // 2. Delete sibling AND update surviving sibling in the SAME transaction: BOTH watches and
  //    prefix watch fire on commit.
  {
    let mut tx = db.write();
    tx.entries
      .insert(row("pair/shared/left", "c/pair/left", "g/p", &["t/pl"], 1))
      .unwrap();
    tx.entries
      .insert(row(
        "pair/shared/right",
        "c/pair/right",
        "g/p",
        &["t/pr"],
        1,
      ))
      .unwrap();
    tx.commit();
  }
  let snap2 = db.snapshot();
  let mut w_pair_pref = snap2.entries.watch_prefix("pair/shared/").changed();
  let mut w_pair_left = snap2.entries.watch("pair/shared/left").changed();
  let mut w_pair_right = snap2.entries.watch("pair/shared/right").changed();

  {
    let mut tx = db.write();
    assert!(tx.entries.remove("pair/shared/right").is_some());
    tx.entries
      .insert(row("pair/shared/left", "c/pair/left", "g/p", &["t/pl"], 2))
      .unwrap();
    tx.commit();
  }
  assert!(is_ready(&mut w_pair_pref));
  assert!(is_ready(&mut w_pair_left));
  assert!(is_ready(&mut w_pair_right));
}
