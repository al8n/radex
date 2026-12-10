extern crate alloc;

use alloc::{borrow::Cow, boxed::Box, ffi::CString, string::String, sync::Arc, vec::Vec};
use core::{borrow::Borrow, cmp::Ordering, ffi::CStr};

use radex::{
  CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, QueryKey, RadixKey,
  SecondaryIndex, Table, UniqueIndex, unsync,
};

#[derive(Debug, PartialEq, Eq)]
struct Item {
  id: String,
  code: String,
  group: String,
  tags: Vec<String>,
}

type ItemRow = Arc<Item>;

struct ItemId;
impl PrimaryKey<ItemRow> for ItemId {
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &ItemRow) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct ByCode;
impl KeyExtractor<ItemRow> for ByCode {
  const NAME: &'static str = "items.code";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &ItemRow) -> Option<Self::Ref<'_>> {
    (!row.code.is_empty()).then_some(row.code.as_str())
  }
}

struct ByGroup;
impl KeyExtractor<ItemRow> for ByGroup {
  const NAME: &'static str = "items.group";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &ItemRow) -> Option<Self::Ref<'_>> {
    (!row.group.is_empty()).then_some(row.group.as_str())
  }
}

struct ByTags;
impl MultiKeyExtractor<ItemRow> for ByTags {
  const NAME: &'static str = "items.tags";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
  fn extract(row: &ItemRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type ItemIndexes = (
  UniqueIndex<ItemRow, ByCode>,
  SecondaryIndex<ItemRow, ByGroup>,
  MultiIndex<ItemRow, ByTags>,
);

fn item(id: &str, code: &str, group: &str, tags: &[&str]) -> ItemRow {
  Arc::new(Item {
    id: id.into(),
    code: code.into(),
    group: group.into(),
    tags: tags.iter().map(|t| String::from(*t)).collect(),
  })
}

#[test]
fn empty_and_single_item_table_and_index_iterators() {
  let empty = Table::<ItemRow, ItemId, ItemIndexes>::new();
  assert!(empty.is_empty());
  assert_eq!(empty.len(), 0);
  assert!(empty.first().is_none());
  assert!(empty.last().is_none());
  assert!(empty.get("any").is_none());
  assert!(empty.longest_prefix("any").is_none());
  assert_eq!(empty.iter().count(), 0);
  assert_eq!(empty.iter_rev().count(), 0);
  assert_eq!(empty.iter_prefix("a").count(), 0);
  assert_eq!(empty.iter_prefix_rev("a").count(), 0);
  assert_eq!(empty.iter_lower_bound("a").count(), 0);
  assert_eq!(empty.iter_reverse_lower_bound("z").count(), 0);

  let (uniq, sec, multi) = empty.indexes();
  assert!(uniq.first().is_none() && uniq.last().is_none() && uniq.iter().count() == 0);
  assert!(sec.first().is_none() && sec.last().is_none() && sec.first_exact("g").is_none());
  assert!(multi.first().is_none() && multi.last().is_none() && multi.last_exact("t").is_none());

  // Single-item table & boundary queries.
  let mut tx = empty.txn();
  tx.insert(item("mid", "c-mid", "g-mid", &["t-mid"]))
    .unwrap();
  let one = tx.commit();

  assert_eq!(one.first().unwrap().id, "mid");
  assert_eq!(one.last().unwrap().id, "mid");
  assert_eq!(
    one.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["mid"]
  );
  assert_eq!(
    one.iter_rev().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["mid"]
  );

  assert_eq!(one.iter_lower_bound("a").count(), 1);
  assert_eq!(one.iter_lower_bound("mid").count(), 1);
  assert_eq!(one.iter_lower_bound("mie").count(), 0);

  assert_eq!(one.iter_reverse_lower_bound("z").count(), 1);
  assert_eq!(one.iter_reverse_lower_bound("mid").count(), 1);
  assert_eq!(one.iter_reverse_lower_bound("mic").count(), 0);
}

#[test]
fn lower_bound_and_reverse_lower_bound_matching_go_memdb() {
  // Exact key set from go-memdb TestTxn_LowerBound / TestTxn_ReverseLowerBound.
  let table = Table::<ItemRow, ItemId, ItemIndexes>::new();
  let mut tx = table.txn();
  for (id, grp) in [
    ("00001", "g1"),
    ("00002", "g1"),
    ("00004", "g2"),
    ("00005", "g2"),
    ("00010", "g3"),
    ("10010", "g3"),
  ] {
    tx.insert(item(id, id, grp, &[grp])).unwrap();
  }
  let snap = tx.commit();

  // Primary LowerBound cases.
  let all: Vec<&str> = snap.iter_lower_bound("0").map(|r| r.id.as_str()).collect();
  assert_eq!(
    all,
    alloc::vec!["00001", "00002", "00004", "00005", "00010", "10010"]
  );
  let exact_bound: Vec<&str> = snap
    .iter_lower_bound("00005")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(exact_bound, alloc::vec!["00005", "00010", "10010"]);
  let missing_bound: Vec<&str> = snap
    .iter_lower_bound("00006")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(missing_bound, alloc::vec!["00010", "10010"]);
  assert_eq!(snap.iter_lower_bound("99999").count(), 0);

  // Primary ReverseLowerBound cases.
  let all_rev: Vec<&str> = snap
    .iter_reverse_lower_bound("99999")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(
    all_rev,
    alloc::vec!["10010", "00010", "00005", "00004", "00002", "00001"]
  );
  let exact_rev: Vec<&str> = snap
    .iter_reverse_lower_bound("00005")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(exact_rev, alloc::vec!["00005", "00004", "00002", "00001"]);
  let missing_rev: Vec<&str> = snap
    .iter_reverse_lower_bound("00003")
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(missing_rev, alloc::vec!["00002", "00001"]);
  assert_eq!(snap.iter_reverse_lower_bound("0").count(), 0);

  // UniqueIndex, SecondaryIndex, and MultiIndex lower_bound & reverse_lower_bound.
  let (uniq, sec, multi) = snap.indexes();
  assert_eq!(
    uniq
      .iter_lower_bound("00005")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00005", "00010", "10010"]
  );
  assert_eq!(
    uniq
      .iter_reverse_lower_bound("00004")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00004", "00002", "00001"]
  );
  assert_eq!(
    sec
      .iter_lower_bound("g2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00004", "00005", "00010", "10010"]
  );
  assert_eq!(
    sec
      .iter_reverse_lower_bound("g2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00005", "00004", "00002", "00001"]
  );
  assert_eq!(
    multi
      .iter_lower_bound("g2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00004", "00005", "00010", "10010"]
  );
  assert_eq!(
    multi
      .iter_reverse_lower_bound("g2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["00005", "00004", "00002", "00001"]
  );
}

#[test]
fn first_last_reverse_prefix_and_filter_matching_go_memdb() {
  let table = Table::<ItemRow, ItemId, ItemIndexes>::new();
  let mut tx = table.txn();
  tx.insert(item("my-object", "c-obj", "abc", &["abc1", "abc2"]))
    .unwrap();
  tx.insert(item("my-cool-thing", "c-cool", "xyz", &["xyz1", "xyz2"]))
    .unwrap();
  tx.insert(item(
    "my-other-cool-thing",
    "c-other",
    "xyz",
    &["xyz1", "xyz2", "zyx1"],
  ))
  .unwrap();
  let snap = tx.commit();

  // Primary ordering: "my-cool-thing" < "my-object" < "my-other-cool-thing".
  assert_eq!(snap.first().unwrap().id, "my-cool-thing");
  assert_eq!(snap.last().unwrap().id, "my-other-cool-thing");
  assert_eq!(
    snap
      .iter_prefix("my-")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-cool-thing", "my-object", "my-other-cool-thing"]
  );
  assert_eq!(
    snap
      .iter_prefix_rev("my-")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-object", "my-cool-thing"]
  );

  // Non-unique SecondaryIndex first/last/reverse tie-breaking by primary key.
  let (uniq, sec, multi) = snap.indexes();
  assert_eq!(uniq.first().unwrap().id, "my-cool-thing");
  assert_eq!(uniq.last().unwrap().id, "my-other-cool-thing");
  assert_eq!(
    uniq
      .iter_prefix_rev("c-o")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-object"]
  );

  assert_eq!(sec.first_exact("abc").unwrap().id, "my-object");
  assert_eq!(sec.last_exact("abc").unwrap().id, "my-object");
  assert_eq!(sec.first_exact("xyz").unwrap().id, "my-cool-thing");
  assert_eq!(sec.last_exact("xyz").unwrap().id, "my-other-cool-thing");
  assert_eq!(
    sec
      .iter_exact_rev("xyz")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-cool-thing"]
  );
  assert_eq!(
    sec.iter_rev().map(|r| r.id.as_str()).collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-cool-thing", "my-object"]
  );
  assert_eq!(
    sec
      .iter_prefix_rev("x")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-cool-thing"]
  );

  // MultiIndex first/last/reverse/prefix.
  assert_eq!(multi.first_exact("xyz1").unwrap().id, "my-cool-thing");
  assert_eq!(multi.last_exact("xyz1").unwrap().id, "my-other-cool-thing");
  assert_eq!(multi.last_exact("zyx1").unwrap().id, "my-other-cool-thing");
  assert_eq!(
    multi
      .iter_exact_rev("xyz1")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["my-other-cool-thing", "my-cool-thing"]
  );
  assert_eq!(
    multi
      .iter_prefix("xyz")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec![
      "my-cool-thing",
      "my-other-cool-thing",
      "my-cool-thing",
      "my-other-cool-thing",
    ]
  );
  assert_eq!(
    multi
      .iter_prefix_rev("xyz")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec![
      "my-other-cool-thing",
      "my-cool-thing",
      "my-other-cool-thing",
      "my-cool-thing",
    ]
  );

  // FilterIterator parity: standard Rust iterator filtering over table scan.
  let short_ids: Vec<&str> = snap
    .iter()
    .filter(|r| r.id.len() <= 13)
    .map(|r| r.id.as_str())
    .collect();
  assert_eq!(short_ids, alloc::vec!["my-cool-thing", "my-object"]);

  // Reverse prefix scan with exact prefix match + strict descendants (including empty prefix "").
  let ptbl = Table::<ItemRow, ItemId, ItemIndexes>::new();
  let mut ptx = ptbl.txn();
  ptx.insert(item("", "p", "p", &["p"])).unwrap();
  ptx.insert(item("foo", "foo", "foo", &["foo"])).unwrap();
  ptx
    .insert(item("foobar", "foobar", "foobar", &["foobar"]))
    .unwrap();
  ptx
    .insert(item("foozip", "foozip", "foozip", &["foozip"]))
    .unwrap();
  let psnap = ptx.commit();
  assert_eq!(
    psnap
      .iter_prefix_rev("foo")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["foozip", "foobar", "foo"]
  );
  assert_eq!(
    psnap
      .iter_prefix_rev("")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["foozip", "foobar", "foo", ""]
  );
  assert_eq!(
    psnap
      .indexes()
      .0
      .iter_prefix_rev("foo")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["foozip", "foobar", "foo"]
  );
  assert_eq!(
    psnap
      .indexes()
      .1
      .iter_prefix_rev("foo")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["foozip", "foobar", "foo"]
  );
  assert_eq!(
    psnap
      .indexes()
      .2
      .iter_prefix_rev("foo")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["foozip", "foobar", "foo"]
  );
}

#[test]
fn longest_prefix_matching_go_memdb() {
  // Exact port of go-memdb TestTxn_InsertGet_LongestPrefix.
  let table = Table::<ItemRow, ItemId, UniqueIndex<ItemRow, ByCode>>::new();
  let mut tx = table.txn();
  tx.insert(item("foo", "foo", "", &[])).unwrap();
  tx.insert(item("foozipzap", "foozipzap", "", &[])).unwrap();
  tx.insert(item("", "", "", &[])).unwrap();

  // Check read-your-own-writes inside open TableTxn AND after commit.
  assert_eq!(tx.longest_prefix("foo").unwrap().id, "foo");
  assert_eq!(tx.longest_prefix("foobar").unwrap().id, "foo");
  assert_eq!(tx.longest_prefix("foozip").unwrap().id, "foo");
  assert_eq!(tx.longest_prefix("foozipza").unwrap().id, "foo");
  assert_eq!(tx.longest_prefix("foozipzap").unwrap().id, "foozipzap");
  assert_eq!(tx.longest_prefix("foozipzapzone").unwrap().id, "foozipzap");
  assert_eq!(tx.longest_prefix("funky").unwrap().id, "");
  assert_eq!(tx.longest_prefix("").unwrap().id, "");

  let snap = tx.commit();
  assert_eq!(snap.longest_prefix("foobar").unwrap().id, "foo");
  assert_eq!(
    snap.longest_prefix("foozipzapzone").unwrap().id,
    "foozipzap"
  );
  assert_eq!(snap.longest_prefix("funky").unwrap().id, "");
  assert_eq!(snap.indexes().longest_prefix("foobar").unwrap().id, "foo");
  assert_eq!(
    snap.indexes().longest_prefix("foozipzapzone").unwrap().id,
    "foozipzap"
  );
  // Empty code was omitted from ByCode (ALLOW_MISSING=true), so "funky" has no code ancestor.
  assert!(snap.indexes().longest_prefix("funky").is_none());
}

#[test]
fn deletions_remove_prefix_where_and_clear_on_sync_and_unsync() {
  // 1. Sync Table.
  let table = Table::<ItemRow, ItemId, ItemIndexes>::new();
  let mut tx = table.txn();
  tx.insert(item("my-object", "c1", "abc", &["abc1", "abc1"]))
    .unwrap();
  tx.insert(item("my-cool-thing", "c2", "xyz", &["xyz1", "xyz2"]))
    .unwrap();
  tx.insert(item("my-other-cool-thing", "c3", "xyz", &["xyz1", "xyz2"]))
    .unwrap();
  tx.insert(item("other-keep", "c4", "keep", &["keep1"]))
    .unwrap();

  // Read-your-own-writes inside TableTxn.
  assert_eq!(tx.first().unwrap().id, "my-cool-thing");
  assert_eq!(tx.iter().count(), 4);
  assert_eq!(tx.iter_prefix("my-").count(), 3);
  let snap = tx.commit();

  // Absent remove_prefix / remove_where / remove keep a Clean table clean.
  let mut tx = snap.txn();
  assert_eq!(tx.remove_prefix("zz-"), 0);
  assert!(!tx.is_dirty());
  assert_eq!(tx.remove_where(|r| r.group == "missing"), 0);
  assert!(!tx.is_dirty());
  assert!(tx.remove("missing").is_none());
  assert!(!tx.is_dirty());

  // remove_prefix deletes exact count and cleans up all secondary & multi indexes.
  assert_eq!(tx.remove_prefix("my-"), 3);
  assert!(tx.is_dirty());
  assert_eq!(tx.len(), 1);
  assert_eq!(tx.iter_prefix("my-").count(), 0);
  let snap2 = tx.commit();
  assert_eq!(snap2.len(), 1);
  assert!(snap2.get("my-object").is_none());
  assert!(snap2.indexes().0.get("c1").is_none());
  assert!(snap2.indexes().0.get("c2").is_none());
  assert!(snap2.indexes().0.get("c3").is_none());
  assert_eq!(snap2.indexes().1.count_exact("abc"), 0);
  assert_eq!(snap2.indexes().1.count_exact("xyz"), 0);
  assert_eq!(snap2.indexes().2.count_exact("abc1"), 0);
  assert_eq!(snap2.indexes().2.count_exact("xyz1"), 0);
  assert_eq!(snap2.indexes().0.get("c4").unwrap().id, "other-keep");
  assert_eq!(snap2.indexes().1.count_exact("keep"), 1);

  // remove_where deletes matching rows (models DeleteAll by secondary condition).
  let mut tx = snap.txn();
  assert_eq!(tx.remove_where(|r| r.group == "xyz"), 2);
  let snap3 = tx.commit();
  assert_eq!(snap3.len(), 2);
  assert_eq!(snap3.indexes().1.count_exact("xyz"), 0);
  assert_eq!(snap3.indexes().2.count_exact("xyz1"), 0);
  assert_eq!(snap3.indexes().1.count_exact("abc"), 1);

  // clear deletes every row and empties all secondary indexes.
  let mut tx = snap3.txn();
  assert_eq!(tx.clear(), 2);
  assert!(tx.is_empty());
  let snap_empty = tx.commit();
  assert!(snap_empty.is_empty());
  assert!(snap_empty.indexes().0.is_empty());
  assert!(snap_empty.indexes().1.is_empty());
  assert!(snap_empty.indexes().2.is_empty());

  // clear on an already-empty Clean table keeps it clean.
  let mut tx = snap_empty.txn();
  assert_eq!(tx.clear(), 0);
  assert!(!tx.is_dirty());

  // 2. Same deletion contract on unsync::Table.
  type UnsyncItemIndexes = (
    unsync::UniqueIndex<ItemRow, ByCode>,
    unsync::SecondaryIndex<ItemRow, ByGroup>,
    unsync::MultiIndex<ItemRow, ByTags>,
  );

  let utable = unsync::Table::<ItemRow, ItemId, UnsyncItemIndexes>::new();
  let mut utx = utable.txn();
  utx.insert(item("my-1", "u1", "g", &["t1", "t2"])).unwrap();
  utx.insert(item("my-2", "u2", "g", &["t1"])).unwrap();
  utx.insert(item("keep-3", "u3", "k", &["t3"])).unwrap();
  let usnap = utx.commit();

  let mut utx = usnap.txn();
  assert_eq!(utx.remove_prefix("none"), 0);
  assert!(!utx.is_dirty());
  assert_eq!(utx.remove_prefix("my-"), 2);
  let usnap2 = utx.commit();
  assert_eq!(usnap2.len(), 1);
  assert!(usnap2.indexes().0.get("u1").is_none());
  assert_eq!(usnap2.indexes().1.count_exact("g"), 0);
  assert_eq!(usnap2.indexes().2.count_exact("t1"), 0);

  let mut utx = usnap2.txn();
  assert_eq!(utx.clear(), 1);
  let usnap3 = utx.commit();
  assert!(usnap3.is_empty());
  assert!(usnap3.indexes().0.is_empty());
  assert!(usnap3.indexes().1.is_empty());
  assert!(usnap3.indexes().2.is_empty());
}

#[test]
fn query_key_borrowed_types_across_query_and_delete_methods() {
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct ByteRow {
    key: [u8; 4],
  }
  impl CheapClone for ByteRow {}

  struct ByteKey;
  impl PrimaryKey<ByteRow> for ByteKey {
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    fn extract(row: &ByteRow) -> Self::Ref<'_> {
      &row.key
    }
  }

  let table = Table::<ByteRow, ByteKey>::new();
  let mut tx = table.txn();
  tx.insert(ByteRow { key: *b"aa01" }).unwrap();
  tx.insert(ByteRow { key: *b"aa02" }).unwrap();
  tx.insert(ByteRow { key: *b"bb01" }).unwrap();
  let snap = tx.commit();

  // Borrow<[u8]> forms: &[u8], &Vec<u8>, &[u8; 4], &Box<[u8]>.
  assert_eq!(snap.get(b"aa01".as_slice()).unwrap().key, *b"aa01");
  assert_eq!(snap.get(&b"aa02".to_vec()).unwrap().key, *b"aa02");
  assert_eq!(snap.get(b"bb01").unwrap().key, *b"bb01");
  let boxed: Box<[u8]> = b"aa01".to_vec().into_boxed_slice();
  assert_eq!(snap.get(&boxed).unwrap().key, *b"aa01");
  assert_eq!(snap.iter_prefix(b"aa").count(), 2);
  assert_eq!(snap.iter_prefix_rev(b"aa").count(), 2);
  assert_eq!(snap.iter_lower_bound(b"aa02").count(), 2);
  assert_eq!(snap.iter_reverse_lower_bound(b"aa02").count(), 2);

  // CStr / CString QueryKey lookup.
  #[derive(Debug)]
  struct CRow(CString);
  type CRowArc = Arc<CRow>;

  struct CKey;
  impl PrimaryKey<CRowArc> for CKey {
    type Key = CStr;
    type Ref<'a> = &'a CStr;
    fn extract(row: &CRowArc) -> Self::Ref<'_> {
      row.0.as_c_str()
    }
  }

  let ctable = Table::<CRowArc, CKey>::new();
  let mut ctx = ctable.txn();
  ctx
    .insert(Arc::new(CRow(CString::new("alpha").unwrap())))
    .unwrap();
  let csnap = ctx.commit();
  let query_owned = CString::new("alpha").unwrap();
  assert!(csnap.get(query_owned.as_c_str()).is_some());
  assert!(csnap.get(&query_owned).is_some());

  // Borrow<str> and custom streaming QueryKey<str> across prefix/bounds/remove.
  struct NewtypeStr(String);
  impl Borrow<str> for NewtypeStr {
    fn borrow(&self) -> &str {
      self.0.as_str()
    }
  }

  fn ascii_lower(c: char) -> char {
    c.to_ascii_lowercase()
  }

  struct LowerStr<'a>(&'a str);
  impl RadixKey for LowerStr<'_> {
    type Component<'a>
      = char
    where
      Self: 'a;
    type Owned = char;
    type Iter<'a>
      = core::iter::Map<core::str::Chars<'a>, fn(char) -> char>
    where
      Self: 'a;
    fn components(&self) -> Self::Iter<'_> {
      self.0.chars().map(ascii_lower as fn(char) -> char)
    }
    fn to_owned(c: char) -> char {
      c
    }
    fn compare(owned: &char, walked: char) -> Ordering {
      owned.cmp(&walked)
    }
  }
  impl QueryKey<str> for LowerStr<'_> {
    type Key = Self;
    fn as_query_key(&self) -> &Self::Key {
      self
    }
  }

  let stable = Table::<ItemRow, ItemId>::new();
  let mut stx = stable.txn();
  stx.insert(item("alpha-1", "", "", &[])).unwrap();
  stx.insert(item("alpha-2", "", "", &[])).unwrap();
  stx.insert(item("beta-1", "", "", &[])).unwrap();
  let ssnap = stx.commit();

  assert!(ssnap.get(&NewtypeStr("alpha-1".into())).is_some());
  assert!(ssnap.get(&Cow::Borrowed("beta-1")).is_some());
  assert_eq!(ssnap.iter_prefix(&LowerStr("ALPHA-")).count(), 2);
  assert_eq!(ssnap.iter_lower_bound(&LowerStr("ALPHA-2")).count(), 2);
  assert_eq!(
    ssnap.iter_reverse_lower_bound(&LowerStr("ALPHA-2")).count(),
    2
  );

  let mut stx = ssnap.txn();
  assert_eq!(stx.remove_prefix(&LowerStr("ALPHA-")), 2);
  assert!(stx.remove(&LowerStr("BETA-1")).is_some());
  assert!(stx.is_empty());
}

#[test]
fn query_iterators_do_not_capture_local_query_lifetimes() {
  use radex::{BucketedIter, RowIter, TableTxn};

  // Each helper constructs a local `String` + `Cow<'local, str>` query wrapper and returns the
  // cursor tied ONLY to `&'a`, verifying zero capture of `Q`'s embedded lifetime.
  fn table_prefix<'a>(
    t: &'a Table<ItemRow, ItemId, ItemIndexes>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    t.iter_prefix(&q)
  }

  fn table_prefix_rev<'a>(
    t: &'a Table<ItemRow, ItemId, ItemIndexes>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    t.iter_prefix_rev(&q)
  }

  fn table_lower<'a>(
    t: &'a Table<ItemRow, ItemId, ItemIndexes>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    t.iter_lower_bound(&q)
  }

  fn table_rev_lower<'a>(
    t: &'a Table<ItemRow, ItemId, ItemIndexes>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    t.iter_reverse_lower_bound(&q)
  }

  fn txn_prefix<'a>(
    tx: &'a TableTxn<ItemRow, ItemId, ItemIndexes>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    tx.iter_prefix(&q)
  }

  fn unique_prefix<'a>(
    idx: &'a UniqueIndex<ItemRow, ByCode>,
    raw: &str,
  ) -> RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    idx.iter_prefix(&q)
  }

  fn secondary_exact<'a>(
    idx: &'a SecondaryIndex<ItemRow, ByGroup>,
    raw: &str,
  ) -> BucketedIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    idx.iter_exact(&q)
  }

  fn multi_prefix_rev<'a>(
    idx: &'a MultiIndex<ItemRow, ByTags>,
    raw: &str,
  ) -> BucketedIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    idx.iter_prefix_rev(&q)
  }

  type UnsyncItemIndexes = (
    unsync::UniqueIndex<ItemRow, ByCode>,
    unsync::SecondaryIndex<ItemRow, ByGroup>,
    unsync::MultiIndex<ItemRow, ByTags>,
  );

  fn unsync_table_prefix<'a>(
    t: &'a unsync::Table<ItemRow, ItemId, UnsyncItemIndexes>,
    raw: &str,
  ) -> unsync::RowIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    t.iter_prefix(&q)
  }

  fn unsync_secondary_exact<'a>(
    idx: &'a unsync::SecondaryIndex<ItemRow, ByGroup>,
    raw: &str,
  ) -> unsync::BucketedIter<'a, char, ItemRow> {
    let local = raw.to_ascii_lowercase();
    let q = Cow::Borrowed(local.as_str());
    idx.iter_exact(&q)
  }

  let table = Table::<ItemRow, ItemId, ItemIndexes>::new();
  let mut tx = table.txn();
  tx.insert(item("alpha-1", "c-a1", "eng", &["t-a", "t-b"]))
    .unwrap();
  tx.insert(item("alpha-2", "c-a2", "eng", &["t-b"])).unwrap();
  tx.insert(item("beta-1", "c-b1", "ops", &["t-c"])).unwrap();
  assert_eq!(txn_prefix(&tx, "ALPHA-").count(), 2);
  let snap = tx.commit();

  assert_eq!(
    table_prefix(&snap, "ALPHA-")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["alpha-1", "alpha-2"]
  );
  assert_eq!(
    table_prefix_rev(&snap, "ALPHA-")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["alpha-2", "alpha-1"]
  );
  assert_eq!(
    table_lower(&snap, "ALPHA-2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["alpha-2", "beta-1"]
  );
  assert_eq!(
    table_rev_lower(&snap, "ALPHA-2")
      .map(|r| r.id.as_str())
      .collect::<Vec<_>>(),
    alloc::vec!["alpha-2", "alpha-1"]
  );
  assert_eq!(unique_prefix(&snap.indexes().0, "C-A").count(), 2);
  assert_eq!(secondary_exact(&snap.indexes().1, "ENG").count(), 2);
  assert_eq!(multi_prefix_rev(&snap.indexes().2, "T-").count(), 4);

  #[cfg(feature = "watch")]
  {
    use radex::Watched;

    fn table_prefix_watch<'a>(
      t: &'a Table<ItemRow, ItemId, ItemIndexes>,
      raw: &str,
    ) -> Watched<RowIter<'a, char, ItemRow>> {
      let local = raw.to_ascii_lowercase();
      let q = Cow::Borrowed(local.as_str());
      t.iter_prefix_watch(&q)
    }

    fn secondary_exact_watch<'a>(
      idx: &'a SecondaryIndex<ItemRow, ByGroup>,
      raw: &str,
    ) -> Watched<BucketedIter<'a, char, ItemRow>> {
      let local = raw.to_ascii_lowercase();
      let q = Cow::Borrowed(local.as_str());
      idx.iter_exact_watch(&q)
    }

    assert_eq!(table_prefix_watch(&snap, "ALPHA-").into_value().count(), 2);
    assert_eq!(
      secondary_exact_watch(&snap.indexes().1, "ENG")
        .into_value()
        .count(),
      2
    );
  }

  let utable = unsync::Table::<ItemRow, ItemId, UnsyncItemIndexes>::new();
  let mut utx = utable.txn();
  utx
    .insert(item("alpha-1", "c-a1", "eng", &["t-a"]))
    .unwrap();
  let usnap = utx.commit();
  assert_eq!(unsync_table_prefix(&usnap, "ALPHA-").count(), 1);
  assert_eq!(unsync_secondary_exact(&usnap.indexes().1, "ENG").count(), 1);
}

#[test]
fn index_free_bulk_delete_does_not_clone_removed_rows() {
  use alloc::rc::Rc;
  use core::cell::Cell;

  struct NoCloneOnDeleteRow {
    id: &'static str,
    forbid_clone: Rc<Cell<bool>>,
  }

  impl Clone for NoCloneOnDeleteRow {
    fn clone(&self) -> Self {
      assert!(
        !self.forbid_clone.get(),
        "index-free bulk delete must not clone removed rows"
      );
      Self {
        id: self.id,
        forbid_clone: Rc::clone(&self.forbid_clone),
      }
    }
  }
  impl CheapClone for NoCloneOnDeleteRow {}

  struct NoClonePk;
  impl PrimaryKey<NoCloneOnDeleteRow> for NoClonePk {
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &NoCloneOnDeleteRow) -> Self::Ref<'_> {
      row.id
    }
  }

  let forbid = Rc::new(Cell::new(false));
  let make = |id: &'static str| NoCloneOnDeleteRow {
    id,
    forbid_clone: Rc::clone(&forbid),
  };

  // Sync index-free Table (`Idx = ()`): clear and remove_prefix must not clone removed rows,
  // even while a live snapshot shares the trie.
  let table = Table::<NoCloneOnDeleteRow, NoClonePk>::new();
  let mut tx = table.txn();
  for id in ["aa-1", "aa-2", "aa-3", "bb-1", "bb-2"] {
    tx.insert(make(id)).unwrap();
  }
  let snap = tx.commit();

  forbid.set(true);
  let mut tx_clear = snap.txn();
  assert_eq!(tx_clear.clear(), 5);
  let empty = tx_clear.commit();
  assert!(empty.is_empty());
  assert_eq!(snap.len(), 5);

  let mut tx_prefix = snap.txn();
  assert_eq!(tx_prefix.remove_prefix("aa-"), 3);
  let after_prefix = tx_prefix.commit();
  assert_eq!(after_prefix.len(), 2);

  // On a uniquely owned working copy, index-free `remove_where` also performs zero row clones.
  forbid.set(false);
  let mut tx_unique = Table::<NoCloneOnDeleteRow, NoClonePk>::new().txn();
  for id in ["aa-1", "bb-1", "bb-2"] {
    tx_unique.insert(make(id)).unwrap();
  }
  forbid.set(true);
  assert_eq!(tx_unique.remove_where(|r| r.id.starts_with("bb-")), 2);
  let after_where = tx_unique.commit();
  assert_eq!(after_where.len(), 1);

  // Unsync index-free Table (`Idx = ()`): same zero-clone guarantee.
  forbid.set(false);
  let utable = unsync::Table::<NoCloneOnDeleteRow, NoClonePk>::new();
  let mut utx = utable.txn();
  for id in ["aa-1", "aa-2", "bb-1"] {
    utx.insert(make(id)).unwrap();
  }
  let usnap = utx.commit();

  forbid.set(true);
  let mut utx_clear = usnap.txn();
  assert_eq!(utx_clear.clear(), 3);
  assert!(utx_clear.commit().is_empty());
  assert_eq!(usnap.len(), 3);

  let mut utx_prefix = usnap.txn();
  assert_eq!(utx_prefix.remove_prefix("aa-"), 2);
  assert_eq!(utx_prefix.commit().len(), 1);
}
