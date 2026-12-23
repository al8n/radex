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
  use radex::{BucketedIter, ExactBucketIter, RowIter, TableTxn};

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
  ) -> ExactBucketIter<'a, ItemRow> {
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
  ) -> unsync::ExactBucketIter<'a, ItemRow> {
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
    ) -> Watched<ExactBucketIter<'a, ItemRow>> {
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

  #[derive(Debug)]
  struct TrackedCloneRow {
    id: &'static str,
    clones: Rc<Cell<usize>>,
    total_clones: Rc<Cell<usize>>,
  }

  impl Clone for TrackedCloneRow {
    fn clone(&self) -> Self {
      self.clones.set(self.clones.get() + 1);
      self.total_clones.set(self.total_clones.get() + 1);
      Self {
        id: self.id,
        clones: Rc::clone(&self.clones),
        total_clones: Rc::clone(&self.total_clones),
      }
    }
  }
  impl CheapClone for TrackedCloneRow {}

  struct TrackedPk;
  impl PrimaryKey<TrackedCloneRow> for TrackedPk {
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &TrackedCloneRow) -> Self::Ref<'_> {
      row.id
    }
  }

  let total = Rc::new(Cell::new(0));
  let make = |id: &'static str| -> (TrackedCloneRow, Rc<Cell<usize>>) {
    let c = Rc::new(Cell::new(0));
    (
      TrackedCloneRow {
        id,
        clones: Rc::clone(&c),
        total_clones: Rc::clone(&total),
      },
      c,
    )
  };

  // --- Sync index-free Table (`Idx = ()`) with live shared snapshots ---

  // 1. Single-row shared leaf: `remove_where(|_| true)` must clone 0 times.
  let table_one = Table::<TrackedCloneRow, TrackedPk>::new();
  let mut tx = table_one.txn();
  let (only_row, only_clones) = make("only");
  tx.insert(only_row).unwrap();
  let snap_one = tx.commit();
  total.set(0);
  only_clones.set(0);
  let mut tx = snap_one.txn();
  assert_eq!(tx.remove_where(|_| true), 1);
  assert!(tx.commit().is_empty());
  assert_eq!(snap_one.len(), 1);
  assert_eq!(only_clones.get(), 0);
  assert_eq!(total.get(), 0);

  // 2. Multi-row table with disjoint leaves & wholly-selected multi-level subtrees.
  let table = Table::<TrackedCloneRow, TrackedPk>::new();
  let mut tx = table.txn();
  let (r_a, _) = make("a");
  let (r_a1, c_a1) = make("a1");
  let (r_a11, c_a11) = make("a11");
  let (r_a2, _) = make("a2");
  let (r_b, _) = make("b");
  for r in [r_a, r_a1, r_a11, r_a2, r_b] {
    tx.insert(r).unwrap();
  }
  let snap = tx.commit();

  // clear() -> 0 clones.
  total.set(0);
  let mut tx_clear = snap.txn();
  assert_eq!(tx_clear.clear(), 5);
  assert!(tx_clear.commit().is_empty());
  assert_eq!(snap.len(), 5);
  assert_eq!(total.get(), 0);

  // remove_prefix("a") -> 0 clones.
  total.set(0);
  let mut tx_prefix = snap.txn();
  assert_eq!(tx_prefix.remove_prefix("a"), 4);
  assert_eq!(tx_prefix.commit().len(), 1);
  assert_eq!(total.get(), 0);

  // remove_where matching all rows -> uses primary.clear(), 0 clones.
  total.set(0);
  let mut tx_all = snap.txn();
  assert_eq!(tx_all.remove_where(|_| true), 5);
  assert!(tx_all.commit().is_empty());
  assert_eq!(total.get(), 0);

  // remove_where matching a single shared leaf ("b") -> uses delete_prefix, 0 clones.
  total.set(0);
  let mut tx_leaf = snap.txn();
  assert_eq!(tx_leaf.remove_where(|r| r.id == "b"), 1);
  let after_leaf = tx_leaf.commit();
  assert_eq!(after_leaf.len(), 4);
  assert!(after_leaf.get("b").is_none());
  assert_eq!(total.get(), 0);

  // remove_where matching wholly-selected multi-level subtree ("a", "a1", "a11", "a2") ->
  // coalesces to delete_prefix("a"), 0 clones across the entire subtree!
  total.set(0);
  let mut tx_subtree = snap.txn();
  assert_eq!(tx_subtree.remove_where(|r| r.id.starts_with('a')), 4);
  let after_subtree = tx_subtree.commit();
  assert_eq!(
    after_subtree.iter().map(|r| r.id).collect::<Vec<_>>(),
    alloc::vec!["b"]
  );
  assert_eq!(total.get(), 0);

  // remove_where on kept ancestor ("a") + wholly-selected child subtree ("a1", "a11") ->
  // 0 clones of removed rows "a1" and "a11"!
  c_a1.set(0);
  c_a11.set(0);
  let mut tx_child = snap.txn();
  assert_eq!(tx_child.remove_where(|r| r.id.starts_with("a1")), 2);
  let after_child = tx_child.commit();
  assert_eq!(
    after_child.iter().map(|r| r.id).collect::<Vec<_>>(),
    alloc::vec!["a", "a2", "b"]
  );
  assert_eq!(c_a1.get(), 0);
  assert_eq!(c_a11.get(), 0);

  // remove_where on mixed subtree (selecting "a", "a1", "a11", keeping "a2" and "b") plus
  // empty key "": verifies exact surviving keys and 0 clones of leaf/wholly-selected rows.
  let table_mix = Table::<TrackedCloneRow, TrackedPk>::new();
  let mut tx = table_mix.txn();
  let (m_empty, _) = make("");
  let (m_a, _) = make("a");
  let (m_a1, cm_a1) = make("a1");
  let (m_a11, cm_a11) = make("a11");
  let (m_a2, cm_a2) = make("a2");
  let (m_b, cm_b) = make("b");
  for r in [m_empty, m_a, m_a1, m_a11, m_a2, m_b] {
    tx.insert(r).unwrap();
  }
  let snap_mix = tx.commit();
  cm_a1.set(0);
  cm_a11.set(0);
  cm_a2.set(0);
  cm_b.set(0);
  let mut tx_mix = snap_mix.txn();
  assert_eq!(
    tx_mix.remove_where(|r| matches!(r.id, "" | "a" | "a1" | "a11" | "b")),
    5
  );
  let after_mix = tx_mix.commit();
  assert_eq!(
    after_mix.iter().map(|r| r.id).collect::<Vec<_>>(),
    alloc::vec!["a2"]
  );
  assert_eq!(snap_mix.len(), 6);
  assert_eq!(cm_a1.get(), 0);
  assert_eq!(cm_a11.get(), 0);
  assert_eq!(cm_a2.get(), 0);
  assert_eq!(cm_b.get(), 0);

  // --- Unsync index-free Table (`Idx = ()`) with live shared snapshot ---
  let utable = unsync::Table::<TrackedCloneRow, TrackedPk>::new();
  let mut utx = utable.txn();
  let (ua, _) = make("a");
  let (ua1, _) = make("a1");
  let (ua11, _) = make("a11");
  let (ub, _) = make("b");
  for r in [ua, ua1, ua11, ub] {
    utx.insert(r).unwrap();
  }
  let usnap = utx.commit();

  total.set(0);
  let mut utx_clear = usnap.txn();
  assert_eq!(utx_clear.clear(), 4);
  assert!(utx_clear.commit().is_empty());
  assert_eq!(usnap.len(), 4);
  assert_eq!(total.get(), 0);

  total.set(0);
  let mut utx_all = usnap.txn();
  assert_eq!(utx_all.remove_where(|_| true), 4);
  assert!(utx_all.commit().is_empty());
  assert_eq!(total.get(), 0);

  total.set(0);
  let mut utx_sub = usnap.txn();
  assert_eq!(utx_sub.remove_where(|r| r.id.starts_with('a')), 3);
  let uafter = utx_sub.commit();
  assert_eq!(
    uafter.iter().map(|r| r.id).collect::<Vec<_>>(),
    alloc::vec!["b"]
  );
  assert_eq!(total.get(), 0);

  // Unsync mixed subtree: select "a" and "a11", keep "a1" and "b".
  let mut utx_mix = usnap.txn();
  assert_eq!(utx_mix.remove_where(|r| matches!(r.id, "a" | "a11")), 2);
  let uafter_mix = utx_mix.commit();
  assert_eq!(
    uafter_mix.iter().map(|r| r.id).collect::<Vec<_>>(),
    alloc::vec!["a1", "b"]
  );
  assert_eq!(usnap.len(), 4);
}

#[test]
fn exact_bucket_iter_send_sync_independent_of_key_and_traits() {
  use alloc::{format, rc::Rc};
  use radex::{Bucket, ExactBucketIter};

  fn assert_send_sync<T: Send + Sync>(_val: T) {}

  // Compile-time Send + Sync probe with non-Send, non-Sync index key `[Rc<str>]` and Send + Sync
  // row `u64`.
  struct U64Pk;
  impl PrimaryKey<u64> for U64Pk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &u64) -> Self::Ref<'_> {
      row
    }
  }

  struct NonSendSecKey;
  impl KeyExtractor<u64> for NonSendSecKey {
    const NAME: &'static str = "non_send.sec";
    type Key = [Rc<str>];
    type Ref<'a> = Vec<Rc<str>>;
    fn extract(_row: &u64) -> Option<Self::Ref<'_>> {
      Some(alloc::vec![Rc::from("group")])
    }
  }

  struct NonSendMultiKey;
  impl MultiKeyExtractor<u64> for NonSendMultiKey {
    const NAME: &'static str = "non_send.multi";
    type Key = [Rc<str>];
    type Ref<'a> = Vec<Rc<str>>;
    type Iter<'a> = core::iter::Once<Vec<Rc<str>>>;
    fn extract(_row: &u64) -> Self::Iter<'_> {
      core::iter::once(alloc::vec![Rc::from("tag")])
    }
  }

  type NonSendIndexes = (
    SecondaryIndex<u64, NonSendSecKey>,
    MultiIndex<u64, NonSendMultiKey>,
  );

  let tbl = Table::<u64, U64Pk, NonSendIndexes>::new();
  let mut tx = tbl.txn();
  for id in 1..=70u64 {
    tx.insert(id).unwrap();
  }
  let snap = tx.commit();

  let sec_key: [Rc<str>; 1] = [Rc::from("group")];
  let multi_key: [Rc<str>; 1] = [Rc::from("tag")];
  let missing_key: [Rc<str>; 1] = [Rc::from("missing")];

  assert_send_sync(snap.indexes().0.iter_exact(sec_key.as_slice()));
  assert_send_sync(snap.indexes().0.iter_exact_rev(sec_key.as_slice()));
  assert_send_sync(snap.indexes().1.iter_exact(multi_key.as_slice()));
  assert_send_sync(snap.indexes().1.iter_exact_rev(multi_key.as_slice()));
  #[cfg(feature = "watch")]
  {
    assert_send_sync(snap.indexes().0.iter_exact_watch(sec_key.as_slice()));
    assert_send_sync(snap.indexes().1.iter_exact_watch(multi_key.as_slice()));
  }

  // Runtime ExactSizeIterator, DoubleEndedIterator, FusedIterator, Clone, Debug on Tree bucket
  // (70 rows > SMALL_PROMOTE_THRESHOLD) and empty lookup.
  let mut empty_iter: ExactBucketIter<'_, u64> =
    snap.indexes().0.iter_exact(missing_key.as_slice());
  assert_eq!(empty_iter.len(), 0);
  assert_eq!(empty_iter.size_hint(), (0, Some(0)));
  assert_eq!(format!("{empty_iter:?}"), "[]");
  assert!(empty_iter.next().is_none());
  assert!(empty_iter.next_back().is_none());
  assert!(empty_iter.next().is_none());

  let mut fwd = snap.indexes().0.iter_exact(sec_key.as_slice());
  assert_eq!(fwd.len(), 70);
  assert_eq!(fwd.next().copied(), Some(1));
  assert_eq!(fwd.next_back().copied(), Some(70));
  assert_eq!(fwd.len(), 68);
  let cloned_fwd = fwd.clone();
  assert_eq!(cloned_fwd.len(), 68);
  assert_eq!(
    cloned_fwd.copied().collect::<Vec<_>>(),
    (2..=69).collect::<Vec<_>>()
  );
  assert_eq!(fwd.next().copied(), Some(2));
  assert_eq!(fwd.next_back().copied(), Some(69));
  assert_eq!(fwd.len(), 66);

  let mut rev = snap.indexes().0.iter_exact_rev(sec_key.as_slice());
  assert_eq!(rev.len(), 70);
  assert_eq!(rev.next().copied(), Some(70));
  assert_eq!(rev.next_back().copied(), Some(1));
  assert_eq!(rev.len(), 68);
  let cloned_rev = rev.clone();
  assert_eq!(
    cloned_rev.copied().collect::<Vec<_>>(),
    (2..=69).rev().collect::<Vec<_>>()
  );

  // Small & Single buckets + Debug output + unsync ExactBucketIter.
  let small_tbl = unsync::Table::<u64, U64Pk, unsync::SecondaryIndex<u64, NonSendSecKey>>::new();
  let mut utx = small_tbl.txn();
  for id in [10u64, 20, 30] {
    utx.insert(id).unwrap();
  }
  let usnap = utx.commit();
  let mut ufwd: unsync::ExactBucketIter<'_, u64> = usnap.indexes().iter_exact(sec_key.as_slice());
  assert_eq!(format!("{ufwd:?}"), "[10, 20, 30]");
  assert_eq!(ufwd.len(), 3);
  let urev = usnap.indexes().iter_exact_rev(sec_key.as_slice());
  assert_eq!(format!("{urev:?}"), "[30, 20, 10]");
  assert_eq!(ufwd.next().copied(), Some(10));
  assert_eq!(ufwd.next_back().copied(), Some(30));
  assert_eq!(ufwd.clone().copied().collect::<Vec<_>>(), alloc::vec![20]);
  assert_eq!(ufwd.next().copied(), Some(20));
  assert!(ufwd.next().is_none());
  assert!(ufwd.next().is_none());

  // BucketIter Clone does not require Row: Clone.
  #[derive(Debug, PartialEq, Eq)]
  struct NoCloneRow(u32);
  let b = Bucket::single(NoCloneRow(42));
  let b_iter = b.iter();
  let b_iter_clone = b_iter.clone();
  assert_eq!(format!("{b_iter:?}"), "[NoCloneRow(42)]");
  assert_eq!(
    b_iter_clone.collect::<Vec<_>>(),
    alloc::vec![&NoCloneRow(42)]
  );
}

#[test]
fn index_free_remove_where_coalesces_fixed_width_subtrees_with_zero_clones() {
  use alloc::rc::Rc;
  use core::cell::Cell;

  #[derive(Debug)]
  struct FixedRow {
    key: [u8; 2],
    clones: Rc<Cell<usize>>,
  }

  impl Clone for FixedRow {
    fn clone(&self) -> Self {
      self.clones.set(self.clones.get() + 1);
      Self {
        key: self.key,
        clones: Rc::clone(&self.clones),
      }
    }
  }
  impl CheapClone for FixedRow {}

  struct FixedPk;
  impl PrimaryKey<FixedRow> for FixedPk {
    type Key = [u8];
    type Ref<'a> = &'a [u8];

    fn extract(row: &FixedRow) -> Self::Ref<'_> {
      &row.key
    }
  }

  let clones = Rc::new(Cell::new(0));
  let make = |a: u8, b: u8| FixedRow {
    key: [a, b],
    clones: Rc::clone(&clones),
  };

  // Sync Table: keys [1, 0], [1, 1], [2, 0]; selecting group [1, *] must unlink prefix [1]
  // without cloning removed rows on a shared snapshot.
  let stbl = Table::<FixedRow, FixedPk>::new();
  let mut tx = stbl.txn();
  for (a, b) in [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)] {
    tx.insert(make(a, b)).unwrap();
  }
  let ssnap = tx.commit();
  clones.set(0);
  let mut tx = ssnap.txn();
  assert_eq!(tx.remove_where(|r| r.key[0] == 1), 3);
  let safter = tx.commit();
  assert_eq!(
    safter.iter().map(|r| r.key).collect::<Vec<_>>(),
    alloc::vec![[2, 0], [2, 1]]
  );
  assert_eq!(ssnap.len(), 5);
  assert_eq!(clones.get(), 0);

  // Unsync Table: same fixed-width coalescing + zero clones on shared snapshot.
  let utbl = unsync::Table::<FixedRow, FixedPk>::new();
  let mut utx = utbl.txn();
  for (a, b) in [(0, 9), (1, 0), (1, 1), (2, 0), (2, 1)] {
    utx.insert(make(a, b)).unwrap();
  }
  let usnap = utx.commit();
  clones.set(0);
  let mut utx = usnap.txn();
  assert_eq!(utx.remove_where(|r| r.key[0] == 1 || r.key[0] == 2), 4);
  let uafter = utx.commit();
  assert_eq!(
    uafter.iter().map(|r| r.key).collect::<Vec<_>>(),
    alloc::vec![[0, 9]]
  );
  assert_eq!(usnap.len(), 5);
  assert_eq!(clones.get(), 0);
}
