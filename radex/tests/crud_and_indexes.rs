extern crate alloc;

use alloc::{format, rc::Rc, string::String, sync::Arc, vec::Vec};
use core::cmp::Ordering;

use radex::{
  CheapClone, Error, InsertError, KeyExtractor, MissingKey, MultiIndex, MultiKeyExtractor,
  OwnedKey, PrimaryKey, QueryKey, RadixKey, SecondaryIndex, Table, UniqueIndex, UniqueViolation,
  unsync,
};

#[derive(Debug, PartialEq, Eq)]
struct Record {
  id: u64,
  email: Option<String>,
  nickname: Option<String>,
  dept: Option<String>,
  group: String,
  tags: Vec<String>,
  required_tags: Vec<String>,
}

type RecordRow = Arc<Record>;

struct RecordId;

impl PrimaryKey<RecordRow> for RecordId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &RecordRow) -> Self::Ref<'_> {
    &row.id
  }
}

struct ByRequiredEmail;

impl KeyExtractor<RecordRow> for ByRequiredEmail {
  const NAME: &'static str = "records.email";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &RecordRow) -> Option<Self::Ref<'_>> {
    row.email.as_deref()
  }
}

struct ByOptionalNickname;

impl KeyExtractor<RecordRow> for ByOptionalNickname {
  const NAME: &'static str = "records.nickname";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &RecordRow) -> Option<Self::Ref<'_>> {
    row.nickname.as_deref()
  }
}

struct ByOptionalDept;

impl KeyExtractor<RecordRow> for ByOptionalDept {
  const NAME: &'static str = "records.dept";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &RecordRow) -> Option<Self::Ref<'_>> {
    row.dept.as_deref()
  }
}

struct ByRequiredGroup;

impl KeyExtractor<RecordRow> for ByRequiredGroup {
  const NAME: &'static str = "records.group";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &RecordRow) -> Option<Self::Ref<'_>> {
    (!row.group.is_empty()).then_some(row.group.as_str())
  }
}

struct ByOptionalTags;

impl MultiKeyExtractor<RecordRow> for ByOptionalTags {
  const NAME: &'static str = "records.tags";
  const ALLOW_MISSING: bool = true;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &RecordRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

struct ByRequiredTags;

impl MultiKeyExtractor<RecordRow> for ByRequiredTags {
  const NAME: &'static str = "records.required_tags";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &RecordRow) -> Self::Iter<'_> {
    row
      .required_tags
      .iter()
      .map(String::as_str as fn(&String) -> &str)
  }
}

type FullIndexes = (
  UniqueIndex<RecordRow, ByRequiredEmail>,
  UniqueIndex<RecordRow, ByOptionalNickname>,
  SecondaryIndex<RecordRow, ByOptionalDept>,
  SecondaryIndex<RecordRow, ByRequiredGroup>,
  MultiIndex<RecordRow, ByOptionalTags>,
  MultiIndex<RecordRow, ByRequiredTags>,
);

fn make_record(
  id: u64,
  email: Option<&str>,
  nickname: Option<&str>,
  dept: Option<&str>,
) -> RecordRow {
  Arc::new(Record {
    id,
    email: email.map(String::from),
    nickname: nickname.map(String::from),
    dept: dept.map(String::from),
    group: String::from("core"),
    tags: alloc::vec![],
    required_tags: alloc::vec![String::from("v1")],
  })
}

#[test]
fn unique_optional_and_missing_key_constraints() {
  let table = Table::<RecordRow, RecordId, FullIndexes>::new();
  let mut tx = table.txn();

  // Multiple rows with None in ALLOW_MISSING=true unique & secondary indexes coexist cleanly.
  tx.insert(make_record(1, Some("a@ex.com"), None, None))
    .unwrap();
  tx.insert(make_record(2, Some("b@ex.com"), None, Some("eng")))
    .unwrap();
  tx.insert(make_record(3, Some("c@ex.com"), Some("carol"), Some("eng")))
    .unwrap();

  // Reject missing required unique email.
  let err = tx
    .insert(make_record(4, None, Some("dave"), Some("ops")))
    .unwrap_err();
  assert_eq!(err.kind(), Error::missing_key("records.email"));
  assert_eq!(err.row().id, 4);
  assert_eq!(err.into_row().id, 4);

  // Reject missing required multi-index key (empty required_tags).
  let mut bad_multi = make_record(5, Some("e@ex.com"), Some("eve"), Some("ops"));
  Arc::get_mut(&mut bad_multi).unwrap().required_tags.clear();
  let err = tx.insert(bad_multi).unwrap_err();
  assert_eq!(err.kind(), Error::missing_key("records.required_tags"));
  assert_eq!(err.into_row().id, 5);

  // Reject duplicate optional unique nickname even when email is fresh.
  let err = tx
    .insert(make_record(6, Some("f@ex.com"), Some("carol"), Some("ops")))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.nickname"));
  let (returned, kind) = err.into_parts();
  assert_eq!(returned.id, 6);
  assert_eq!(kind, Error::unique_violation("records.nickname"));

  // Reject update of row 1 colliding with row 2's email, leaving row 1 untouched.
  let err = tx
    .insert(make_record(1, Some("b@ex.com"), Some("alice"), Some("ops")))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.email"));
  assert_eq!(err.into_row().id, 1);

  let snap = tx.commit();
  assert_eq!(snap.len(), 3);
  assert!(snap.indexes().0.get("f@ex.com").is_none());
  assert_eq!(snap.indexes().1.len(), 1);
  assert_eq!(snap.indexes().2.count_exact("eng"), 2);
  assert_eq!(snap.indexes().2.count_exact("ops"), 0);

  // Transition optional unique key: None -> Some -> Some(other) -> None.
  let mut tx = snap.txn();
  tx.insert(make_record(1, Some("a@ex.com"), Some("ali"), Some("sec")))
    .unwrap();
  tx.insert(make_record(1, Some("a@ex.com"), Some("alice"), Some("sec")))
    .unwrap();
  tx.insert(make_record(3, Some("c@ex.com"), None, None))
    .unwrap();
  let snap2 = tx.commit();

  assert!(snap2.indexes().1.get("ali").is_none());
  assert!(snap2.indexes().1.get("carol").is_none());
  assert_eq!(snap2.indexes().1.get("alice").unwrap().id, 1);
  assert_eq!(snap2.indexes().1.len(), 1);
  assert_eq!(snap2.indexes().2.count_exact("eng"), 1);
  assert_eq!(snap2.indexes().2.count_exact("sec"), 1);
}

#[test]
fn clean_table_pre_validation_keeps_table_clean_on_error() {
  // Verify on sync Table.
  let table = Table::<RecordRow, RecordId, FullIndexes>::new();
  let mut tx = table.txn();
  tx.insert(make_record(1, Some("a@ex.com"), Some("a"), Some("eng")))
    .unwrap();
  tx.insert(make_record(2, Some("b@ex.com"), Some("b"), Some("ops")))
    .unwrap();
  let base = tx.commit();

  let mut tx = base.txn();
  assert!(!tx.is_dirty());

  // Failed insert (UniqueViolation on email) keeps table clean.
  let err = tx
    .insert(make_record(3, Some("a@ex.com"), Some("c"), Some("eng")))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.email"));
  assert_eq!(err.into_row().id, 3);
  assert!(!tx.is_dirty());

  // Failed insert (MissingKey on group) keeps table clean.
  let mut missing_group = make_record(4, Some("d@ex.com"), Some("d"), Some("eng"));
  Arc::get_mut(&mut missing_group).unwrap().group.clear();
  let err = tx.insert(missing_group).unwrap_err();
  assert_eq!(err.kind(), Error::missing_key("records.group"));
  assert_eq!(err.into_row().id, 4);
  assert!(!tx.is_dirty());

  // Failed update of existing row 1 (colliding with row 2's nickname) keeps table clean.
  let err = tx
    .insert(make_record(1, Some("a@ex.com"), Some("b"), Some("eng")))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.nickname"));
  assert_eq!(err.into_row().id, 1);
  assert!(!tx.is_dirty());

  let committed = tx.commit();
  assert_eq!(committed.len(), 2);

  // Verify the exact same clean-table invariant on unsync::Table.
  type UnsyncFullIndexes = (
    unsync::UniqueIndex<RecordRow, ByRequiredEmail>,
    unsync::UniqueIndex<RecordRow, ByOptionalNickname>,
    unsync::SecondaryIndex<RecordRow, ByRequiredGroup>,
    unsync::MultiIndex<RecordRow, ByRequiredTags>,
  );

  let utable = unsync::Table::<RecordRow, RecordId, UnsyncFullIndexes>::new();
  let mut utx = utable.txn();
  utx
    .insert(make_record(1, Some("a@ex.com"), Some("a"), None))
    .unwrap();
  utx
    .insert(make_record(2, Some("b@ex.com"), Some("b"), None))
    .unwrap();
  let ubase = utx.commit();

  let mut utx = ubase.txn();
  assert!(!utx.is_dirty());
  let err = utx
    .insert(make_record(3, Some("a@ex.com"), Some("c"), None))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.email"));
  assert_eq!(err.into_row().id, 3);
  assert!(!utx.is_dirty());

  let err = utx
    .insert(make_record(1, Some("a@ex.com"), Some("b"), None))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("records.nickname"));
  assert_eq!(err.into_row().id, 1);
  assert!(!utx.is_dirty());
}

#[test]
fn compound_key_prefix_and_conditional_field_set_indexes() {
  // Models go-memdb's TestComplexDB / CompoundIndex / FieldSetIndex / ConditionalIndex
  // using native zero-copy RadixKey + OwnedKey without flattening to byte buffers.
  #[derive(Debug, PartialEq, Eq)]
  struct Person {
    id: u64,
    first: String,
    last: String,
    score: i32,
    sibling_id: Option<u64>,
  }

  type PersonRow = Rc<Person>;

  struct PersonId;

  impl PrimaryKey<PersonRow> for PersonId {
    type Key = u64;
    type Ref<'a> = &'a u64;

    fn extract(row: &PersonRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  /// Owned compound key `first + '\0' + last`.
  #[derive(Clone, Debug)]
  struct FullNameKey(String, String);

  struct FullNameIter<'a> {
    first: core::str::Chars<'a>,
    sep: bool,
    last: core::str::Chars<'a>,
  }

  impl Iterator for FullNameIter<'_> {
    type Item = char;

    fn next(&mut self) -> Option<Self::Item> {
      if let Some(c) = self.first.next() {
        return Some(c);
      }
      if self.sep {
        self.sep = false;
        return Some('\0');
      }
      self.last.next()
    }
  }

  impl RadixKey for FullNameKey {
    type Component<'a>
      = char
    where
      Self: 'a;
    type Owned = char;
    type Iter<'a>
      = FullNameIter<'a>
    where
      Self: 'a;

    fn components(&self) -> Self::Iter<'_> {
      FullNameIter {
        first: self.0.chars(),
        sep: true,
        last: self.1.chars(),
      }
    }

    fn to_owned(c: char) -> char {
      c
    }

    fn compare(owned: &char, walked: char) -> Ordering {
      owned.cmp(&walked)
    }
  }

  struct FullNameQuery<'a>(&'a str, &'a str);

  impl RadixKey for FullNameQuery<'_> {
    type Component<'a>
      = char
    where
      Self: 'a;
    type Owned = char;
    type Iter<'a>
      = FullNameIter<'a>
    where
      Self: 'a;

    fn components(&self) -> Self::Iter<'_> {
      FullNameIter {
        first: self.0.chars(),
        sep: true,
        last: self.1.chars(),
      }
    }

    fn to_owned(c: char) -> char {
      c
    }

    fn compare(owned: &char, walked: char) -> Ordering {
      owned.cmp(&walked)
    }
  }

  impl QueryKey<FullNameKey> for FullNameQuery<'_> {
    type Key = Self;

    fn as_query_key(&self) -> &Self::Key {
      self
    }
  }

  /// Zero-copy prefix query matching `first + '\0'` (all last names for a given first name).
  struct FirstNamePrefix<'a>(&'a str);

  impl RadixKey for FirstNamePrefix<'_> {
    type Component<'a>
      = char
    where
      Self: 'a;
    type Owned = char;
    type Iter<'a>
      = core::iter::Chain<core::str::Chars<'a>, core::iter::Once<char>>
    where
      Self: 'a;

    fn components(&self) -> Self::Iter<'_> {
      self.0.chars().chain(core::iter::once('\0'))
    }

    fn to_owned(c: char) -> char {
      c
    }

    fn compare(owned: &char, walked: char) -> Ordering {
      owned.cmp(&walked)
    }
  }

  impl QueryKey<FullNameKey> for FirstNamePrefix<'_> {
    type Key = Self;

    fn as_query_key(&self) -> &Self::Key {
      self
    }
  }

  struct ByFullName;

  impl KeyExtractor<PersonRow> for ByFullName {
    const NAME: &'static str = "people.full_name";
    type Key = FullNameKey;
    type Ref<'a> = OwnedKey<FullNameKey>;

    fn extract(row: &PersonRow) -> Option<Self::Ref<'_>> {
      Some(OwnedKey(FullNameKey(row.first.clone(), row.last.clone())))
    }
  }

  // Models FieldSetIndex: indexes whether `sibling_id.is_some()` as u8 (0 / 1).
  struct HasSibling;

  impl KeyExtractor<PersonRow> for HasSibling {
    const NAME: &'static str = "people.has_sibling";
    type Key = u8;
    type Ref<'a> = OwnedKey<u8>;

    fn extract(row: &PersonRow) -> Option<Self::Ref<'_>> {
      Some(OwnedKey(u8::from(row.sibling_id.is_some())))
    }
  }

  // Models ConditionalIndex: indexes whether `score >= 100`.
  struct HighScore;

  impl KeyExtractor<PersonRow> for HighScore {
    const NAME: &'static str = "people.high_score";
    type Key = u8;
    type Ref<'a> = OwnedKey<u8>;

    fn extract(row: &PersonRow) -> Option<Self::Ref<'_>> {
      Some(OwnedKey(u8::from(row.score >= 100)))
    }
  }

  type PersonIndexes = (
    unsync::UniqueIndex<PersonRow, ByFullName>,
    unsync::SecondaryIndex<PersonRow, HasSibling>,
    unsync::SecondaryIndex<PersonRow, HighScore>,
  );

  let table = unsync::Table::<PersonRow, PersonId, PersonIndexes>::new();
  let mut tx = table.txn();
  tx.insert(Rc::new(Person {
    id: 1,
    first: "Alex".into(),
    last: "Dadgar".into(),
    score: 120,
    sibling_id: Some(2),
  }))
  .unwrap();
  tx.insert(Rc::new(Person {
    id: 2,
    first: "Armon".into(),
    last: "Dadgar".into(),
    score: 95,
    sibling_id: Some(1),
  }))
  .unwrap();
  tx.insert(Rc::new(Person {
    id: 3,
    first: "Alex".into(),
    last: "Smith".into(),
    score: 150,
    sibling_id: None,
  }))
  .unwrap();

  // Duplicate compound (first, last) is rejected.
  let err = tx
    .insert(Rc::new(Person {
      id: 4,
      first: "Armon".into(),
      last: "Dadgar".into(),
      score: 10,
      sibling_id: None,
    }))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("people.full_name"));

  let snap = tx.commit();
  assert_eq!(
    snap
      .indexes()
      .0
      .get(&FullNameQuery("Armon", "Dadgar"))
      .unwrap()
      .id,
    2
  );
  let alexes: Vec<&str> = snap
    .indexes()
    .0
    .iter_prefix(&FirstNamePrefix("Alex"))
    .map(|p| p.last.as_str())
    .collect();
  assert_eq!(alexes, alloc::vec!["Dadgar", "Smith"]);

  // Field-set & conditional index queries.
  let with_sibling: Vec<u64> = snap.indexes().1.iter_exact(&1u8).map(|p| p.id).collect();
  assert_eq!(with_sibling, alloc::vec![1, 2]);
  let without_sibling: Vec<u64> = snap.indexes().1.iter_exact(&0u8).map(|p| p.id).collect();
  assert_eq!(without_sibling, alloc::vec![3]);

  let high_scores: Vec<u64> = snap.indexes().2.iter_exact(&1u8).map(|p| p.id).collect();
  assert_eq!(high_scores, alloc::vec![1, 3]);
}

#[test]
fn signed_and_unsigned_integer_sort_order() {
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct NumRow {
    id: u64,
    signed8: i8,
    signed64: i64,
    unsigned16: u16,
  }
  impl CheapClone for NumRow {}

  struct NumId;
  impl PrimaryKey<NumRow> for NumId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &NumRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct ByI8;
  impl KeyExtractor<NumRow> for ByI8 {
    const NAME: &'static str = "nums.i8";
    type Key = i8;
    type Ref<'a> = &'a i8;
    fn extract(row: &NumRow) -> Option<Self::Ref<'_>> {
      Some(&row.signed8)
    }
  }

  struct ByI64;
  impl KeyExtractor<NumRow> for ByI64 {
    const NAME: &'static str = "nums.i64";
    type Key = i64;
    type Ref<'a> = &'a i64;
    fn extract(row: &NumRow) -> Option<Self::Ref<'_>> {
      Some(&row.signed64)
    }
  }

  struct ByU16;
  impl KeyExtractor<NumRow> for ByU16 {
    const NAME: &'static str = "nums.u16";
    type Key = u16;
    type Ref<'a> = &'a u16;
    fn extract(row: &NumRow) -> Option<Self::Ref<'_>> {
      Some(&row.unsigned16)
    }
  }

  type NumIdx = (
    SecondaryIndex<NumRow, ByI8>,
    SecondaryIndex<NumRow, ByI64>,
    SecondaryIndex<NumRow, ByU16>,
  );

  let rows = [
    NumRow {
      id: 1,
      signed8: 0,
      signed64: 0,
      unsigned16: 256,
    },
    NumRow {
      id: 2,
      signed8: i8::MIN,
      signed64: i64::MIN,
      unsigned16: 0,
    },
    NumRow {
      id: 3,
      signed8: i8::MAX,
      signed64: i64::MAX,
      unsigned16: u16::MAX,
    },
    NumRow {
      id: 4,
      signed8: -1,
      signed64: -1,
      unsigned16: 255,
    },
    NumRow {
      id: 5,
      signed8: 1,
      signed64: 1,
      unsigned16: 1,
    },
    NumRow {
      id: 6,
      signed8: -2,
      signed64: -10_000_000_000,
      unsigned16: 1000,
    },
  ];

  let table = Table::<NumRow, NumId, NumIdx>::new();
  let mut tx = table.txn();
  for r in rows {
    tx.insert(r).unwrap();
  }
  let snap = tx.commit();

  let i8_order: Vec<i8> = snap.indexes().0.iter().map(|r| r.signed8).collect();
  assert_eq!(i8_order, alloc::vec![i8::MIN, -2, -1, 0, 1, i8::MAX]);

  let i64_order: Vec<i64> = snap.indexes().1.iter().map(|r| r.signed64).collect();
  assert_eq!(
    i64_order,
    alloc::vec![i64::MIN, -10_000_000_000, -1, 0, 1, i64::MAX]
  );

  let i64_rev: Vec<i64> = snap.indexes().1.iter_rev().map(|r| r.signed64).collect();
  assert_eq!(
    i64_rev,
    alloc::vec![i64::MAX, 1, 0, -1, -10_000_000_000, i64::MIN]
  );

  let u16_order: Vec<u16> = snap.indexes().2.iter().map(|r| r.unsigned16).collect();
  assert_eq!(u16_order, alloc::vec![0, 1, 255, 256, 1000, u16::MAX]);
}

#[test]
fn low_cardinality_bucket_tree_promotion_and_hysteresis_in_table() {
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  struct Task {
    id: u64,
    status: &'static str,
  }
  impl CheapClone for Task {}

  struct TaskId;
  impl PrimaryKey<Task> for TaskId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &Task) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct ByStatus;
  impl KeyExtractor<Task> for ByStatus {
    const NAME: &'static str = "tasks.status";
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &Task) -> Option<Self::Ref<'_>> {
      Some(row.status)
    }
  }

  // Test on sync Table (Arc-backed three-tier Bucket).
  let table = Table::<Task, TaskId, SecondaryIndex<Task, ByStatus>>::new();
  let mut tx = table.txn();
  for id in (1..=85u64).rev() {
    tx.insert(Task {
      id,
      status: "active",
    })
    .unwrap();
  }
  let snap85 = tx.commit();
  assert_eq!(snap85.indexes().count_exact("active"), 85);
  assert_eq!(snap85.indexes().first_exact("active").unwrap().id, 1);
  assert_eq!(snap85.indexes().last_exact("active").unwrap().id, 85);
  let asc: Vec<u64> = snap85
    .indexes()
    .iter_exact("active")
    .map(|t| t.id)
    .collect();
  let desc: Vec<u64> = snap85
    .indexes()
    .iter_exact_rev("active")
    .map(|t| t.id)
    .collect();
  assert_eq!(asc, (1..=85u64).collect::<Vec<_>>());
  assert_eq!(desc, (1..=85u64).rev().collect::<Vec<_>>());

  // Move 75 rows to "done" (demotes "active" bucket past 16 -> Small -> 10 rows; promotes "done" to Tree).
  let mut tx = snap85.txn();
  for id in 11..=85u64 {
    tx.insert(Task { id, status: "done" }).unwrap();
  }
  let snap_split = tx.commit();
  assert_eq!(snap85.indexes().count_exact("active"), 85);
  assert_eq!(snap_split.indexes().count_exact("active"), 10);
  assert_eq!(snap_split.indexes().count_exact("done"), 75);
  assert_eq!(
    snap_split
      .indexes()
      .iter_exact("active")
      .map(|t| t.id)
      .collect::<Vec<_>>(),
    (1..=10u64).collect::<Vec<_>>()
  );
  assert_eq!(
    snap_split
      .indexes()
      .iter_exact("done")
      .map(|t| t.id)
      .collect::<Vec<_>>(),
    (11..=85u64).collect::<Vec<_>>()
  );

  // Remove remaining rows; buckets must prune cleanly so index len drops to 0.
  let mut tx = snap_split.txn();
  for id in 1..=85u64 {
    assert!(tx.remove(&id).is_some());
  }
  let snap_empty = tx.commit();
  assert!(snap_empty.is_empty());
  assert!(snap_empty.indexes().is_empty());
  assert_eq!(snap_empty.indexes().count_exact("active"), 0);
  assert_eq!(snap_empty.indexes().count_exact("done"), 0);
}

#[test]
fn large_multi_index_update_diffing_and_unbounded_size_hint() {
  #[derive(Debug)]
  struct Doc {
    id: u64,
    version: u32,
    tags: Vec<String>,
  }
  type DocRow = Arc<Doc>;

  struct DocId;
  impl PrimaryKey<DocRow> for DocId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &DocRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  // Uses a `Filter` iterator whose `size_hint().1` is Some(len) and tests both >16 and <=16 paths.
  struct ByDocTag;
  impl MultiKeyExtractor<DocRow> for ByDocTag {
    const NAME: &'static str = "docs.tags";
    const ALLOW_MISSING: bool = true;
    type Key = str;
    type Ref<'a> = &'a str;
    type Iter<'a> = core::iter::Filter<
      core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>,
      fn(&&'a str) -> bool,
    >;

    fn extract(row: &DocRow) -> Self::Iter<'_> {
      fn non_empty(s: &&str) -> bool {
        !s.is_empty()
      }
      row
        .tags
        .iter()
        .map(String::as_str as fn(&String) -> &str)
        .filter(non_empty as fn(&&str) -> bool)
    }
  }

  // Also test an iterator with truly unbounded `size_hint().1 == None`.
  struct UnboundedTags<'a>(core::slice::Iter<'a, String>);

  impl<'a> Iterator for UnboundedTags<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
      loop {
        let s = self.0.next()?;
        if !s.is_empty() {
          return Some(s.as_str());
        }
      }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (0, None)
    }
  }

  struct ByDynamicTag;
  impl MultiKeyExtractor<DocRow> for ByDynamicTag {
    const NAME: &'static str = "docs.dyn_tags";
    const ALLOW_MISSING: bool = true;
    type Key = str;
    type Ref<'a> = &'a str;
    type Iter<'a> = UnboundedTags<'a>;

    fn extract(row: &DocRow) -> Self::Iter<'_> {
      UnboundedTags(row.tags.iter())
    }
  }

  type DocIdx = (
    MultiIndex<DocRow, ByDocTag>,
    MultiIndex<DocRow, ByDynamicTag>,
  );

  let table = Table::<DocRow, DocId, DocIdx>::new();
  let mut tx = table.txn();

  // 0 -> 40 tags (with duplicates and empty strings filtered out).
  tx.insert(Arc::new(Doc {
    id: 1,
    version: 1,
    tags: alloc::vec![],
  }))
  .unwrap();

  let mut tags_40: Vec<String> = (0..40).map(|i| format!("tag-{i:02}")).collect();
  tags_40.push(String::from("tag-05")); // duplicate
  tags_40.push(String::new()); // filtered out
  tx.insert(Arc::new(Doc {
    id: 1,
    version: 2,
    tags: tags_40,
  }))
  .unwrap();

  // 40 -> 40 overlapping (keep 20..40, drop 0..20, add 40..60 + duplicates).
  let mut tags_overlap: Vec<String> = (20..60).map(|i| format!("tag-{i:02}")).collect();
  tags_overlap.push(String::from("tag-25"));
  tags_overlap.push(String::from("tag-59"));
  tx.insert(Arc::new(Doc {
    id: 1,
    version: 3,
    tags: tags_overlap,
  }))
  .unwrap();

  let snap = tx.commit();
  assert_eq!(snap.indexes().0.len(), 40);
  assert_eq!(snap.indexes().1.len(), 40);
  for i in 0..20 {
    let k = format!("tag-{i:02}");
    assert_eq!(snap.indexes().0.count_exact(&k), 0);
    assert_eq!(snap.indexes().1.count_exact(&k), 0);
  }
  for i in 20..60 {
    let k = format!("tag-{i:02}");
    assert_eq!(snap.indexes().0.count_exact(&k), 1);
    assert_eq!(snap.indexes().0.first_exact(&k).unwrap().version, 3);
    assert_eq!(snap.indexes().1.first_exact(&k).unwrap().version, 3);
  }

  // 40 -> 3 tags (large old, small new) -> 0 tags (all removed).
  let mut tx = snap.txn();
  tx.insert(Arc::new(Doc {
    id: 1,
    version: 4,
    tags: alloc::vec!["tag-20".into(), "tag-59".into(), "fresh".into()],
  }))
  .unwrap();
  let snap_small = tx.commit();
  assert_eq!(snap_small.indexes().0.len(), 3);
  assert_eq!(
    snap_small
      .indexes()
      .0
      .first_exact("tag-20")
      .unwrap()
      .version,
    4
  );
  assert_eq!(
    snap_small.indexes().0.first_exact("fresh").unwrap().version,
    4
  );
  assert_eq!(snap_small.indexes().0.count_exact("tag-30"), 0);

  let mut tx = snap_small.txn();
  tx.insert(Arc::new(Doc {
    id: 1,
    version: 5,
    tags: alloc::vec![],
  }))
  .unwrap();
  let snap_empty = tx.commit();
  assert!(snap_empty.indexes().0.is_empty());
  assert!(snap_empty.indexes().1.is_empty());
}

#[test]
fn error_types_display_source_and_conversions() {
  use core::error::Error as CoreError;

  let uv = UniqueViolation::new("users.email");
  assert_eq!(uv.index(), "users.email");
  assert_eq!(
    format!("{uv}"),
    "unique constraint violation on index `users.email`"
  );
  assert!(uv.source().is_none());

  let mk = MissingKey::new("users.role");
  assert_eq!(mk.index(), "users.role");
  assert_eq!(
    format!("{mk}"),
    "missing required key for index `users.role`"
  );
  assert!(mk.source().is_none());

  let e1: Error = uv.into();
  assert!(e1.is_unique_violation());
  assert!(!e1.is_missing_key());
  assert_eq!(e1.index(), "users.email");
  assert_eq!(e1.try_unwrap_unique_violation(), Some(uv));
  assert_eq!(e1.try_unwrap_missing_key(), None);
  assert_eq!(format!("{e1}"), format!("{uv}"));
  assert!(e1.source().is_some());

  let e2: Error = mk.into();
  assert!(e2.is_missing_key());
  assert!(!e2.is_unique_violation());
  assert_eq!(e2.index(), "users.role");
  assert_eq!(e2.try_unwrap_missing_key(), Some(mk));
  assert_eq!(e2.try_unwrap_unique_violation(), None);
  assert_eq!(format!("{e2}"), format!("{mk}"));
  assert!(e2.source().is_some());

  let mut ins_err = InsertError::new(42u64, e1);
  assert_eq!(ins_err.kind(), e1);
  assert_eq!(*ins_err.row(), 42);
  *ins_err.row_mut() = 99;
  assert_eq!(*ins_err.row(), 99);
  assert_eq!(format!("{ins_err}"), format!("{e1}"));
  assert!(ins_err.source().is_some());
  assert_eq!(ins_err.into_parts(), (99, e1));
}

#[test]
fn multi_index_small_update_never_opens_two_iterators_over_same_row() {
  use core::{
    cell::{RefCell, RefMut},
    ops::Deref,
  };

  #[derive(Debug)]
  struct ScratchRow {
    id: u64,
    keys: Vec<u64>,
    scratch: RefCell<Vec<u64>>,
    item_guard: RefCell<u64>,
  }
  type ScratchRc = Rc<ScratchRow>;

  struct ScratchId;
  impl PrimaryKey<ScratchRc> for ScratchId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &ScratchRc) -> Self::Ref<'_> {
      &row.id
    }
  }

  // Holds a RefMut borrow on the row's RefCell for the iterator's lifetime; opening two
  // simultaneous iterators on the same row would panic with BorrowMutError.
  struct ScratchIter<'a> {
    guard: RefMut<'a, Vec<u64>>,
    idx: usize,
  }

  impl Iterator for ScratchIter<'_> {
    type Item = OwnedKey<u64>;

    fn next(&mut self) -> Option<Self::Item> {
      let val = *self.guard.get(self.idx)?;
      self.idx += 1;
      Some(OwnedKey(val))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      let rem = self.guard.len().saturating_sub(self.idx);
      (rem, Some(rem))
    }
  }

  struct ScratchExtractor;
  impl MultiKeyExtractor<ScratchRc> for ScratchExtractor {
    const NAME: &'static str = "scratch.keys";
    type Key = u64;
    type Ref<'a> = OwnedKey<u64>;
    type Iter<'a> = ScratchIter<'a>;

    fn extract(row: &ScratchRc) -> Self::Iter<'_> {
      let mut guard = row.scratch.borrow_mut();
      guard.clear();
      guard.extend_from_slice(&row.keys);
      ScratchIter { guard, idx: 0 }
    }
  }

  // Also test a MultiKeyExtractor whose yielded `Ref<'a>` itself holds an exclusive `RefMut`
  // guard and whose iterator has an unbounded `size_hint().1 == None` with > 16 keys.
  struct GuardedKey<'a>(RefMut<'a, u64>);
  impl Deref for GuardedKey<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }

  struct GuardedIter<'a> {
    row: &'a ScratchRow,
    idx: usize,
  }

  impl<'a> Iterator for GuardedIter<'a> {
    type Item = GuardedKey<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      let val = *self.row.keys.get(self.idx)?;
      self.idx += 1;
      let mut guard = self.row.item_guard.borrow_mut();
      *guard = val;
      Some(GuardedKey(guard))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (0, None)
    }
  }

  struct GuardedExtractor;
  impl MultiKeyExtractor<ScratchRc> for GuardedExtractor {
    const NAME: &'static str = "scratch.guarded";
    type Key = u64;
    type Ref<'a> = GuardedKey<'a>;
    type Iter<'a> = GuardedIter<'a>;

    fn extract(row: &ScratchRc) -> Self::Iter<'_> {
      GuardedIter { row, idx: 0 }
    }
  }

  let table = Table::<
    ScratchRc,
    ScratchId,
    (
      MultiIndex<ScratchRc, ScratchExtractor>,
      MultiIndex<ScratchRc, GuardedExtractor>,
    ),
  >::new();
  let mut tx = table.txn();
  let r1 = Rc::new(ScratchRow {
    id: 1,
    keys: alloc::vec![1, 2],
    scratch: RefCell::new(Vec::new()),
    item_guard: RefCell::new(0),
  });
  tx.insert(Rc::clone(&r1)).unwrap();
  // Re-inserting an aliased Rc::clone of the exact same row must not overlap old/new extractors.
  tx.insert(Rc::clone(&r1)).unwrap();
  // Updating across the > 16 large-set threshold must not overlap yielded RefMut items.
  let large_keys: Vec<u64> = (2..26).collect();
  tx.insert(Rc::new(ScratchRow {
    id: 1,
    keys: large_keys,
    scratch: RefCell::new(Vec::new()),
    item_guard: RefCell::new(0),
  }))
  .unwrap();
  let snap = tx.commit();
  assert_eq!(snap.indexes().0.count_exact(&1u64), 0);
  assert_eq!(snap.indexes().0.count_exact(&2u64), 1);
  assert_eq!(snap.indexes().0.count_exact(&25u64), 1);
  assert_eq!(snap.indexes().1.count_exact(&1u64), 0);
  assert_eq!(snap.indexes().1.count_exact(&25u64), 1);

  // Verify indexed bulk deletions (clear, remove_prefix, remove_where, remove) and aliased-row
  // updates with RefMut-returning PrimaryKey and KeyExtractor on both Table and unsync::Table.
  #[derive(Debug)]
  struct GuardedRow {
    id: RefCell<String>,
    uniq: RefCell<u64>,
    group: RefCell<u64>,
    tags: Vec<u64>,
    drop_me: bool,
  }
  type GuardedRowRc = Rc<GuardedRow>;

  struct GuardedStrRef<'a>(RefMut<'a, String>);
  impl Deref for GuardedStrRef<'_> {
    type Target = str;
    fn deref(&self) -> &str {
      self.0.as_str()
    }
  }
  struct GuardedU64Ref<'a>(RefMut<'a, u64>);
  impl Deref for GuardedU64Ref<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }

  struct GuardedPk;
  impl PrimaryKey<GuardedRowRc> for GuardedPk {
    type Key = str;
    type Ref<'a> = GuardedStrRef<'a>;
    fn extract(row: &GuardedRowRc) -> Self::Ref<'_> {
      GuardedStrRef(row.id.borrow_mut())
    }
  }

  struct GuardedUniq;
  impl KeyExtractor<GuardedRowRc> for GuardedUniq {
    const NAME: &'static str = "guarded.uniq";
    type Key = u64;
    type Ref<'a> = GuardedU64Ref<'a>;
    fn extract(row: &GuardedRowRc) -> Option<Self::Ref<'_>> {
      Some(GuardedU64Ref(row.uniq.borrow_mut()))
    }
  }

  struct GuardedGroup;
  impl KeyExtractor<GuardedRowRc> for GuardedGroup {
    const NAME: &'static str = "guarded.group";
    type Key = u64;
    type Ref<'a> = GuardedU64Ref<'a>;
    fn extract(row: &GuardedRowRc) -> Option<Self::Ref<'_>> {
      Some(GuardedU64Ref(row.group.borrow_mut()))
    }
  }

  struct GuardedTags;
  impl MultiKeyExtractor<GuardedRowRc> for GuardedTags {
    const NAME: &'static str = "guarded.tags";
    type Key = u64;
    type Ref<'a> = OwnedKey<u64>;
    type Iter<'a> = alloc::vec::IntoIter<OwnedKey<u64>>;
    fn extract(row: &GuardedRowRc) -> Self::Iter<'_> {
      row
        .tags
        .iter()
        .copied()
        .map(OwnedKey)
        .collect::<Vec<_>>()
        .into_iter()
    }
  }

  let mk = |id: &str, u: u64, g: u64, drop_me: bool| {
    Rc::new(GuardedRow {
      id: RefCell::new(id.into()),
      uniq: RefCell::new(u),
      group: RefCell::new(g),
      tags: alloc::vec![g, g + 10],
      drop_me,
    })
  };

  // Sync Table with tuple (UniqueIndex, SecondaryIndex, MultiIndex).
  type SyncGuardedIdx = (
    UniqueIndex<GuardedRowRc, GuardedUniq>,
    SecondaryIndex<GuardedRowRc, GuardedGroup>,
    MultiIndex<GuardedRowRc, GuardedTags>,
  );
  let tbl = Table::<GuardedRowRc, GuardedPk, SyncGuardedIdx>::new();
  let row_a = mk("p-1", 10, 1, true);
  let mut tx = tbl.txn();
  tx.insert(Rc::clone(&row_a)).unwrap();
  tx.insert(mk("p-2", 20, 1, false)).unwrap();
  tx.insert(mk("q-1", 30, 2, false)).unwrap();
  let snap1 = tx.commit();

  // Clean-table aliased-row re-insert exercises validate_update_clean + apply_update.
  let mut tx_alias = snap1.txn();
  tx_alias.insert(Rc::clone(&row_a)).unwrap();
  let snap2 = tx_alias.commit();
  assert_eq!(snap2.len(), 3);
  assert_eq!(snap2.indexes().1.count_exact(&1u64), 2);

  // remove_where, remove_prefix, and clear on indexed Table must drop pk guard before buckets.
  let mut tx_del = snap2.txn();
  assert_eq!(tx_del.remove_where(|r| r.drop_me), 1);
  assert_eq!(tx_del.remove_prefix("p-"), 1);
  assert_eq!(tx_del.clear(), 1);
  let empty = tx_del.commit();
  assert!(empty.is_empty());
  assert!(empty.indexes().0.is_empty());
  assert!(empty.indexes().1.is_empty());
  assert!(empty.indexes().2.is_empty());

  // Unsync Table with tuple (unsync::UniqueIndex, unsync::SecondaryIndex, unsync::MultiIndex).
  type UnsyncGuardedIdx = (
    unsync::UniqueIndex<GuardedRowRc, GuardedUniq>,
    unsync::SecondaryIndex<GuardedRowRc, GuardedGroup>,
    unsync::MultiIndex<GuardedRowRc, GuardedTags>,
  );
  let utbl = unsync::Table::<GuardedRowRc, GuardedPk, UnsyncGuardedIdx>::new();
  let urow_a = mk("p-1", 10, 1, true);
  let mut utx = utbl.txn();
  utx.insert(Rc::clone(&urow_a)).unwrap();
  utx.insert(mk("p-2", 20, 1, false)).unwrap();
  utx.insert(mk("q-1", 30, 2, false)).unwrap();
  let usnap1 = utx.commit();

  let mut utx_alias = usnap1.txn();
  utx_alias.insert(Rc::clone(&urow_a)).unwrap();
  let usnap2 = utx_alias.commit();
  assert_eq!(usnap2.len(), 3);
  assert_eq!(usnap2.indexes().1.count_exact(&1u64), 2);

  let mut utx_del = usnap2.txn();
  assert_eq!(utx_del.remove_where(|r| r.drop_me), 1);
  assert_eq!(utx_del.remove_prefix("p-"), 1);
  assert_eq!(utx_del.clear(), 1);
  let uempty = utx_del.commit();
  assert!(uempty.is_empty());
  assert!(uempty.indexes().0.is_empty());
  assert!(uempty.indexes().1.is_empty());
  assert!(uempty.indexes().2.is_empty());
}

#[test]
fn custom_index_without_clean_validation_reuses_same_txn_across_validate_and_apply() {
  use core::cell::Cell;
  use radex::TableIndex;

  #[derive(Clone, Copy, Debug)]
  struct SimpleRow {
    id: u64,
    reject: bool,
  }
  impl CheapClone for SimpleRow {}

  struct SimpleId;
  impl PrimaryKey<SimpleRow> for SimpleId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &SimpleRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  #[derive(Clone)]
  struct PinnedTxnIndex {
    next_txn_id: Rc<Cell<u64>>,
    last_validated: Rc<Cell<Option<u64>>>,
    last_applied: Rc<Cell<Option<u64>>>,
  }

  impl PinnedTxnIndex {
    fn new() -> Self {
      Self {
        next_txn_id: Rc::new(Cell::new(0)),
        last_validated: Rc::new(Cell::new(None)),
        last_applied: Rc::new(Cell::new(None)),
      }
    }
  }

  struct PinnedTxn {
    txn_id: u64,
    owner: PinnedTxnIndex,
  }

  // Intentionally leaves `SUPPORTS_CLEAN_VALIDATION` at its default (`false`).
  impl TableIndex<SimpleRow, SimpleId> for PinnedTxnIndex {
    type Txn = PinnedTxn;

    fn begin(&self) -> Self::Txn {
      let id = self.next_txn_id.get() + 1;
      self.next_txn_id.set(id);
      PinnedTxn {
        txn_id: id,
        owner: self.clone(),
      }
    }

    fn validate_insert(txn: &Self::Txn, _pk: &[u8], row: &SimpleRow) -> Result<(), Error> {
      txn.owner.last_validated.set(Some(txn.txn_id));
      if row.reject {
        Err(Error::missing_key("pinned"))
      } else {
        Ok(())
      }
    }

    fn validate_update(
      txn: &Self::Txn,
      _pk: &[u8],
      _old: &SimpleRow,
      new: &SimpleRow,
    ) -> Result<(), Error> {
      txn.owner.last_validated.set(Some(txn.txn_id));
      if new.reject {
        Err(Error::missing_key("pinned"))
      } else {
        Ok(())
      }
    }

    fn apply_insert(txn: &mut Self::Txn, _pk: &[u8], _row: &SimpleRow) {
      assert_eq!(
        txn.owner.last_validated.get(),
        Some(txn.txn_id),
        "apply_insert must run on the exact Txn approved by validate_insert"
      );
      txn.owner.last_applied.set(Some(txn.txn_id));
    }

    fn apply_update(txn: &mut Self::Txn, _pk: &[u8], _old: &SimpleRow, _new: &SimpleRow) {
      assert_eq!(
        txn.owner.last_validated.get(),
        Some(txn.txn_id),
        "apply_update must run on the exact Txn approved by validate_update"
      );
      txn.owner.last_applied.set(Some(txn.txn_id));
    }

    fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &SimpleRow) {}

    fn commit(txn: Self::Txn) -> Self {
      txn.owner
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // Verify tuple propagation disables clean validation shortcut when any member opts out,
  // drops the failed candidate txn (keeping table clean), and promotes the validated txn on success.
  let pinned = PinnedTxnIndex::new();
  let table =
    Table::<SimpleRow, SimpleId, (PinnedTxnIndex, ())>::with_indexes((pinned.clone(), ()));
  let mut tx = table.txn();
  assert!(!tx.is_dirty());
  assert!(
    tx.insert(SimpleRow {
      id: 1,
      reject: true
    })
    .is_err()
  );
  assert!(!tx.is_dirty());
  assert_eq!(pinned.next_txn_id.get(), 1);
  assert_eq!(pinned.last_applied.get(), None);

  tx.insert(SimpleRow {
    id: 1,
    reject: false,
  })
  .unwrap();
  assert!(tx.is_dirty());
  // Exactly one begin() call for the successful insert (txn_id == 2), reused for both validate & apply.
  assert_eq!(pinned.next_txn_id.get(), 2);
  assert_eq!(pinned.last_validated.get(), Some(2));
  assert_eq!(pinned.last_applied.get(), Some(2));

  // Same check on unsync::Table.
  let upinned = PinnedTxnIndex::new();
  let utable =
    unsync::Table::<SimpleRow, SimpleId, (PinnedTxnIndex,)>::with_indexes((upinned.clone(),));
  let mut utx = utable.txn();
  assert!(
    utx
      .insert(SimpleRow {
        id: 1,
        reject: true
      })
      .is_err()
  );
  assert!(!utx.is_dirty());
  utx
    .insert(SimpleRow {
      id: 1,
      reject: false,
    })
    .unwrap();
  assert_eq!(upinned.next_txn_id.get(), 2);
  assert_eq!(upinned.last_validated.get(), Some(2));
  assert_eq!(upinned.last_applied.get(), Some(2));
}

#[test]
fn shared_refcell_pk_unique_and_clone_never_overlap_on_both_backends() {
  use core::{
    cell::{RefCell, RefMut},
    ops::Deref,
  };

  struct RefMutU64<'a>(RefMut<'a, u64>);
  impl Deref for RefMutU64<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }

  // Case 1: PK and UniqueIndex both mutably borrow fields of the SAME RefCell.
  #[derive(Debug)]
  struct SharedTupleRow(Rc<RefCell<(u64, u64)>>);
  impl Clone for SharedTupleRow {
    fn clone(&self) -> Self {
      Self(Rc::clone(&self.0))
    }
  }
  impl CheapClone for SharedTupleRow {}

  struct SharedTuplePk;
  impl PrimaryKey<SharedTupleRow> for SharedTuplePk {
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &SharedTupleRow) -> Self::Ref<'_> {
      RefMutU64(RefMut::map(row.0.borrow_mut(), |t| &mut t.0))
    }
  }

  struct SharedTupleUnique;
  impl KeyExtractor<SharedTupleRow> for SharedTupleUnique {
    const NAME: &'static str = "shared_tuple.unique";
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &SharedTupleRow) -> Option<Self::Ref<'_>> {
      Some(RefMutU64(RefMut::map(row.0.borrow_mut(), |t| &mut t.1)))
    }
  }

  // Sync Table + UniqueIndex: first insert on clean table, second on dirty, update, remove.
  let table =
    Table::<SharedTupleRow, SharedTuplePk, UniqueIndex<SharedTupleRow, SharedTupleUnique>>::new();
  let mut tx = table.txn();
  tx.insert(SharedTupleRow(Rc::new(RefCell::new((1, 100)))))
    .unwrap();
  tx.insert(SharedTupleRow(Rc::new(RefCell::new((2, 200)))))
    .unwrap();
  tx.insert(SharedTupleRow(Rc::new(RefCell::new((1, 101)))))
    .unwrap();
  assert!(tx.remove(&2u64).is_some());
  let snap = tx.commit();
  assert_eq!(snap.len(), 1);
  assert_eq!(snap.indexes().get(&101u64).unwrap().0.borrow().0, 1);

  // Unsync Table + unsync::UniqueIndex.
  let utable = unsync::Table::<
    SharedTupleRow,
    SharedTuplePk,
    unsync::UniqueIndex<SharedTupleRow, SharedTupleUnique>,
  >::new();
  let mut utx = utable.txn();
  utx
    .insert(SharedTupleRow(Rc::new(RefCell::new((1, 100)))))
    .unwrap();
  utx
    .insert(SharedTupleRow(Rc::new(RefCell::new((1, 101)))))
    .unwrap();
  assert_eq!(utx.clear(), 1);
  let usnap = utx.commit();
  assert!(usnap.is_empty());
  assert!(usnap.indexes().is_empty());

  // Case 2: UniqueIndex returns RefMut while derived Clone borrows that same RefCell.
  #[derive(Debug, Clone)]
  struct InlineCellRow {
    id: u64,
    unique_key: RefCell<u64>,
  }
  impl CheapClone for InlineCellRow {}

  struct InlineCellPk;
  impl PrimaryKey<InlineCellRow> for InlineCellPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &InlineCellRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct InlineCellUnique;
  impl KeyExtractor<InlineCellRow> for InlineCellUnique {
    const NAME: &'static str = "inline_cell.unique";
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &InlineCellRow) -> Option<Self::Ref<'_>> {
      Some(RefMutU64(row.unique_key.borrow_mut()))
    }
  }

  let table =
    Table::<InlineCellRow, InlineCellPk, UniqueIndex<InlineCellRow, InlineCellUnique>>::new();
  let mut tx = table.txn();
  tx.insert(InlineCellRow {
    id: 1,
    unique_key: RefCell::new(50),
  })
  .unwrap();
  tx.insert(InlineCellRow {
    id: 1,
    unique_key: RefCell::new(51),
  })
  .unwrap();
  let snap = tx.commit();
  assert_eq!(snap.indexes().get(&51u64).unwrap().id, 1);

  let utable = unsync::Table::<
    InlineCellRow,
    InlineCellPk,
    unsync::UniqueIndex<InlineCellRow, InlineCellUnique>,
  >::new();
  let mut utx = utable.txn();
  utx
    .insert(InlineCellRow {
      id: 1,
      unique_key: RefCell::new(60),
    })
    .unwrap();
  utx
    .insert(InlineCellRow {
      id: 1,
      unique_key: RefCell::new(61),
    })
    .unwrap();
  let usnap = utx.commit();
  assert_eq!(usnap.indexes().get(&61u64).unwrap().id, 1);
}

#[test]
fn interrupted_bulk_delete_invalidates_table_txn_on_both_backends() {
  use core::{
    cell::{RefCell, RefMut},
    ops::Deref,
  };

  #[derive(Debug)]
  struct GuardRow {
    id: &'static str,
    sec: Rc<RefCell<u64>>,
  }
  impl Clone for GuardRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        sec: Rc::clone(&self.sec),
      }
    }
  }
  impl CheapClone for GuardRow {}

  struct GuardPk;
  impl PrimaryKey<GuardRow> for GuardPk {
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &GuardRow) -> Self::Ref<'_> {
      row.id
    }
  }

  struct RefMutU64<'a>(RefMut<'a, u64>);
  impl Deref for RefMutU64<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }

  struct GuardSec;
  impl KeyExtractor<GuardRow> for GuardSec {
    const NAME: &'static str = "guard.sec";
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &GuardRow) -> Option<Self::Ref<'_>> {
      Some(RefMutU64(row.sec.borrow_mut()))
    }
  }

  // Custom index lacking bulk-clear exercises per-row `clear()` removal panic invalidation.
  #[derive(Clone, Default)]
  struct CustomGuardIndex;
  impl radex::TableIndex<GuardRow, GuardPk> for CustomGuardIndex {
    type Txn = ();
    fn begin(&self) -> Self::Txn {}
    fn validate_insert(_txn: &Self::Txn, _pk: &[char], _row: &GuardRow) -> Result<(), Error> {
      Ok(())
    }
    fn validate_update(
      _txn: &Self::Txn,
      _pk: &[char],
      _old: &GuardRow,
      _new: &GuardRow,
    ) -> Result<(), Error> {
      Ok(())
    }
    fn apply_insert(_txn: &mut Self::Txn, _pk: &[char], _row: &GuardRow) {}
    fn apply_update(_txn: &mut Self::Txn, _pk: &[char], _old: &GuardRow, _new: &GuardRow) {}
    fn remove(_txn: &mut Self::Txn, _pk: &[char], old: &GuardRow) {
      let _ = old.sec.borrow_mut();
    }
    fn commit(_txn: Self::Txn) -> Self {
      Self
    }
    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // Sync Table with built-in SecondaryIndex: `clear()` clears in O(1) without calling extractors,
  // while `remove_prefix()` panics mid-removal and leaves the transaction invalidated.
  let sec = Rc::new(RefCell::new(77));
  let table = Table::<GuardRow, GuardPk, SecondaryIndex<GuardRow, GuardSec>>::new();
  let mut tx = table.txn();
  tx.insert(GuardRow {
    id: "a-1",
    sec: Rc::clone(&sec),
  })
  .unwrap();
  let snap = tx.commit();

  {
    let mut tx_clear = snap.txn();
    let _held = sec.borrow_mut();
    assert_eq!(tx_clear.clear(), 1);
    drop(_held);
    let cleared = tx_clear.commit();
    assert!(cleared.is_empty());
    assert!(cleared.indexes().is_empty());
  }

  let mut tx = snap.txn();
  let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _held = sec.borrow_mut();
    tx.remove_prefix("a-");
  }));
  assert!(panic_res.is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.len())).is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.is_dirty())).is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.get("a-1"))).is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx.commit())).is_err());

  // Sync Table with custom index: `clear()` panics mid-removal and leaves the transaction
  // invalidated; dropping an invalidated transaction without committing aborts cleanly.
  let ctable = Table::<GuardRow, GuardPk, CustomGuardIndex>::new();
  let mut ctx = ctable.txn();
  ctx
    .insert(GuardRow {
      id: "a-1",
      sec: Rc::clone(&sec),
    })
    .unwrap();
  let csnap = ctx.commit();

  let mut tx_clear_panic = csnap.txn();
  let clear_panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _held = sec.borrow_mut();
    tx_clear_panic.clear();
  }));
  assert!(clear_panic_res.is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx_clear_panic.len())).is_err());
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tx_clear_panic.commit())).is_err()
  );

  let mut tx_drop = csnap.txn();
  let drop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _held = sec.borrow_mut();
    tx_drop.clear();
  }));
  assert!(drop_res.is_err());
  drop(tx_drop);

  // Unsync Table: same guarantees for built-in `clear()` / `remove_prefix()` and custom `clear()`.
  let utable =
    unsync::Table::<GuardRow, GuardPk, unsync::SecondaryIndex<GuardRow, GuardSec>>::new();
  let mut utx = utable.txn();
  utx
    .insert(GuardRow {
      id: "a-1",
      sec: Rc::clone(&sec),
    })
    .unwrap();
  let usnap = utx.commit();

  {
    let mut utx_clear = usnap.txn();
    let _held = sec.borrow_mut();
    assert_eq!(utx_clear.clear(), 1);
    drop(_held);
    let cleared = utx_clear.commit();
    assert!(cleared.is_empty());
    assert!(cleared.indexes().is_empty());
  }

  let mut utx = usnap.txn();
  let upanic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _held = sec.borrow_mut();
    utx.remove_prefix("a-");
  }));
  assert!(upanic_res.is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| utx.len())).is_err());
  assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| utx.commit())).is_err());

  let uctable = unsync::Table::<GuardRow, GuardPk, CustomGuardIndex>::new();
  let mut uctx = uctable.txn();
  uctx
    .insert(GuardRow {
      id: "a-1",
      sec: Rc::clone(&sec),
    })
    .unwrap();
  let ucsnap = uctx.commit();

  let mut utx_drop = ucsnap.txn();
  let udrop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    let _held = sec.borrow_mut();
    utx_drop.clear();
  }));
  assert!(udrop_res.is_err());
  drop(utx_drop);
}

#[test]
fn custom_index_receives_owned_pk_without_holding_extractor_guard() {
  use core::{
    cell::{Cell, RefCell, RefMut},
    ops::Deref,
  };
  use radex::TableIndex;

  struct RefMutU64<'a>(RefMut<'a, u64>);
  impl Deref for RefMutU64<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }

  #[derive(Debug)]
  struct SharedCellRow(Rc<RefCell<(u64, u64)>>);
  impl Clone for SharedCellRow {
    fn clone(&self) -> Self {
      Self(Rc::clone(&self.0))
    }
  }
  impl CheapClone for SharedCellRow {}

  struct SharedCellPk;
  impl PrimaryKey<SharedCellRow> for SharedCellPk {
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &SharedCellRow) -> Self::Ref<'_> {
      RefMutU64(RefMut::map(row.0.borrow_mut(), |t| &mut t.0))
    }
  }

  // Custom index borrowing the exact same RefCell inside every TableIndex hook (both clean
  // validation and transaction hooks). If any caller held `Pk::extract`'s guard across a hook,
  // `borrow_mut()` here would panic with BorrowMutError.
  #[derive(Clone, Default)]
  struct CustomGuardIndex<const CLEAN: bool> {
    calls: Rc<Cell<usize>>,
  }

  impl<const CLEAN: bool> TableIndex<SharedCellRow, SharedCellPk> for CustomGuardIndex<CLEAN> {
    type Txn = Self;
    const SUPPORTS_CLEAN_VALIDATION: bool = CLEAN;

    fn begin(&self) -> Self::Txn {
      self.clone()
    }

    fn validate_insert_clean(&self, pk: &[u8], row: &SharedCellRow) -> Result<(), Error> {
      let guard = row.0.borrow_mut();
      assert_eq!(pk, guard.0.to_be_bytes().as_slice());
      self.calls.set(self.calls.get() + 1);
      Ok(())
    }

    fn validate_update_clean(
      &self,
      pk: &[u8],
      old: &SharedCellRow,
      new: &SharedCellRow,
    ) -> Result<(), Error> {
      {
        let g_old = old.0.borrow_mut();
        assert_eq!(pk, g_old.0.to_be_bytes().as_slice());
      }
      {
        let g_new = new.0.borrow_mut();
        assert_eq!(pk, g_new.0.to_be_bytes().as_slice());
      }
      self.calls.set(self.calls.get() + 1);
      Ok(())
    }

    fn validate_insert(txn: &Self::Txn, pk: &[u8], row: &SharedCellRow) -> Result<(), Error> {
      let guard = row.0.borrow_mut();
      assert_eq!(pk, guard.0.to_be_bytes().as_slice());
      txn.calls.set(txn.calls.get() + 1);
      Ok(())
    }

    fn validate_update(
      txn: &Self::Txn,
      pk: &[u8],
      old: &SharedCellRow,
      new: &SharedCellRow,
    ) -> Result<(), Error> {
      {
        let g_old = old.0.borrow_mut();
        assert_eq!(pk, g_old.0.to_be_bytes().as_slice());
      }
      {
        let g_new = new.0.borrow_mut();
        assert_eq!(pk, g_new.0.to_be_bytes().as_slice());
      }
      txn.calls.set(txn.calls.get() + 1);
      Ok(())
    }

    fn apply_insert(txn: &mut Self::Txn, pk: &[u8], row: &SharedCellRow) {
      let guard = row.0.borrow_mut();
      assert_eq!(pk, guard.0.to_be_bytes().as_slice());
      txn.calls.set(txn.calls.get() + 1);
    }

    fn apply_update(txn: &mut Self::Txn, pk: &[u8], old: &SharedCellRow, new: &SharedCellRow) {
      {
        let g_old = old.0.borrow_mut();
        assert_eq!(pk, g_old.0.to_be_bytes().as_slice());
      }
      {
        let g_new = new.0.borrow_mut();
        assert_eq!(pk, g_new.0.to_be_bytes().as_slice());
      }
      txn.calls.set(txn.calls.get() + 1);
    }

    fn remove(txn: &mut Self::Txn, pk: &[u8], old: &SharedCellRow) {
      let guard = old.0.borrow_mut();
      assert_eq!(pk, guard.0.to_be_bytes().as_slice());
      txn.calls.set(txn.calls.get() + 1);
    }

    fn commit(txn: Self::Txn) -> Self {
      txn
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  // Test clean-capable custom index in a tuple (exercises validate_insert_clean / validate_update_clean).
  let clean_calls = Rc::new(Cell::new(0));
  let tbl_clean = Table::<SharedCellRow, SharedCellPk, (CustomGuardIndex<true>,)>::with_indexes((
    CustomGuardIndex {
      calls: Rc::clone(&clean_calls),
    },
  ));
  let row1 = SharedCellRow(Rc::new(RefCell::new((7, 10))));
  let snap1 = {
    let mut tx = tbl_clean.txn();
    tx.insert(row1.clone()).unwrap();
    tx.commit()
  };
  let snap2 = {
    let mut tx = snap1.txn();
    // Clean-table aliased-row update exercises validate_update_clean + apply_update.
    tx.insert(row1.clone()).unwrap();
    tx.commit()
  };
  {
    let mut tx = snap2.txn();
    assert!(tx.remove(&7u64).is_some());
    assert!(tx.commit().is_empty());
  }
  assert_eq!(clean_calls.get(), 5);

  // Test non-clean custom index in a tuple on unsync::Table (exercises validate_insert / validate_update).
  let non_clean_calls = Rc::new(Cell::new(0));
  let utbl = unsync::Table::<SharedCellRow, SharedCellPk, (CustomGuardIndex<false>,)>::with_indexes(
    (CustomGuardIndex {
      calls: Rc::clone(&non_clean_calls),
    },),
  );
  let urow = SharedCellRow(Rc::new(RefCell::new((9, 20))));
  let mut utx = utbl.txn();
  utx.insert(urow.clone()).unwrap();
  utx.insert(urow.clone()).unwrap();
  assert_eq!(utx.clear(), 1);
  assert!(utx.commit().is_empty());
  assert_eq!(non_clean_calls.get(), 5);
}

#[test]
fn multi_index_deduplicates_duplicate_keys_on_insert_update_and_remove() {
  #[derive(Debug)]
  struct DupTagRow {
    id: u64,
    tags: Vec<String>,
  }

  type DupTagArc = Arc<DupTagRow>;

  struct DupTagPk;
  impl PrimaryKey<DupTagArc> for DupTagPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &DupTagArc) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct DupTags;
  impl MultiKeyExtractor<DupTagArc> for DupTags {
    const NAME: &'static str = "dup.tags";
    type Key = str;
    type Ref<'a> = &'a str;
    type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;
    fn extract(row: &DupTagArc) -> Self::Iter<'_> {
      row.tags.iter().map(String::as_str as fn(&String) -> &str)
    }
  }

  let mk_row = |id: u64, tags: Vec<String>| Arc::new(DupTagRow { id, tags });

  // Small key set (<= 16) with duplicates, plus large key set (> 16) with duplicates.
  let small_dup = alloc::vec![
    String::from("a"),
    String::from("b"),
    String::from("a"),
    String::from("b"),
    String::from("c"),
  ];
  let mut large_dup = Vec::new();
  for i in 0..24u32 {
    large_dup.push(format!("k{:02}", i % 10));
  }
  let mut large_dup_next = Vec::new();
  for i in 5..30u32 {
    large_dup_next.push(format!("k{:02}", i % 12));
  }

  // Sync Table + MultiIndex
  let tbl = Table::<DupTagArc, DupTagPk, MultiIndex<DupTagArc, DupTags>>::new();
  let mut tx = tbl.txn();
  tx.insert(mk_row(1, small_dup.clone())).unwrap();
  tx.insert(mk_row(2, large_dup.clone())).unwrap();
  let snap1 = tx.commit();
  assert_eq!(snap1.indexes().len(), 13); // 3 small ("a","b","c") + 10 large ("k00".."k09")
  assert_eq!(snap1.indexes().count_exact("a"), 1);
  assert_eq!(snap1.indexes().count_exact("k00"), 1);

  let mut tx = snap1.txn();
  // Update small with duplicates -> small with different duplicates; update large -> large.
  tx.insert(mk_row(
    1,
    alloc::vec![String::from("b"), String::from("d"), String::from("d")],
  ))
  .unwrap();
  tx.insert(mk_row(2, large_dup_next.clone())).unwrap();
  let snap2 = tx.commit();
  assert_eq!(snap2.indexes().count_exact("a"), 0);
  assert_eq!(snap2.indexes().count_exact("b"), 1);
  assert_eq!(snap2.indexes().count_exact("c"), 0);
  assert_eq!(snap2.indexes().count_exact("d"), 1);
  assert_eq!(snap2.indexes().count_exact("k10"), 1);
  assert_eq!(snap2.indexes().count_exact("k11"), 1);

  let mut tx = snap2.txn();
  assert!(tx.remove(&1u64).is_some());
  assert!(tx.remove(&2u64).is_some());
  let snap3 = tx.commit();
  assert!(snap3.indexes().is_empty());

  // Unsync Table + unsync::MultiIndex
  let utbl = unsync::Table::<DupTagArc, DupTagPk, unsync::MultiIndex<DupTagArc, DupTags>>::new();
  let mut utx = utbl.txn();
  utx.insert(mk_row(1, small_dup)).unwrap();
  utx.insert(mk_row(2, large_dup)).unwrap();
  let usnap1 = utx.commit();
  assert_eq!(usnap1.indexes().len(), 13);
  assert_eq!(usnap1.indexes().count_exact("a"), 1);

  let mut utx = usnap1.txn();
  utx
    .insert(mk_row(
      1,
      alloc::vec![String::from("b"), String::from("d"), String::from("d")],
    ))
    .unwrap();
  utx.insert(mk_row(2, large_dup_next)).unwrap();
  let usnap2 = utx.commit();
  assert_eq!(usnap2.indexes().count_exact("a"), 0);
  assert_eq!(usnap2.indexes().count_exact("d"), 1);
  assert_eq!(usnap2.indexes().count_exact("k11"), 1);

  let mut utx = usnap2.txn();
  assert!(utx.remove(&1u64).is_some());
  assert!(utx.remove(&2u64).is_some());
  assert!(utx.commit().indexes().is_empty());
}

#[test]
fn multi_index_incremental_dedup_handles_heavy_duplicates_and_oversized_keys() {
  #[derive(Debug)]
  struct HeavyDupRow {
    id: u64,
    keys: Vec<Vec<u8>>,
    repeats: usize,
  }

  type HeavyDupArc = Arc<HeavyDupRow>;

  struct HeavyDupPk;
  impl PrimaryKey<HeavyDupArc> for HeavyDupPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &HeavyDupArc) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct HeavyDupIter<'a> {
    keys: &'a [Vec<u8>],
    repeats: usize,
    idx: usize,
    rep: usize,
  }

  impl<'a> Iterator for HeavyDupIter<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
      if self.idx >= self.keys.len() {
        return None;
      }
      let out = self.keys[self.idx].as_slice();
      self.rep += 1;
      if self.rep >= self.repeats {
        self.rep = 0;
        self.idx += 1;
      }
      Some(out)
    }
  }

  struct HeavyDupKeys;
  impl MultiKeyExtractor<HeavyDupArc> for HeavyDupKeys {
    const NAME: &'static str = "heavy.keys";
    type Key = [u8];
    type Ref<'a> = &'a [u8];
    type Iter<'a> = HeavyDupIter<'a>;

    fn extract(row: &HeavyDupArc) -> Self::Iter<'_> {
      HeavyDupIter {
        keys: &row.keys,
        repeats: row.repeats,
        idx: 0,
        rep: 0,
      }
    }
  }

  #[cfg(miri)]
  let (big_len, big_repeats, distinct_count, distinct_repeats) =
    (64usize, 64usize, 20usize, 4usize);
  #[cfg(not(miri))]
  let (big_len, big_repeats, distinct_count, distinct_repeats) =
    (8_192usize, 4_096usize, 24usize, 16usize);

  let big_key_a = alloc::vec![0xAAu8; big_len];
  let big_key_b = alloc::vec![0xBBu8; big_len];
  let many_keys_1: Vec<Vec<u8>> = (0..distinct_count)
    .map(|i| alloc::vec![1u8, i as u8])
    .collect();
  let many_keys_2: Vec<Vec<u8>> = (distinct_count / 2..distinct_count + 8)
    .map(|i| alloc::vec![1u8, i as u8])
    .collect();
  let expected_len2 = 1 + many_keys_2.len();
  assert!(many_keys_2.len() > 16);

  // Sync Table + MultiIndex
  let tbl = Table::<HeavyDupArc, HeavyDupPk, MultiIndex<HeavyDupArc, HeavyDupKeys>>::new();
  let mut tx = tbl.txn();
  tx.insert(Arc::new(HeavyDupRow {
    id: 1,
    keys: alloc::vec![big_key_a.clone()],
    repeats: big_repeats,
  }))
  .unwrap();
  tx.insert(Arc::new(HeavyDupRow {
    id: 2,
    keys: many_keys_1.clone(),
    repeats: distinct_repeats,
  }))
  .unwrap();
  let snap1 = tx.commit();
  assert_eq!(snap1.indexes().len(), 1 + distinct_count);
  assert_eq!(snap1.indexes().count_exact(big_key_a.as_slice()), 1);

  let mut tx = snap1.txn();
  tx.insert(Arc::new(HeavyDupRow {
    id: 1,
    keys: alloc::vec![big_key_b.clone()],
    repeats: big_repeats,
  }))
  .unwrap();
  tx.insert(Arc::new(HeavyDupRow {
    id: 2,
    keys: many_keys_2.clone(),
    repeats: distinct_repeats,
  }))
  .unwrap();
  let snap2 = tx.commit();
  assert_eq!(snap2.indexes().count_exact(big_key_a.as_slice()), 0);
  assert_eq!(snap2.indexes().count_exact(big_key_b.as_slice()), 1);
  assert_eq!(snap2.indexes().len(), expected_len2);

  let mut tx = snap2.txn();
  assert!(tx.remove(&1u64).is_some());
  assert!(tx.remove(&2u64).is_some());
  assert!(tx.commit().indexes().is_empty());

  // Unsync Table + unsync::MultiIndex
  let utbl =
    unsync::Table::<HeavyDupArc, HeavyDupPk, unsync::MultiIndex<HeavyDupArc, HeavyDupKeys>>::new();
  let mut utx = utbl.txn();
  utx
    .insert(Arc::new(HeavyDupRow {
      id: 1,
      keys: alloc::vec![big_key_a.clone()],
      repeats: big_repeats,
    }))
    .unwrap();
  utx
    .insert(Arc::new(HeavyDupRow {
      id: 2,
      keys: many_keys_1,
      repeats: distinct_repeats,
    }))
    .unwrap();
  let usnap1 = utx.commit();
  assert_eq!(usnap1.indexes().len(), 1 + distinct_count);
  assert_eq!(usnap1.indexes().count_exact(big_key_a.as_slice()), 1);

  let mut utx = usnap1.txn();
  utx
    .insert(Arc::new(HeavyDupRow {
      id: 1,
      keys: alloc::vec![big_key_b.clone()],
      repeats: big_repeats,
    }))
    .unwrap();
  utx
    .insert(Arc::new(HeavyDupRow {
      id: 2,
      keys: many_keys_2,
      repeats: distinct_repeats,
    }))
    .unwrap();
  let usnap2 = utx.commit();
  assert_eq!(usnap2.indexes().count_exact(big_key_a.as_slice()), 0);
  assert_eq!(usnap2.indexes().count_exact(big_key_b.as_slice()), 1);
  assert_eq!(usnap2.indexes().len(), expected_len2);

  let mut utx = usnap2.txn();
  assert!(utx.remove(&1u64).is_some());
  assert!(utx.remove(&2u64).is_some());
  assert!(utx.commit().indexes().is_empty());
}
