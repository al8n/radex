extern crate alloc;

use alloc::{collections::BTreeMap, string::String, sync::Arc, vec::Vec};

use radex::{
  KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, SecondaryIndex, Table, UniqueIndex,
  unsync,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct ByteEntry {
  id: Vec<u8>,
  code: Vec<u8>,
  group: Vec<u8>,
  tags: Vec<Vec<u8>>,
  val: u64,
}

type ByteRow = Arc<ByteEntry>;

struct ByteId;
impl PrimaryKey<ByteRow> for ByteId {
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &ByteRow) -> Self::Ref<'_> {
    row.id.as_slice()
  }
}

struct ByteCode;
impl KeyExtractor<ByteRow> for ByteCode {
  const NAME: &'static str = "bytes.code";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &ByteRow) -> Option<Self::Ref<'_>> {
    Some(row.code.as_slice())
  }
}

struct ByteGroup;
impl KeyExtractor<ByteRow> for ByteGroup {
  const NAME: &'static str = "bytes.group";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &ByteRow) -> Option<Self::Ref<'_>> {
    Some(row.group.as_slice())
  }
}

struct ByteTags;
impl MultiKeyExtractor<ByteRow> for ByteTags {
  const NAME: &'static str = "bytes.tags";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, Vec<u8>>, fn(&'a Vec<u8>) -> &'a [u8]>;

  fn extract(row: &ByteRow) -> Self::Iter<'_> {
    row.tags.iter().map(Vec::as_slice as fn(&Vec<u8>) -> &[u8])
  }
}

type SyncByteIndexes = (
  UniqueIndex<ByteRow, ByteCode>,
  SecondaryIndex<ByteRow, ByteGroup>,
  MultiIndex<ByteRow, ByteTags>,
);
type SyncByteTable = Table<ByteRow, ByteId, SyncByteIndexes>;

type UnsyncByteIndexes = (
  unsync::UniqueIndex<ByteRow, ByteCode>,
  unsync::SecondaryIndex<ByteRow, ByteGroup>,
  unsync::MultiIndex<ByteRow, ByteTags>,
);
type UnsyncByteTable = unsync::Table<ByteRow, ByteId, UnsyncByteIndexes>;

fn byte_row(key: &[u8], val: u64) -> ByteRow {
  let mut tag_alt = Vec::with_capacity(key.len() + 2);
  tag_alt.extend_from_slice(b"t:");
  tag_alt.extend_from_slice(key);
  Arc::new(ByteEntry {
    id: key.to_vec(),
    code: key.to_vec(),
    group: key.to_vec(),
    tags: alloc::vec![key.to_vec(), tag_alt],
    val,
  })
}

fn byte_row_shared_group(key: &[u8], group: &[u8], val: u64) -> ByteRow {
  Arc::new(ByteEntry {
    id: key.to_vec(),
    code: key.to_vec(),
    group: group.to_vec(),
    tags: alloc::vec![key.to_vec(), group.to_vec()],
    val,
  })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextEntry {
  id: String,
  code: String,
  group: String,
  tags: Vec<String>,
  val: u64,
}

type TextRow = Arc<TextEntry>;

struct TextId;
impl PrimaryKey<TextRow> for TextId {
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &TextRow) -> Self::Ref<'_> {
    row.id.as_str()
  }
}

struct TextCode;
impl KeyExtractor<TextRow> for TextCode {
  const NAME: &'static str = "text.code";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &TextRow) -> Option<Self::Ref<'_>> {
    Some(row.code.as_str())
  }
}

struct TextGroup;
impl KeyExtractor<TextRow> for TextGroup {
  const NAME: &'static str = "text.group";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &TextRow) -> Option<Self::Ref<'_>> {
    Some(row.group.as_str())
  }
}

struct TextTags;
impl MultiKeyExtractor<TextRow> for TextTags {
  const NAME: &'static str = "text.tags";
  const ALLOW_MISSING: bool = false;
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &TextRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type SyncTextIndexes = (
  UniqueIndex<TextRow, TextCode>,
  SecondaryIndex<TextRow, TextGroup>,
  MultiIndex<TextRow, TextTags>,
);
type SyncTextTable = Table<TextRow, TextId, SyncTextIndexes>;

type UnsyncTextIndexes = (
  unsync::UniqueIndex<TextRow, TextCode>,
  unsync::SecondaryIndex<TextRow, TextGroup>,
  unsync::MultiIndex<TextRow, TextTags>,
);
type UnsyncTextTable = unsync::Table<TextRow, TextId, UnsyncTextIndexes>;

fn text_row(key: &str, val: u64) -> TextRow {
  Arc::new(TextEntry {
    id: String::from(key),
    code: String::from(key),
    group: String::from(key),
    tags: alloc::vec![String::from(key)],
    val,
  })
}

struct Rng(u64);

impl Rng {
  fn new(seed: u64) -> Self {
    Self(seed)
  }

  fn next_u64(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
  }

  fn gen_range(&mut self, upper: usize) -> usize {
    (self.next_u64() as usize) % upper
  }
}

macro_rules! for_both_byte_tables {
  (|$tbl:ident| $body:block) => {{
    {
      let $tbl = SyncByteTable::new();
      $body
    }
    {
      let $tbl = UnsyncByteTable::new();
      $body
    }
  }};
}

macro_rules! for_both_text_tables {
  (|$tbl:ident| $body:block) => {{
    {
      let $tbl = SyncTextTable::new();
      $body
    }
    {
      let $tbl = UnsyncTextTable::new();
      $body
    }
  }};
}

#[test]
fn progressive_long_prefix_splits_preserve_exact_lookups() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let base = b"0123456789abcdef_ghijklmnopqrstuv_wxyz0123456789_tail";
      assert!(base.len() > 48);

      let mut expected: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut snap = <$table_ty>::new();

      // Insert base key first, then progressively split its long compressed edge at shrinking
      // offsets from 48 down to 0.
      let mut tx = snap.txn();
      tx.insert(byte_row(base, 1)).unwrap();
      expected.insert(base.to_vec(), 1);

      let split_offsets = [48usize, 40, 32, 24, 17, 16, 15, 8, 4, 2, 1, 0];
      for (idx, &offset) in split_offsets.iter().enumerate() {
        let mut forked = base[..offset].to_vec();
        forked.push(base[offset].wrapping_add(1));
        forked.extend_from_slice(&base[offset + 1..]);
        let val = (idx as u64) + 2;
        assert!(tx.insert(byte_row(&forked, val)).unwrap().is_none());
        expected.insert(forked, val);
      }
      snap = tx.commit();

      assert_eq!(snap.len(), expected.len());
      assert_eq!(snap.indexes().0.len(), expected.len());
      assert_eq!(snap.indexes().1.len(), expected.len());

      for (k, v) in &expected {
        let v = *v;
        assert_eq!(snap.get(k.as_slice()).map(|r| r.val), Some(v));
        assert_eq!(snap.indexes().0.get(k.as_slice()).map(|r| r.val), Some(v));
        assert_eq!(snap.indexes().1.count_exact(k.as_slice()), 1);
        assert_eq!(
          snap.indexes().1.first_exact(k.as_slice()).map(|r| r.val),
          Some(v)
        );
        assert_eq!(snap.indexes().2.count_exact(k.as_slice()), 1);
      }

      // Every strict unstored prefix along the split chain must miss in lookups and ancestor search.
      for prefix_len in 0..base.len() {
        let pref = &base[..prefix_len];
        assert!(snap.get(pref).is_none());
        assert!(snap.longest_prefix(pref).is_none());
        assert!(snap.indexes().0.get(pref).is_none());
        assert!(snap.indexes().0.longest_prefix(pref).is_none());
        assert_eq!(snap.indexes().1.count_exact(pref), 0);
        assert_eq!(snap.indexes().2.count_exact(pref), 0);
      }

      let got: Vec<(Vec<u8>, u64)> = snap.iter().map(|r| (r.id.clone(), r.val)).collect();
      let want: Vec<(Vec<u8>, u64)> = expected.iter().map(|(k, v)| (k.clone(), *v)).collect();
      assert_eq!(got, want);
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn strict_prefix_coexistence_inserted_after_sibling_extensions() {
  macro_rules! check {
    ($table_ty:ty) => {{
      // Phase 1: Insert sibling extensions first, then insert strict prefixes at internal branch
      // points and at the root.
      let extension_first: &[(&[u8], u64)] = &[
        (b"alpha/beta/1", 1),
        (b"alpha/beta/2", 2),
        (b"alpha/gamma/1", 3),
        (b"alpha/gamma/2", 4),
        (b"other/leaf", 5),
        // Now insert strict prefixes of already-branched internal nodes and root.
        (b"alpha/beta", 6),
        (b"alpha/gamma", 7),
        (b"alpha", 8),
        (b"a", 9),
        (b"", 10),
      ];

      let mut tx = <$table_ty>::new().txn();
      for (k, v) in extension_first {
        assert!(
          tx.insert(byte_row_shared_group(k, k, *v))
            .unwrap()
            .is_none()
        );
      }
      let snap_ext_first = tx.commit();

      // Phase 2: Insert the exact same set shortest-first and compare every query result.
      let mut prefix_first = extension_first.to_vec();
      prefix_first.sort_by_key(|(k, _)| *k);
      let mut tx2 = <$table_ty>::new().txn();
      for (k, v) in &prefix_first {
        assert!(
          tx2
            .insert(byte_row_shared_group(k, k, *v))
            .unwrap()
            .is_none()
        );
      }
      let snap_pref_first = tx2.commit();

      assert_eq!(snap_ext_first.len(), extension_first.len());
      assert_eq!(snap_pref_first.len(), extension_first.len());

      for (k, v) in extension_first {
        let k = *k;
        let v = *v;
        assert_eq!(snap_ext_first.get(k).map(|r| r.val), Some(v));
        assert_eq!(snap_pref_first.get(k).map(|r| r.val), Some(v));
        assert_eq!(snap_ext_first.indexes().0.get(k).map(|r| r.val), Some(v));
        assert_eq!(snap_ext_first.indexes().1.count_exact(k), 1);
        assert_eq!(snap_ext_first.indexes().2.count_exact(k), 1);
        assert_eq!(snap_ext_first.longest_prefix(k).map(|r| r.val), Some(v));
      }

      let order_a: Vec<&[u8]> = snap_ext_first.iter().map(|r| r.id.as_slice()).collect();
      let order_b: Vec<&[u8]> = snap_pref_first.iter().map(|r| r.id.as_slice()).collect();
      let want: Vec<&[u8]> = prefix_first.iter().map(|(k, _)| *k).collect();
      assert_eq!(order_a, want);
      assert_eq!(order_b, want);

      let sec_a: Vec<&[u8]> = snap_ext_first
        .indexes()
        .1
        .iter()
        .map(|r| r.id.as_slice())
        .collect();
      assert_eq!(sec_a, want);
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn wide_fanout_growth_across_all_256_byte_children() {
  macro_rules! check {
    ($table_ty:ty) => {{
      // Deterministic permutation of 0..=255 via odd multiplier mod 256.
      let order: Vec<u8> = (0u16..256).map(|i| ((i * 73 + 19) % 256) as u8).collect();
      let mut expected_root: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut expected_nested: BTreeMap<Vec<u8>, u64> = BTreeMap::new();

      let mut root_snap = <$table_ty>::new();
      let mut nested_snap = <$table_ty>::new();
      let thresholds = [5usize, 9, 17, 49, 256];

      let mut cursor = 0usize;
      for &limit in &thresholds {
        let mut rtx = root_snap.txn();
        let mut ntx = nested_snap.txn();
        while cursor < limit {
          let b = order[cursor];
          let rk = [b];
          let mut nk = b"wide_branch/".to_vec();
          nk.push(b);
          let val = u64::from(b) + 1;
          assert!(rtx.insert(byte_row(&rk, val)).unwrap().is_none());
          assert!(ntx.insert(byte_row(&nk, val)).unwrap().is_none());
          expected_root.insert(rk.to_vec(), val);
          expected_nested.insert(nk, val);
          cursor += 1;
        }
        root_snap = rtx.commit();
        nested_snap = ntx.commit();

        assert_eq!(root_snap.len(), limit);
        assert_eq!(nested_snap.len(), limit);
        assert_eq!(root_snap.indexes().0.len(), limit);
        assert_eq!(nested_snap.indexes().1.len(), limit);

        for (k, v) in &expected_root {
          let v = *v;
          assert_eq!(root_snap.get(k.as_slice()).map(|r| r.val), Some(v));
          assert_eq!(
            root_snap.indexes().0.get(k.as_slice()).map(|r| r.val),
            Some(v)
          );
          assert_eq!(root_snap.indexes().1.count_exact(k.as_slice()), 1);
          assert_eq!(root_snap.indexes().2.count_exact(k.as_slice()), 1);
        }
        for (k, v) in &expected_nested {
          let v = *v;
          assert_eq!(nested_snap.get(k.as_slice()).map(|r| r.val), Some(v));
          assert_eq!(
            nested_snap.indexes().0.get(k.as_slice()).map(|r| r.val),
            Some(v)
          );
          assert_eq!(nested_snap.indexes().1.count_exact(k.as_slice()), 1);
        }

        let got_root: Vec<Vec<u8>> = root_snap.iter().map(|r| r.id.clone()).collect();
        let want_root: Vec<Vec<u8>> = expected_root.keys().cloned().collect();
        assert_eq!(got_root, want_root);
        assert_eq!(
          root_snap.first().map(|r| r.id.as_slice()),
          Some(want_root[0].as_slice())
        );
        assert_eq!(
          root_snap.last().map(|r| r.id.as_slice()),
          Some(want_root[want_root.len() - 1].as_slice())
        );

        let got_nested: Vec<Vec<u8>> = nested_snap.iter().map(|r| r.id.clone()).collect();
        let want_nested: Vec<Vec<u8>> = expected_nested.keys().cloned().collect();
        assert_eq!(got_nested, want_nested);
      }
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn compressed_prefix_point_lookup_mismatch_sweep() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let keys: &[&[u8]] = &[
        b"region/us-west-2/cluster-alpha/shard-0001/leaf-a",
        b"region/us-west-2/cluster-alpha/shard-0001/leaf-b",
        b"region/us-west-2/cluster-alpha/shard-0002/leaf-c",
        b"region/us-west-2/cluster-beta/shard-0001/leaf-d",
        b"region/eu-central-1/cluster-gamma/shard-9999/leaf-e",
        b"standalone_very_long_single_leaf_key_without_siblings_0123456789",
      ];

      let mut expected: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut tx = <$table_ty>::new().txn();
      for (i, &k) in keys.iter().enumerate() {
        let v = (i as u64) + 100;
        tx.insert(byte_row(k, v)).unwrap();
        expected.insert(k.to_vec(), v);
      }
      let snap = tx.commit();

      for (k, v) in &expected {
        let v = *v;
        assert_eq!(snap.get(k.as_slice()).map(|r| r.val), Some(v));
        assert_eq!(snap.indexes().0.get(k.as_slice()).map(|r| r.val), Some(v));
        assert_eq!(snap.indexes().1.count_exact(k.as_slice()), 1);
        assert_eq!(snap.indexes().2.count_exact(k.as_slice()), 1);

        // Unstored strict prefixes at every length 0..k.len().
        for len in 0..k.len() {
          let probe = &k[..len];
          if !expected.contains_key(probe) {
            assert!(snap.get(probe).is_none());
            assert!(snap.indexes().0.get(probe).is_none());
            assert_eq!(snap.indexes().1.count_exact(probe), 0);
            assert_eq!(snap.indexes().2.count_exact(probe), 0);
          }
        }

        // Extensions past leaf.
        for suffix in [b"\x00".as_slice(), b"\xff".as_slice(), b"/extra".as_slice()] {
          let mut ext = k.clone();
          ext.extend_from_slice(suffix);
          assert!(snap.get(ext.as_slice()).is_none());
          assert!(snap.indexes().0.get(ext.as_slice()).is_none());
          assert_eq!(snap.indexes().1.count_exact(ext.as_slice()), 0);
        }

        // Single-byte mismatch at every byte index.
        for pos in 0..k.len() {
          for delta in [1u8, 255u8] {
            let mut mutated = k.clone();
            mutated[pos] = mutated[pos].wrapping_add(delta);
            if !expected.contains_key(&mutated) {
              assert!(snap.get(mutated.as_slice()).is_none());
              assert!(snap.indexes().0.get(mutated.as_slice()).is_none());
              assert_eq!(snap.indexes().1.count_exact(mutated.as_slice()), 0);
            }
          }
        }
      }
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn extrema_across_skewed_binary_empty_key_and_dynamic_shrink() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut keys: Vec<Vec<u8>> = Vec::new();

      // Skewed [0x00 * k, 0xFF] keys, fixed-length 4-byte keys, and empty key.
      keys.push(Vec::new());
      for zeros in 0..=16usize {
        let mut k = alloc::vec![0x00u8; zeros];
        k.push(0xFFu8);
        keys.push(k);
        if zeros > 0 {
          keys.push(alloc::vec![0x00u8; zeros]);
        }
      }
      for fixed in [
        [0x00u8, 0x00, 0x00, 0x01],
        [0x00, 0x80, 0x00, 0x00],
        [0x7F, 0xFF, 0xFF, 0xFF],
        [0x80, 0x00, 0x00, 0x00],
        [0xFF, 0xFF, 0xFF, 0xFE],
        [0xFF, 0xFF, 0xFF, 0xFF],
      ] {
        keys.push(fixed.to_vec());
      }

      // Insert in reverse/mixed order.
      let mut tx = <$table_ty>::new().txn();
      for (i, k) in keys.iter().rev().enumerate() {
        let v = (i as u64) + 1;
        tx.insert(byte_row(k, v)).unwrap();
        oracle.insert(k.clone(), v);
      }
      let mut snap = tx.commit();

      // Empty key must be minimum.
      assert_eq!(snap.first().map(|r| r.id.as_slice()), Some(b"".as_slice()));
      assert_eq!(
        snap.indexes().0.first().map(|r| r.id.as_slice()),
        Some(b"".as_slice())
      );
      assert_eq!(
        snap.indexes().1.first().map(|r| r.id.as_slice()),
        Some(b"".as_slice())
      );

      // Repeatedly remove current min then current max down to empty, checking extrema at every
      // step across primary and all three indexes.
      let mut take_min = true;
      while !oracle.is_empty() {
        let (min_k, min_v) = oracle.first_key_value().unwrap();
        let (max_k, max_v) = oracle.last_key_value().unwrap();
        let min_v = *min_v;
        let max_v = *max_v;

        assert_eq!(snap.first().map(|r| (r.id.as_slice(), r.val)), Some((min_k.as_slice(), min_v)));
        assert_eq!(snap.last().map(|r| (r.id.as_slice(), r.val)), Some((max_k.as_slice(), max_v)));
        assert_eq!(
          snap.indexes().0.first().map(|r| r.id.as_slice()),
          Some(min_k.as_slice())
        );
        assert_eq!(
          snap.indexes().0.last().map(|r| r.id.as_slice()),
          Some(max_k.as_slice())
        );
        assert_eq!(
          snap.indexes().1.first().map(|r| r.id.as_slice()),
          Some(min_k.as_slice())
        );
        assert_eq!(
          snap.indexes().1.last().map(|r| r.id.as_slice()),
          Some(max_k.as_slice())
        );

        let target = if take_min { min_k.clone() } else { max_k.clone() };
        take_min = !take_min;
        oracle.remove(&target);
        let mut rtx = snap.txn();
        assert!(rtx.remove(target.as_slice()).is_some());
        snap = rtx.commit();
      }

      assert!(snap.is_empty());
      assert!(snap.first().is_none());
      assert!(snap.last().is_none());
      assert!(snap.indexes().0.first().is_none());
      assert!(snap.indexes().0.last().is_none());
      assert!(snap.indexes().1.first().is_none());
      assert!(snap.indexes().1.last().is_none());
      assert!(snap.indexes().2.first().is_none());
      assert!(snap.indexes().2.last().is_none());
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn empty_key_lifecycle_alone_and_with_strict_indexes() {
  for_both_text_tables!(|empty_tbl| {
    // Absent in fresh table and all ALLOW_MISSING = false indexes.
    assert!(empty_tbl.get("").is_none());
    assert!(empty_tbl.first().is_none());
    assert!(empty_tbl.indexes().0.get("").is_none());
    assert_eq!(empty_tbl.indexes().1.count_exact(""), 0);
    assert_eq!(empty_tbl.indexes().2.count_exact(""), 0);

    // Insert empty key alone.
    let mut tx = empty_tbl.txn();
    assert!(tx.insert(text_row("", 10)).unwrap().is_none());
    let snap1 = tx.commit();
    assert_eq!(snap1.len(), 1);
    assert_eq!(snap1.get("").map(|r| r.val), Some(10));
    assert_eq!(snap1.first().map(|r| r.val), Some(10));
    assert_eq!(snap1.last().map(|r| r.val), Some(10));
    assert_eq!(snap1.indexes().0.get("").map(|r| r.val), Some(10));
    assert_eq!(snap1.indexes().1.count_exact(""), 1);
    assert_eq!(snap1.indexes().2.count_exact(""), 1);

    // Overwrite empty key.
    let mut tx = snap1.txn();
    let prev = tx.insert(text_row("", 20)).unwrap().unwrap();
    assert_eq!(prev.val, 10);
    let snap2 = tx.commit();
    assert_eq!(snap2.len(), 1);
    assert_eq!(snap2.get("").map(|r| r.val), Some(20));
    assert_eq!(snap2.indexes().0.get("").map(|r| r.val), Some(20));
    assert_eq!(snap2.indexes().1.first_exact("").map(|r| r.val), Some(20));
    assert_eq!(snap2.indexes().2.first_exact("").map(|r| r.val), Some(20));

    // Delete empty key alone restores empty state.
    let mut tx = snap2.txn();
    let removed = tx.remove("").unwrap();
    assert_eq!(removed.val, 20);
    let snap3 = tx.commit();
    assert!(snap3.is_empty());
    assert!(snap3.get("").is_none());
    assert!(snap3.indexes().0.is_empty());
    assert!(snap3.indexes().1.is_empty());
    assert!(snap3.indexes().2.is_empty());

    // Empty key alongside non-empty keys orders first in forward and last in reverse.
    let mut tx = snap3.txn();
    tx.insert(text_row("b", 2)).unwrap();
    tx.insert(text_row("a", 1)).unwrap();
    tx.insert(text_row("", 0)).unwrap();
    tx.insert(text_row("\0", 3)).unwrap();
    let snap4 = tx.commit();

    let fwd: Vec<&str> = snap4.iter().map(|r| r.id.as_str()).collect();
    let rev: Vec<&str> = snap4.iter_rev().map(|r| r.id.as_str()).collect();
    assert_eq!(fwd, ["", "\0", "a", "b"]);
    assert_eq!(rev, ["b", "a", "\0", ""]);
    assert_eq!(snap4.first().map(|r| r.id.as_str()), Some(""));
    assert_eq!(snap4.indexes().0.first().map(|r| r.id.as_str()), Some(""));

    // Deleting empty key leaves all non-empty keys and indexes intact.
    let mut tx = snap4.txn();
    assert_eq!(tx.remove("").map(|r| r.val), Some(0));
    let snap5 = tx.commit();
    let rem: Vec<&str> = snap5.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(rem, ["\0", "a", "b"]);
    assert_eq!(snap5.indexes().0.len(), 3);
    assert_eq!(snap5.indexes().1.len(), 3);
    assert_eq!(snap5.indexes().2.len(), 3);
  });

  // Also verify byte-slice empty key `b""` alone and alongside `b"\0"`.
  for_both_byte_tables!(|empty_tbl| {
    let mut tx = empty_tbl.txn();
    tx.insert(byte_row(b"\x00", 2)).unwrap();
    tx.insert(byte_row(b"", 1)).unwrap();
    let snap = tx.commit();
    assert_eq!(snap.get(b"".as_slice()).map(|r| r.val), Some(1));
    assert_eq!(snap.get(b"\x00".as_slice()).map(|r| r.val), Some(2));
    assert_eq!(snap.first().map(|r| r.val), Some(1));
    assert_eq!(snap.last().map(|r| r.val), Some(2));
  });
}

#[test]
fn embedded_and_trailing_nul_bytes_and_skewed_zero_chains() {
  for_both_byte_tables!(|empty_tbl| {
    let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
    let mut next_val = 1u64;
    let mut tx = empty_tbl.txn();

    let mut add = |k: Vec<u8>| {
      let v = next_val;
      next_val += 1;
      tx.insert(byte_row(&k, v)).unwrap();
      oracle.insert(k, v);
    };

    // Distinct embedded and trailing NUL sequences.
    for k in [
      b"ab".as_slice(),
      b"ab\x00".as_slice(),
      b"ab\x00\x00".as_slice(),
      b"ab\x00x".as_slice(),
      b"ab\x00\x01".as_slice(),
      b"ab\x01".as_slice(),
      b"ac".as_slice(),
      b"\x00".as_slice(),
      b"\x00\x00".as_slice(),
      b"\x00\x00\x00".as_slice(),
      b"\x00a".as_slice(),
    ] {
      add(k.to_vec());
    }

    // Skewed [0x00 * k, 0xFF] chains.
    for k in 0..=16usize {
      let mut key = alloc::vec![0x00u8; k];
      key.push(0xFFu8);
      add(key);
    }

    // Full 256-child fanout directly after an embedded NUL byte.
    for b in 0..=255u8 {
      let mut key = b"nul\x00".to_vec();
      key.push(b);
      add(key);
    }

    let snap = tx.commit();
    assert_eq!(snap.len(), oracle.len());
    assert_eq!(snap.indexes().0.len(), oracle.len());
    assert_eq!(snap.indexes().1.len(), oracle.len());

    for (k, v) in &oracle {
      let v = *v;
      assert_eq!(snap.get(k.as_slice()).map(|r| r.val), Some(v));
      assert_eq!(snap.indexes().0.get(k.as_slice()).map(|r| r.val), Some(v));
      assert_eq!(snap.indexes().1.count_exact(k.as_slice()), 1);
      assert_eq!(snap.indexes().2.count_exact(k.as_slice()), 1);
    }

    let got: Vec<(Vec<u8>, u64)> = snap.iter().map(|r| (r.id.clone(), r.val)).collect();
    let want: Vec<(Vec<u8>, u64)> = oracle.iter().map(|(k, v)| (k.clone(), *v)).collect();
    assert_eq!(got, want);

    // Verify prefix scan under embedded NUL isolates `b"ab\x00*"` from `b"ab"` and `b"ab\x01"`.
    let nul_pref: Vec<&[u8]> = snap
      .iter_prefix(b"ab\x00".as_slice())
      .map(|r| r.id.as_slice())
      .collect();
    assert_eq!(
      nul_pref,
      [
        b"ab\x00".as_slice(),
        b"ab\x00\x00".as_slice(),
        b"ab\x00\x01".as_slice(),
        b"ab\x00x".as_slice(),
      ]
    );
  });
}

#[test]
fn multibyte_utf8_keys_crud_prefix_bounds_and_delete() {
  for_both_text_tables!(|empty_tbl| {
    let sample = [
      "cafe",
      "café",
      "cafè",
      "café/latte",
      "café/mocha",
      "αβ",
      "αβγ",
      "привет",
      "привет/мир",
      "日本",
      "日本語",
      "日本国",
      "€100",
      "🦀",
      "🦀a",
      "🦀🦀",
      "𝄞",
    ];

    let mut oracle: BTreeMap<String, u64> = BTreeMap::new();
    let mut tx = empty_tbl.txn();
    for (i, &k) in sample.iter().enumerate() {
      let v = (i as u64) + 1;
      tx.insert(text_row(k, v)).unwrap();
      oracle.insert(String::from(k), v);
    }
    let snap = tx.commit();

    assert_eq!(snap.len(), oracle.len());
    for (k, v) in &oracle {
      let v = *v;
      assert_eq!(snap.get(k.as_str()).map(|r| r.val), Some(v));
      assert_eq!(snap.indexes().0.get(k.as_str()).map(|r| r.val), Some(v));
      assert_eq!(snap.indexes().1.count_exact(k.as_str()), 1);
      assert_eq!(snap.indexes().2.count_exact(k.as_str()), 1);
    }

    let got_fwd: Vec<&str> = snap.iter().map(|r| r.id.as_str()).collect();
    let want_fwd: Vec<&str> = oracle.keys().map(String::as_str).collect();
    assert_eq!(got_fwd, want_fwd);

    let got_rev: Vec<&str> = snap.iter_rev().map(|r| r.id.as_str()).collect();
    let want_rev: Vec<&str> = oracle.keys().rev().map(String::as_str).collect();
    assert_eq!(got_rev, want_rev);

    // Prefix & longest_prefix across multi-byte boundaries.
    for pref in ["café", "日本", "🦀", "привет", "nonexistent-λ"] {
      let got_p: Vec<&str> = snap.iter_prefix(pref).map(|r| r.id.as_str()).collect();
      let want_p: Vec<&str> = oracle
        .keys()
        .filter(|k| k.starts_with(pref))
        .map(String::as_str)
        .collect();
      assert_eq!(got_p, want_p);

      let got_pr: Vec<&str> = snap.iter_prefix_rev(pref).map(|r| r.id.as_str()).collect();
      let mut want_pr = want_p.clone();
      want_pr.reverse();
      assert_eq!(got_pr, want_pr);
    }
    assert_eq!(
      snap.longest_prefix("日本語/辞書").map(|r| r.id.as_str()),
      Some("日本語")
    );
    assert_eq!(
      snap.longest_prefix("🦀ab").map(|r| r.id.as_str()),
      Some("🦀a")
    );

    // Lower-bound and reverse lower-bound probes on multi-byte keys.
    for probe in ["café", "αββ", "日本", "🦀b", "𝄞"] {
      let got_lb: Vec<&str> = snap
        .iter_lower_bound(probe)
        .map(|r| r.id.as_str())
        .collect();
      let want_lb: Vec<&str> = oracle
        .keys()
        .filter(|k| k.as_str() >= probe)
        .map(String::as_str)
        .collect();
      assert_eq!(got_lb, want_lb);

      let got_rlb: Vec<&str> = snap
        .iter_reverse_lower_bound(probe)
        .map(|r| r.id.as_str())
        .collect();
      let want_rlb: Vec<&str> = oracle
        .keys()
        .rev()
        .filter(|k| k.as_str() <= probe)
        .map(String::as_str)
        .collect();
      assert_eq!(got_rlb, want_rlb);
    }

    // Delete multi-byte keys and check remaining order.
    let mut tx2 = snap.txn();
    for del in ["café", "日本", "🦀", "привет"] {
      assert!(tx2.remove(del).is_some());
      oracle.remove(del);
    }
    let snap2 = tx2.commit();
    let got_after: Vec<&str> = snap2.iter().map(|r| r.id.as_str()).collect();
    let want_after: Vec<&str> = oracle.keys().map(String::as_str).collect();
    assert_eq!(got_after, want_after);
    assert_eq!(snap2.indexes().0.len(), oracle.len());
    assert_eq!(snap2.indexes().1.len(), oracle.len());
    assert_eq!(snap2.indexes().2.len(), oracle.len());
  });
}

#[test]
fn forward_prefix_iteration_edge_cases_and_oracle() {
  for_both_byte_tables!(|empty_tbl| {
    // 1. Empty table yields empty prefix iterators and remains fused.
    let mut empty_it = empty_tbl.iter_prefix(b"".as_slice());
    assert!(empty_it.next().is_none());
    assert!(empty_it.next().is_none());

    // 2. Long compressed edges (>24 bytes), binary keys without NUL, exact key + extensions,
    //    disjoint subtrees, and mid-edge divergence.
    let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
    let mut tx = empty_tbl.txn();
    let fixed_keys: &[&[u8]] = &[
      b"compressed_long_edge_segment_0123456789/alpha",
      b"compressed_long_edge_segment_0123456789/beta",
      b"compressed_long_edge_segment_0123456789",
      b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x13",
      b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12\x14",
      b"\xfe\xfd\xfc\xfb",
      b"disjoint/one",
      b"disjoint/two",
    ];
    for (i, &k) in fixed_keys.iter().enumerate() {
      let v = (i as u64) + 1;
      tx.insert(byte_row(k, v)).unwrap();
      oracle.insert(k.to_vec(), v);
    }

    // Add randomized binary keys (no NUL bytes) to exercise varied prefix splits.
    let mut rng = Rng::new(0x5EED_0002_CAFE_BABE);
    let extra = if cfg!(miri) { 40 } else { 200 };
    for i in 0..extra {
      let len = 1 + rng.gen_range(24);
      let mut key = Vec::with_capacity(len);
      for _ in 0..len {
        let b = 1 + (rng.gen_range(4) as u8);
        key.push(b);
      }
      if !oracle.contains_key(&key) {
        let v = 1000 + (i as u64);
        tx.insert(byte_row(&key, v)).unwrap();
        oracle.insert(key, v);
      }
    }
    let snap = tx.commit();

    // Curated prefixes: empty, exact match + extensions, unstored shared prefix, mid-edge match,
    // mid-edge divergence (must produce ZERO false matches), prefix longer than all keys.
    let mut probes: Vec<Vec<u8>> = alloc::vec![
      Vec::new(),
      b"compressed_long_edge_segment_0123456789".to_vec(),
      b"compressed_long_edge_".to_vec(),
      b"compressed_long_edge_X".to_vec(),
      b"compressed_long_edge_segment_0123456789/alpha/extra_too_long".to_vec(),
      b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12".to_vec(),
      b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x99".to_vec(),
      b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff".to_vec(),
      b"disjoint/".to_vec(),
    ];
    let rand_probes = if cfg!(miri) { 30 } else { 150 };
    for _ in 0..rand_probes {
      let len = rng.gen_range(8);
      let mut p = Vec::with_capacity(len);
      for _ in 0..len {
        p.push(1 + (rng.gen_range(5) as u8));
      }
      probes.push(p);
    }

    for probe in &probes {
      let want: Vec<&[u8]> = oracle
        .keys()
        .filter(|k| k.starts_with(probe))
        .map(Vec::as_slice)
        .collect();

      let mut it = snap.iter_prefix(probe.as_slice());
      let mut got = Vec::new();
      for row in &mut it {
        got.push(row.id.as_slice());
      }
      assert_eq!(got, want);
      // Fused exhaustion.
      assert!(it.next().is_none());
      assert!(it.next().is_none());

      let got_uniq: Vec<&[u8]> = snap
        .indexes()
        .0
        .iter_prefix(probe.as_slice())
        .map(|r| r.id.as_slice())
        .collect();
      assert_eq!(got_uniq, want);

      let got_sec: Vec<&[u8]> = snap
        .indexes()
        .1
        .iter_prefix(probe.as_slice())
        .map(|r| r.id.as_slice())
        .collect();
      assert_eq!(got_sec, want);
    }
  });
}

#[test]
fn reverse_full_iteration_high_fanout_and_multilevel_mirror() {
  for_both_byte_tables!(|empty_tbl| {
    // 1. High-fanout single levels starting at byte 0x00 (17, 48, 256 children).
    for fanout in [17usize, 48, 256] {
      let mut tx = empty_tbl.txn();
      for i in 0..fanout {
        let key = [i as u8];
        tx.insert(byte_row(&key, i as u64)).unwrap();
      }
      let snap = tx.commit();

      let fwd: Vec<&[u8]> = snap.iter().map(|r| r.id.as_slice()).collect();
      let mut rev_it = snap.iter_rev();
      let (lo, hi) = rev_it.size_hint();
      assert!(lo <= fanout);
      if let Some(upper) = hi {
        assert!(fanout <= upper);
      }
      let mut rev = Vec::with_capacity(fanout);
      for row in &mut rev_it {
        rev.push(row.id.as_slice());
      }
      assert!(rev_it.next().is_none());
      assert!(rev_it.next().is_none());

      let mut expected_rev = fwd.clone();
      expected_rev.reverse();
      assert_eq!(rev, expected_rev);
      assert_eq!(rev.last().copied(), Some([0u8].as_slice()));

      let uniq_rev: Vec<&[u8]> = snap
        .indexes()
        .0
        .iter_rev()
        .map(|r| r.id.as_slice())
        .collect();
      assert_eq!(uniq_rev, expected_rev);

      let sec_rev: Vec<&[u8]> = snap
        .indexes()
        .1
        .iter_rev()
        .map(|r| r.id.as_slice())
        .collect();
      assert_eq!(sec_rev, expected_rev);

      let multi_fwd: Vec<u64> = snap.indexes().2.iter().map(|r| r.val).collect();
      let mut multi_rev: Vec<u64> = snap.indexes().2.iter_rev().map(|r| r.val).collect();
      multi_rev.reverse();
      assert_eq!(multi_rev, multi_fwd);
    }

    // 2. Large multi-level variable-length tree mirror equivalence.
    let count = if cfg!(miri) { 100 } else { 600 };
    let mut rng = Rng::new(0x1702_ABCD_9876_5432);
    let mut tx = empty_tbl.txn();
    let mut seen = BTreeMap::new();
    for i in 0..count {
      let len = 1 + rng.gen_range(16);
      let mut key = Vec::with_capacity(len);
      for _ in 0..len {
        key.push(rng.gen_range(256) as u8);
      }
      if !seen.contains_key(&key) {
        tx.insert(byte_row(&key, i as u64)).unwrap();
        seen.insert(key, i as u64);
      }
    }
    let snap = tx.commit();

    let fwd: Vec<&[u8]> = snap.iter().map(|r| r.id.as_slice()).collect();
    let mut rev: Vec<&[u8]> = snap.iter_rev().map(|r| r.id.as_slice()).collect();
    rev.reverse();
    assert_eq!(rev, fwd);

    let uniq_fwd: Vec<&[u8]> = snap.indexes().0.iter().map(|r| r.id.as_slice()).collect();
    let mut uniq_rev: Vec<&[u8]> = snap
      .indexes()
      .0
      .iter_rev()
      .map(|r| r.id.as_slice())
      .collect();
    uniq_rev.reverse();
    assert_eq!(uniq_rev, uniq_fwd);

    let sec_fwd: Vec<&[u8]> = snap.indexes().1.iter().map(|r| r.id.as_slice()).collect();
    let mut sec_rev: Vec<&[u8]> = snap
      .indexes()
      .1
      .iter_rev()
      .map(|r| r.id.as_slice())
      .collect();
    sec_rev.reverse();
    assert_eq!(sec_rev, sec_fwd);
  });
}
