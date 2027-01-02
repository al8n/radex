extern crate alloc;

use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};

use radex::{
  CheapClone, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, SecondaryIndex, Table,
  UniqueIndex, unsync,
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
  const NAME: &'static str = "bounds.code";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &ByteRow) -> Option<Self::Ref<'_>> {
    Some(row.code.as_slice())
  }
}

struct ByteGroup;
impl KeyExtractor<ByteRow> for ByteGroup {
  const NAME: &'static str = "bounds.group";
  const ALLOW_MISSING: bool = false;
  type Key = [u8];
  type Ref<'a> = &'a [u8];

  fn extract(row: &ByteRow) -> Option<Self::Ref<'_>> {
    Some(row.group.as_slice())
  }
}

struct ByteTags;
impl MultiKeyExtractor<ByteRow> for ByteTags {
  const NAME: &'static str = "bounds.tags";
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

fn make_row(id: &[u8], group: &[u8], extra_tag: &[u8], val: u64) -> ByteRow {
  Arc::new(ByteEntry {
    id: id.to_vec(),
    code: id.to_vec(),
    group: group.to_vec(),
    tags: alloc::vec![id.to_vec(), extra_tag.to_vec()],
    val,
  })
}

fn simple_row(id: &[u8], val: u64) -> ByteRow {
  make_row(id, id, id, val)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SignedRow {
  id: i64,
  code: i64,
  group: i64,
  tag: i64,
}

impl CheapClone for SignedRow {}

struct SignedId;
impl PrimaryKey<SignedRow> for SignedId {
  type Key = i64;
  type Ref<'a> = &'a i64;

  fn extract(row: &SignedRow) -> Self::Ref<'_> {
    &row.id
  }
}

struct SignedCode;
impl KeyExtractor<SignedRow> for SignedCode {
  const NAME: &'static str = "signed.code";
  const ALLOW_MISSING: bool = false;
  type Key = i64;
  type Ref<'a> = &'a i64;

  fn extract(row: &SignedRow) -> Option<Self::Ref<'_>> {
    Some(&row.code)
  }
}

struct SignedGroup;
impl KeyExtractor<SignedRow> for SignedGroup {
  const NAME: &'static str = "signed.group";
  const ALLOW_MISSING: bool = false;
  type Key = i64;
  type Ref<'a> = &'a i64;

  fn extract(row: &SignedRow) -> Option<Self::Ref<'_>> {
    Some(&row.group)
  }
}

struct SignedTag;
impl MultiKeyExtractor<SignedRow> for SignedTag {
  const NAME: &'static str = "signed.tag";
  const ALLOW_MISSING: bool = false;
  type Key = i64;
  type Ref<'a> = &'a i64;
  type Iter<'a> = core::iter::Once<&'a i64>;

  fn extract(row: &SignedRow) -> Self::Iter<'_> {
    core::iter::once(&row.tag)
  }
}

type SyncSignedIndexes = (
  UniqueIndex<SignedRow, SignedCode>,
  SecondaryIndex<SignedRow, SignedGroup>,
  MultiIndex<SignedRow, SignedTag>,
);
type SyncSignedTable = Table<SignedRow, SignedId, SyncSignedIndexes>;

type UnsyncSignedIndexes = (
  unsync::UniqueIndex<SignedRow, SignedCode>,
  unsync::SecondaryIndex<SignedRow, SignedGroup>,
  unsync::MultiIndex<SignedRow, SignedTag>,
);
type UnsyncSignedTable = unsync::Table<SignedRow, SignedId, UnsyncSignedIndexes>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct U64Row {
  id: u64,
}

impl CheapClone for U64Row {}

struct U64Id;
impl PrimaryKey<U64Row> for U64Id {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &U64Row) -> Self::Ref<'_> {
    &row.id
  }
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

macro_rules! assert_byte_table_matches_oracle {
  ($snap:expr, $oracle:expr) => {{
    let snap = &$snap;
    let oracle: &BTreeMap<Vec<u8>, (Vec<u8>, Vec<u8>, u64)> = &$oracle;

    assert_eq!(snap.len(), oracle.len());
    assert_eq!(snap.is_empty(), oracle.is_empty());
    assert_eq!(snap.indexes().0.len(), oracle.len());

    let got_primary: Vec<(Vec<u8>, u64)> = snap.iter().map(|r| (r.id.clone(), r.val)).collect();
    let want_primary: Vec<(Vec<u8>, u64)> = oracle
      .iter()
      .map(|(k, (_, _, v))| (k.clone(), *v))
      .collect();
    assert_eq!(got_primary, want_primary);

    assert_eq!(
      snap.first().map(|r| (r.id.as_slice(), r.val)),
      oracle
        .first_key_value()
        .map(|(k, (_, _, v))| (k.as_slice(), *v))
    );
    assert_eq!(
      snap.last().map(|r| (r.id.as_slice(), r.val)),
      oracle
        .last_key_value()
        .map(|(k, (_, _, v))| (k.as_slice(), *v))
    );

    let got_uniq: Vec<(Vec<u8>, u64)> = snap
      .indexes()
      .0
      .iter()
      .map(|r| (r.id.clone(), r.val))
      .collect();
    assert_eq!(got_uniq, want_primary);

    // Build expected secondary (group, id) and multi (tag, id) sequences.
    let mut want_sec: Vec<(Vec<u8>, Vec<u8>, u64)> = oracle
      .iter()
      .map(|(id, (g, _, v))| (g.clone(), id.clone(), *v))
      .collect();
    want_sec.sort();
    let got_sec: Vec<(Vec<u8>, Vec<u8>, u64)> = snap
      .indexes()
      .1
      .iter()
      .map(|r| (r.group.clone(), r.id.clone(), r.val))
      .collect();
    assert_eq!(got_sec, want_sec);

    let mut want_multi: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();
    for (id, (_, extra, v)) in oracle {
      want_multi.push((id.clone(), id.clone(), *v));
      if extra != id {
        want_multi.push((extra.clone(), id.clone(), *v));
      }
    }
    want_multi.sort();
    let got_multi_pairs: Vec<(Vec<u8>, u64)> = snap
      .indexes()
      .2
      .iter()
      .map(|r| (r.id.clone(), r.val))
      .collect();
    let want_multi_pairs: Vec<(Vec<u8>, u64)> = want_multi
      .iter()
      .map(|(_, id, v)| (id.clone(), *v))
      .collect();
    assert_eq!(got_multi_pairs, want_multi_pairs);
  }};
}

#[test]
fn large_dataset_and_randomized_churn_matches_oracle() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let bulk_n = if cfg!(miri) { 100 } else { 1_000 };
      let mut rng = Rng::new(0x0005_F00D_CAFE_1234);

      // 1. Bulk fixed-length 8-byte keys -> lookup & extrema -> delete all down to empty.
      {
        let mut oracle: BTreeMap<Vec<u8>, (Vec<u8>, Vec<u8>, u64)> = BTreeMap::new();
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(bulk_n);
        let mut tx = <$table_ty>::new().txn();
        for i in 0..bulk_n {
          let k = rng.next_u64().to_be_bytes().to_vec();
          let g = [b'g', (i % 16) as u8];
          let t = [b't', (i % 32) as u8];
          let v = (i as u64) + 1;
          if !oracle.contains_key(&k) {
            tx.insert(make_row(&k, &g, &t, v)).unwrap();
            oracle.insert(k.clone(), (g.to_vec(), t.to_vec(), v));
            keys.push(k);
          }
        }
        let snap = tx.commit();
        assert_byte_table_matches_oracle!(snap, oracle);

        let mut dtx = snap.txn();
        for k in keys.iter().rev() {
          let (_, _, expected_v) = oracle.remove(k).unwrap();
          let removed = dtx.remove(k.as_slice()).unwrap();
          assert_eq!(removed.val, expected_v);
        }
        let empty = dtx.commit();
        assert_byte_table_matches_oracle!(empty, oracle);
      }

      // 2. Bulk variable-length keys + randomized interleaved insert/overwrite/remove/prefix/
      //    where/clear churn verified against oracle down to empty.
      {
        let mut oracle: BTreeMap<Vec<u8>, (Vec<u8>, Vec<u8>, u64)> = BTreeMap::new();
        let mut snap = <$table_ty>::new();
        let pool_size = if cfg!(miri) { 48 } else { 220 };
        let mut key_pool: Vec<Vec<u8>> = Vec::with_capacity(pool_size);
        for i in 0..pool_size {
          let len = rng.gen_range(18);
          let mut k = Vec::with_capacity(len);
          for _ in 0..len {
            k.push((rng.gen_range(6) as u8) * 17);
          }
          if i % 11 == 0 {
            k.clear();
            k.extend_from_slice(b"grp/");
            k.push((i % 256) as u8);
          }
          key_pool.push(k);
        }

        let steps = if cfg!(miri) { 100 } else { 600 };
        for step in 0..steps {
          let mut tx = snap.txn();
          match rng.gen_range(10) {
            0..=4 => {
              let k = &key_pool[rng.gen_range(key_pool.len())];
              let g = [b'G', (rng.gen_range(12)) as u8];
              let t = [b'T', (rng.gen_range(20)) as u8];
              let v = (step as u64) + 1;
              let prev = tx.insert(make_row(k, &g, &t, v)).unwrap();
              let expected_prev = oracle.insert(k.clone(), (g.to_vec(), t.to_vec(), v));
              assert_eq!(prev.map(|r| r.val), expected_prev.map(|(_, _, ov)| ov));
            }
            5..=6 => {
              let k = &key_pool[rng.gen_range(key_pool.len())];
              let removed = tx.remove(k.as_slice());
              let expected_removed = oracle.remove(k);
              assert_eq!(
                removed.map(|r| r.val),
                expected_removed.map(|(_, _, ov)| ov)
              );
            }
            7 => {
              let prefix = if rng.gen_range(2) == 0 {
                b"grp/".as_slice()
              } else {
                &[0u8]
              };
              let got_n = tx.remove_prefix(prefix);
              let before = oracle.len();
              oracle.retain(|k, _| !k.starts_with(prefix));
              assert_eq!(got_n, before - oracle.len());
            }
            8 => {
              let rem_mod = (rng.gen_range(4) as u64) + 2;
              let got_n = tx.remove_where(|r| r.val % rem_mod == 0);
              let before = oracle.len();
              oracle.retain(|_, (_, _, v)| *v % rem_mod != 0);
              assert_eq!(got_n, before - oracle.len());
            }
            _ => {
              if step % 97 == 0 {
                let got_n = tx.clear();
                assert_eq!(got_n, oracle.len());
                oracle.clear();
              } else {
                let k = &key_pool[rng.gen_range(key_pool.len())];
                assert_eq!(
                  tx.get(k.as_slice()).map(|r| r.val),
                  oracle.get(k).map(|(_, _, v)| *v)
                );
              }
            }
          }
          snap = tx.commit();
          if step % 15 == 0 || step + 1 == steps {
            assert_byte_table_matches_oracle!(snap, oracle);
          }
        }

        // Drain remaining entries down to empty.
        let mut final_tx = snap.txn();
        let remaining: Vec<Vec<u8>> = oracle.keys().cloned().collect();
        for k in remaining {
          oracle.remove(&k);
          assert!(final_tx.remove(k.as_slice()).is_some());
        }
        let empty = final_tx.commit();
        assert_byte_table_matches_oracle!(empty, oracle);
      }
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn lower_bound_seek_edges_signed_ints_and_oracle() {
  macro_rules! check_bytes {
    ($table_ty:ty) => {{
      let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut tx = <$table_ty>::new().txn();

      let curated: &[&[u8]] = &[
        b"",
        b"a",
        b"ab",
        b"abc",
        b"abd",
        b"b",
        b"long_compressed_prefix_0123456789_branch/alpha",
        b"long_compressed_prefix_0123456789_branch/gamma",
        b"long_compressed_prefix_0123456789_branch/zeta",
        b"long_compressed_prefix_0123456789_next/item",
        b"zz",
      ];
      for (i, &k) in curated.iter().enumerate() {
        let v = (i as u64) + 1;
        tx.insert(simple_row(k, v)).unwrap();
        oracle.insert(k.to_vec(), v);
      }

      let mut rng = Rng::new(0x1704_BEEF_1234_5678);
      let rand_n = if cfg!(miri) { 35 } else { 180 };
      for i in 0..rand_n {
        let len = rng.gen_range(12);
        let mut k = Vec::with_capacity(len);
        for _ in 0..len {
          k.push(b'a' + (rng.gen_range(6) as u8));
        }
        if !oracle.contains_key(&k) {
          let v = 1000 + (i as u64);
          tx.insert(simple_row(&k, v)).unwrap();
          oracle.insert(k, v);
        }
      }
      let snap = tx.commit();

      let mut probes: Vec<Vec<u8>> = alloc::vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"aa".to_vec(),
        b"ab".to_vec(),
        b"abb".to_vec(),
        b"abc".to_vec(),
        b"abca".to_vec(),
        b"abd".to_vec(),
        b"abe".to_vec(),
        b"long_compressed_prefix_0123456789".to_vec(),
        b"long_compressed_prefix_0123456789_a".to_vec(),
        b"long_compressed_prefix_0123456789_branch/beta".to_vec(),
        b"long_compressed_prefix_0123456789_branch/omega".to_vec(),
        b"long_compressed_prefix_0123456789_z".to_vec(),
        b"zz".to_vec(),
        b"zzz".to_vec(),
        b"\xff\xff".to_vec(),
      ];
      let rand_probes = if cfg!(miri) { 25 } else { 120 };
      for _ in 0..rand_probes {
        let len = rng.gen_range(12);
        let mut p = Vec::with_capacity(len);
        for _ in 0..len {
          p.push(b'a' + (rng.gen_range(6) as u8));
        }
        probes.push(p);
      }

      for probe in &probes {
        let want: Vec<&[u8]> = oracle
          .range(probe.clone()..)
          .map(|(k, _)| k.as_slice())
          .collect();

        let got_t: Vec<&[u8]> = snap
          .iter_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_u: Vec<&[u8]> = snap
          .indexes()
          .0
          .iter_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_s: Vec<&[u8]> = snap
          .indexes()
          .1
          .iter_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_m: Vec<&[u8]> = snap
          .indexes()
          .2
          .iter_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        assert_eq!(got_t, want);
        assert_eq!(got_u, want);
        assert_eq!(got_s, want);
        assert_eq!(got_m, want);
      }
    }};
  }

  check_bytes!(SyncByteTable);
  check_bytes!(UnsyncByteTable);

  macro_rules! check_signed {
    ($table_ty:ty) => {{
      let values = [
        i64::MIN,
        i64::MIN + 1,
        -100_000,
        -256,
        -255,
        -2,
        -1,
        0,
        1,
        2,
        255,
        256,
        100_000,
        i64::MAX - 1,
        i64::MAX,
      ];
      let mut tx = <$table_ty>::new().txn();
      for &k in values.iter().rev() {
        tx.insert(SignedRow {
          id: k,
          code: k,
          group: k,
          tag: k,
        })
        .unwrap();
      }
      let snap = tx.commit();

      let probes = [
        i64::MIN,
        i64::MIN + 2,
        -500,
        -256,
        -1,
        0,
        1,
        255,
        257,
        i64::MAX - 1,
        i64::MAX,
      ];
      for &p in &probes {
        let want: Vec<i64> = values.iter().copied().filter(|&v| v >= p).collect();
        let got_t: Vec<i64> = snap.iter_lower_bound(&p).map(|r| r.id).collect();
        let got_u: Vec<i64> = snap
          .indexes()
          .0
          .iter_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        let got_s: Vec<i64> = snap
          .indexes()
          .1
          .iter_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        let got_m: Vec<i64> = snap
          .indexes()
          .2
          .iter_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        assert_eq!(got_t, want);
        assert_eq!(got_u, want);
        assert_eq!(got_s, want);
        assert_eq!(got_m, want);
      }
    }};
  }

  check_signed!(SyncSignedTable);
  check_signed!(UnsyncSignedTable);
}

#[test]
fn reverse_lower_bound_seek_edges_signed_ints_and_oracle() {
  macro_rules! check_bytes {
    ($table_ty:ty) => {{
      let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut tx = <$table_ty>::new().txn();

      let curated: &[&[u8]] = &[
        b"",
        b"a",
        b"ab",
        b"abc",
        b"abd",
        b"b",
        b"long_compressed_prefix_0123456789_alpha/one",
        b"long_compressed_prefix_0123456789_branch/beta",
        b"long_compressed_prefix_0123456789_branch/gamma",
        b"long_compressed_prefix_0123456789_branch/zeta",
        b"zz",
      ];
      for (i, &k) in curated.iter().enumerate() {
        let v = (i as u64) + 1;
        tx.insert(simple_row(k, v)).unwrap();
        oracle.insert(k.to_vec(), v);
      }

      let mut rng = Rng::new(0x1705_CAFE_9876_4321);
      let rand_n = if cfg!(miri) { 35 } else { 180 };
      for i in 0..rand_n {
        let len = rng.gen_range(12);
        let mut k = Vec::with_capacity(len);
        for _ in 0..len {
          k.push(b'a' + (rng.gen_range(6) as u8));
        }
        if !oracle.contains_key(&k) {
          let v = 1000 + (i as u64);
          tx.insert(simple_row(&k, v)).unwrap();
          oracle.insert(k, v);
        }
      }
      let snap = tx.commit();

      let mut probes: Vec<Vec<u8>> = alloc::vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"aa".to_vec(),
        b"ab".to_vec(),
        b"abb".to_vec(),
        b"abc".to_vec(),
        b"abca".to_vec(),
        b"abd".to_vec(),
        b"abe".to_vec(),
        b"long_compressed_prefix_0123456789".to_vec(),
        b"long_compressed_prefix_0123456789_branch/a".to_vec(),
        b"long_compressed_prefix_0123456789_branch/delta".to_vec(),
        b"long_compressed_prefix_0123456789_branch/omega".to_vec(),
        b"long_compressed_prefix_0123456789_z".to_vec(),
        b"zz".to_vec(),
        b"\xff\xff".to_vec(),
      ];
      let rand_probes = if cfg!(miri) { 25 } else { 120 };
      for _ in 0..rand_probes {
        let len = rng.gen_range(12);
        let mut p = Vec::with_capacity(len);
        for _ in 0..len {
          p.push(b'a' + (rng.gen_range(6) as u8));
        }
        probes.push(p);
      }

      for probe in &probes {
        let want: Vec<&[u8]> = oracle
          .range(..=probe.clone())
          .rev()
          .map(|(k, _)| k.as_slice())
          .collect();

        let got_t: Vec<&[u8]> = snap
          .iter_reverse_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_u: Vec<&[u8]> = snap
          .indexes()
          .0
          .iter_reverse_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_s: Vec<&[u8]> = snap
          .indexes()
          .1
          .iter_reverse_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        let got_m: Vec<&[u8]> = snap
          .indexes()
          .2
          .iter_reverse_lower_bound(probe.as_slice())
          .map(|r| r.id.as_slice())
          .collect();
        assert_eq!(got_t, want);
        assert_eq!(got_u, want);
        assert_eq!(got_s, want);
        assert_eq!(got_m, want);
      }

      // Empty probe when empty key `b""` is absent must yield empty.
      let mut dtx = snap.txn();
      assert!(dtx.remove(b"".as_slice()).is_some());
      let no_empty = dtx.commit();
      assert_eq!(no_empty.iter_reverse_lower_bound(b"".as_slice()).count(), 0);
    }};
  }

  check_bytes!(SyncByteTable);
  check_bytes!(UnsyncByteTable);

  macro_rules! check_signed {
    ($table_ty:ty) => {{
      let values = [
        i64::MIN,
        i64::MIN + 1,
        -100_000,
        -256,
        -255,
        -2,
        -1,
        0,
        1,
        2,
        255,
        256,
        100_000,
        i64::MAX - 1,
        i64::MAX,
      ];
      let mut tx = <$table_ty>::new().txn();
      for &k in &values {
        tx.insert(SignedRow {
          id: k,
          code: k,
          group: k,
          tag: k,
        })
        .unwrap();
      }
      let snap = tx.commit();

      let probes = [
        i64::MIN,
        i64::MIN + 2,
        -500,
        -256,
        -1,
        0,
        1,
        255,
        257,
        i64::MAX - 1,
        i64::MAX,
      ];
      for &p in &probes {
        let want: Vec<i64> = values.iter().rev().copied().filter(|&v| v <= p).collect();
        let got_t: Vec<i64> = snap.iter_reverse_lower_bound(&p).map(|r| r.id).collect();
        let got_u: Vec<i64> = snap
          .indexes()
          .0
          .iter_reverse_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        let got_s: Vec<i64> = snap
          .indexes()
          .1
          .iter_reverse_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        let got_m: Vec<i64> = snap
          .indexes()
          .2
          .iter_reverse_lower_bound(&p)
          .map(|r| r.id)
          .collect();
        assert_eq!(got_t, want);
        assert_eq!(got_u, want);
        assert_eq!(got_s, want);
        assert_eq!(got_m, want);
      }
    }};
  }

  check_signed!(SyncSignedTable);
  check_signed!(UnsyncSignedTable);
}

#[test]
fn absent_removals_preserve_clean_state_and_contents() {
  macro_rules! check {
    ($table_ty:ty, $u64_table_ty:ty) => {{
      // 1. Sole leaf: removing extension or proper prefix returns None and leaves txn clean.
      let mut tx = <$table_ty>::new().txn();
      tx.insert(simple_row(b"sole_leaf_key", 1)).unwrap();
      let sole = tx.commit();

      let mut clean_tx = sole.txn();
      assert!(clean_tx.remove(b"".as_slice()).is_none());
      assert!(clean_tx.remove(b"sole".as_slice()).is_none());
      assert!(clean_tx.remove(b"sole_leaf_key/ext".as_slice()).is_none());
      assert!(clean_tx.remove(b"sole_leaf_kex".as_slice()).is_none());
      assert!(!clean_tx.is_dirty());
      let after_sole = clean_tx.commit();
      assert_eq!(after_sole.len(), 1);
      assert_eq!(
        after_sole.get(b"sole_leaf_key".as_slice()).map(|r| r.val),
        Some(1)
      );

      // 2. Multi-branch compressed tree: uninserted proper prefix, mid-edge partial prefix, and
      //    double-remove.
      let mut tx = <$table_ty>::new().txn();
      tx.insert(simple_row(b"shared_long_compressed_edge/a", 10))
        .unwrap();
      tx.insert(simple_row(b"shared_long_compressed_edge/b", 20))
        .unwrap();
      let multi = tx.commit();

      let mut rtx = multi.txn();
      assert!(rtx.remove(b"shared".as_slice()).is_none());
      assert!(
        rtx
          .remove(b"shared_long_compressed_edge/".as_slice())
          .is_none()
      );
      assert!(
        rtx
          .remove(b"shared_long_compressed_edge/c".as_slice())
          .is_none()
      );
      assert!(!rtx.is_dirty());

      // First remove succeeds; second remove of same key returns None without altering sibling.
      assert_eq!(
        rtx
          .remove(b"shared_long_compressed_edge/a".as_slice())
          .map(|r| r.val),
        Some(10)
      );
      assert!(rtx.is_dirty());
      assert!(
        rtx
          .remove(b"shared_long_compressed_edge/a".as_slice())
          .is_none()
      );
      assert!(
        rtx
          .remove(b"shared_long_compressed_edge/".as_slice())
          .is_none()
      );
      let after = rtx.commit();
      assert_eq!(after.len(), 1);
      assert_eq!(
        after
          .get(b"shared_long_compressed_edge/b".as_slice())
          .map(|r| r.val),
        Some(20)
      );
      assert_eq!(after.indexes().0.len(), 1);
      assert_eq!(after.indexes().1.len(), 1);
      assert_eq!(after.indexes().2.len(), 1);

      // 3. Numeric zero-prefix sharing (`0u64` absent while `1`, `256`, `65536` exist).
      let mut utx = <$u64_table_ty>::new().txn();
      for id in [1u64, 256, 65_536] {
        utx.insert(U64Row { id }).unwrap();
      }
      let usnap = utx.commit();
      let mut urtx = usnap.txn();
      assert!(urtx.remove(&0u64).is_none());
      assert!(urtx.remove(&2u64).is_none());
      assert!(!urtx.is_dirty());
      let usnap2 = urtx.commit();
      let remaining: Vec<u64> = usnap2.iter().map(|r| r.id).collect();
      assert_eq!(remaining, [1, 256, 65_536]);
    }};
  }

  check!(SyncByteTable, Table<U64Row, U64Id>);
  check!(UnsyncByteTable, unsync::Table<U64Row, U64Id>);
}

#[test]
fn prefix_chain_deletion_in_both_orders_preserves_descendants() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let chain: &[&[u8]] = &[b"", b"A", b"AB", b"ABC", b"ABCD"];
      let siblings: &[&[u8]] = &[b"AX", b"ABX", b"ABCX", b"Z"];

      let deletion_orders: [&[&[u8]]; 3] = [
        &[b"", b"A", b"AB", b"ABC", b"ABCD"],
        &[b"ABCD", b"ABC", b"AB", b"A", b""],
        &[b"AB", b"A", b"ABC", b"", b"ABCD"],
      ];

      for order in deletion_orders {
        let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        let mut tx = <$table_ty>::new().txn();
        for (i, &k) in chain.iter().chain(siblings.iter()).enumerate() {
          let v = (i as u64) + 1;
          tx.insert(simple_row(k, v)).unwrap();
          oracle.insert(k.to_vec(), v);
        }
        let mut snap = tx.commit();

        for &target in order {
          let expected_v = oracle.remove(target).unwrap();
          let mut rtx = snap.txn();
          assert_eq!(rtx.remove(target).map(|r| r.val), Some(expected_v));
          snap = rtx.commit();

          assert!(snap.get(target).is_none());
          assert!(snap.indexes().0.get(target).is_none());
          assert_eq!(snap.indexes().1.count_exact(target), 0);
          assert_eq!(snap.indexes().2.count_exact(target), 0);

          assert_eq!(snap.len(), oracle.len());
          for (k, v) in &oracle {
            let v = *v;
            assert_eq!(snap.get(k.as_slice()).map(|r| r.val), Some(v));
            assert_eq!(snap.indexes().0.get(k.as_slice()).map(|r| r.val), Some(v));
            assert_eq!(snap.indexes().1.count_exact(k.as_slice()), 1);
            assert_eq!(snap.indexes().2.count_exact(k.as_slice()), 1);
          }
          let got: Vec<&[u8]> = snap.iter().map(|r| r.id.as_slice()).collect();
          let want: Vec<&[u8]> = oracle.keys().map(Vec::as_slice).collect();
          assert_eq!(got, want);
        }
      }
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn path_compression_collapse_and_fanout_shrink_to_empty() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut tx = <$table_ty>::new().txn();

      // 1. Two-child compressed branch to test path-compression collapse.
      let left = b"collapse/long_common_edge_0123456789/left".to_vec();
      let right = b"collapse/long_common_edge_0123456789/right".to_vec();
      tx.insert(simple_row(&left, 1000)).unwrap();
      tx.insert(simple_row(&right, 1001)).unwrap();
      oracle.insert(left.clone(), 1000);
      oracle.insert(right.clone(), 1001);

      // 2. Full 256-child branching node under `b"fan/"`.
      for b in 0..=255u8 {
        let mut k = b"fan/".to_vec();
        k.push(b);
        let v = u64::from(b) + 1;
        tx.insert(simple_row(&k, v)).unwrap();
        oracle.insert(k, v);
      }
      let mut snap = tx.commit();

      // Delete right sibling -> triggers branch collapse into surviving left leaf.
      let mut c_tx = snap.txn();
      assert_eq!(c_tx.remove(right.as_slice()).map(|r| r.val), Some(1001));
      oracle.remove(&right);
      snap = c_tx.commit();
      assert_eq!(snap.get(left.as_slice()).map(|r| r.val), Some(1000));
      assert_eq!(
        snap
          .longest_prefix(b"collapse/long_common_edge_0123456789/left/extra".as_slice())
          .map(|r| r.val),
        Some(1000)
      );
      assert_eq!(
        snap.indexes().0.get(left.as_slice()).map(|r| r.val),
        Some(1000)
      );
      assert_eq!(snap.indexes().1.count_exact(left.as_slice()), 1);

      // Shrink the 256-child level across 256 -> 48 -> 16 -> 8 -> 1 -> 0 in scrambled order.
      let del_order: Vec<u8> = (0u16..256).map(|i| ((i * 97 + 41) % 256) as u8).collect();
      let remaining_targets = [48usize, 16, 8, 1, 0];
      let mut deleted = 0usize;
      for &target_rem in &remaining_targets {
        let delete_until = 256 - target_rem;
        let mut rtx = snap.txn();
        while deleted < delete_until {
          let mut k = b"fan/".to_vec();
          k.push(del_order[deleted]);
          let expected_v = oracle.remove(&k).unwrap();
          assert_eq!(rtx.remove(k.as_slice()).map(|r| r.val), Some(expected_v));
          deleted += 1;
        }
        snap = rtx.commit();

        assert_eq!(snap.len(), oracle.len());
        assert_eq!(snap.indexes().0.len(), oracle.len());
        assert_eq!(snap.indexes().1.len(), oracle.len());
        for (k, v) in &oracle {
          let v = *v;
          assert_eq!(snap.get(k.as_slice()).map(|r| r.val), Some(v));
          assert_eq!(snap.indexes().0.get(k.as_slice()).map(|r| r.val), Some(v));
          assert_eq!(snap.indexes().1.count_exact(k.as_slice()), 1);
        }
        let got: Vec<&[u8]> = snap.iter().map(|r| r.id.as_slice()).collect();
        let want: Vec<&[u8]> = oracle.keys().map(Vec::as_slice).collect();
        assert_eq!(got, want);
      }

      // Delete final remaining key -> completely empty.
      let mut ftx = snap.txn();
      assert_eq!(ftx.remove(left.as_slice()).map(|r| r.val), Some(1000));
      let empty = ftx.commit();
      assert!(empty.is_empty());
      assert!(empty.indexes().0.is_empty());
      assert!(empty.indexes().1.is_empty());
      assert!(empty.indexes().2.is_empty());
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}

#[test]
fn remove_prefix_positions_mid_edge_and_empty_prefix() {
  macro_rules! check {
    ($table_ty:ty) => {{
      let keys: &[&[u8]] = &[
        b"aaa/1",
        b"aaa/2",
        b"mi",
        b"mid",
        b"mid/1",
        b"mid/2",
        b"mie",
        b"long_edge_prefix_0123456789/x",
        b"long_edge_prefix_0123456789/y",
        b"solo_match",
        b"zzz/1",
        b"zzz/2",
      ];

      let mut oracle: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
      let mut tx = <$table_ty>::new().txn();
      for (i, &k) in keys.iter().enumerate() {
        let v = (i as u64) + 1;
        tx.insert(simple_row(k, v)).unwrap();
        oracle.insert(k.to_vec(), v);
      }
      let mut snap = tx.commit();

      // 1. Unmatched prefix returns 0 and keeps clean txn clean.
      let mut clean_tx = snap.txn();
      assert_eq!(clean_tx.remove_prefix(b"nope/".as_slice()), 0);
      assert_eq!(
        clean_tx.remove_prefix(b"long_edge_prefix_0123456789/z".as_slice()),
        0
      );
      assert!(!clean_tx.is_dirty());
      snap = clean_tx.commit();
      assert_eq!(snap.len(), oracle.len());

      // 2. Delete start subtree, exact-key + descendants (middle), mid-edge partial prefix,
      //    single-match prefix, end subtree, and finally empty prefix (full clear).
      let steps: &[(&[u8], usize)] = &[
        (b"aaa/", 2),
        (b"mid", 3),
        (b"long_edge_prefix_0123", 2),
        (b"solo_match", 1),
        (b"zzz/", 2),
        (b"", 2),
      ];

      for &(pref, expected_removed) in steps {
        let mut rtx = snap.txn();
        let removed = rtx.remove_prefix(pref);
        assert_eq!(removed, expected_removed);
        let before = oracle.len();
        oracle.retain(|k, _| !k.starts_with(pref));
        assert_eq!(before - oracle.len(), expected_removed);
        snap = rtx.commit();

        assert_eq!(snap.len(), oracle.len());
        assert_eq!(snap.indexes().0.len(), oracle.len());
        assert_eq!(snap.indexes().1.len(), oracle.len());
        assert_eq!(snap.indexes().2.len(), oracle.len());

        let got: Vec<&[u8]> = snap.iter().map(|r| r.id.as_slice()).collect();
        let want: Vec<&[u8]> = oracle.keys().map(Vec::as_slice).collect();
        assert_eq!(got, want);
      }

      assert!(snap.is_empty());
      assert!(snap.indexes().0.is_empty());
      assert!(snap.indexes().1.is_empty());
      assert!(snap.indexes().2.is_empty());
    }};
  }

  check!(SyncByteTable);
  check!(UnsyncByteTable);
}
