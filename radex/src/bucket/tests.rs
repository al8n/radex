use std::vec::Vec;

use cheap_clone::CheapClone;

use super::Bucket;
use crate::PrimaryKey;

struct SelfId;

impl PrimaryKey<u64> for SelfId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &u64) -> Self::Ref<'_> {
    row
  }
}

#[test]
fn bucket_single_promote_replace_demote_prune() {
  let b = Bucket::single(20u64);
  assert_eq!(b.len(), 1);
  assert_eq!(b.get::<SelfId, _>(&20u64), Some(&20));
  assert_eq!(b.get::<SelfId, _>(&99u64), None);

  // Promote Single -> Many in sorted order.
  let b = b
    .insert::<SelfId, _>(&10u64, 10)
    .insert::<SelfId, _>(&30u64, 30);
  assert_eq!(b.len(), 3);
  assert_eq!(b.get::<SelfId, _>(&10u64), Some(&10));
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), std::vec![10, 20, 30]);

  // Snapshot isolation on COW insert.
  let snap = b.cheap_clone();
  let b = b
    .insert::<SelfId, _>(&20u64, 20)
    .insert::<SelfId, _>(&15u64, 15);
  assert_eq!(
    snap.iter().copied().collect::<Vec<_>>(),
    std::vec![10, 20, 30]
  );
  assert_eq!(
    b.iter().copied().collect::<Vec<_>>(),
    std::vec![10, 15, 20, 30]
  );

  // Remove absent key is a no-op; removing down to 1 demotes to Single; last returns None.
  let b = b.remove::<SelfId, _>(&999u64).unwrap();
  assert_eq!(b.len(), 4);
  let b = b
    .remove::<SelfId, _>(&15u64)
    .unwrap()
    .remove::<SelfId, _>(&30u64)
    .unwrap()
    .remove::<SelfId, _>(&10u64)
    .unwrap();
  assert_eq!(b.len(), 1);
  assert_eq!(b.iter().copied().collect::<Vec<_>>(), std::vec![20]);
  assert!(b.remove::<SelfId, _>(&20u64).is_none());
}

#[test]
fn bucket_query_key_flexibility() {
  use std::{borrow::Cow, string::String};

  struct StrId;

  impl PrimaryKey<&'static str> for StrId {
    type Key = str;
    type Ref<'a> = &'a str;

    fn extract<'a>(row: &'a &'static str) -> Self::Ref<'a> {
      row
    }
  }

  let b = Bucket::single("beta")
    .insert::<StrId, _>(&String::from("alpha"), "alpha")
    .insert::<StrId, _>(&Cow::Borrowed("gamma"), "gamma");

  assert_eq!(b.get::<StrId, _>("alpha"), Some(&"alpha"));
  assert_eq!(b.get::<StrId, _>(&String::from("beta")), Some(&"beta"));
  assert_eq!(b.get::<StrId, _>(&Cow::Borrowed("gamma")), Some(&"gamma"));

  let b = b
    .remove::<StrId, _>(&String::from("beta"))
    .unwrap()
    .remove::<StrId, _>(&Cow::Borrowed("alpha"))
    .unwrap();
  assert_eq!(b.get::<StrId, _>(&String::from("gamma")), Some(&"gamma"));
  assert!(b.remove::<StrId, _>("gamma").is_none());
}
