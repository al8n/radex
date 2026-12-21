extern crate alloc;

use alloc::{string::String, sync::Arc, vec::Vec};

use radex::{
  CheapClone, Error, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema, SchemaTable,
  SecondaryIndex, Table, TableTxn, UniqueIndex, unsync,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Order {
  id: u64,
  account_id: u64,
  symbol: &'static str,
}

impl CheapClone for Order {}

struct OrderId;

impl PrimaryKey<Order> for OrderId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &Order) -> Self::Ref<'_> {
    &row.id
  }
}

struct ByAccount;

impl KeyExtractor<Order> for ByAccount {
  const NAME: &'static str = "orders.account_id";
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &Order) -> Option<Self::Ref<'_>> {
    Some(&row.account_id)
  }
}

struct BySymbol;

impl KeyExtractor<Order> for BySymbol {
  const NAME: &'static str = "orders.symbol";
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &Order) -> Option<Self::Ref<'_>> {
    (!row.symbol.is_empty()).then_some(row.symbol)
  }
}

type OrderIndexes = (
  SecondaryIndex<Order, ByAccount>,
  SecondaryIndex<Order, BySymbol>,
);

#[derive(Clone, Default)]
struct TradingSchema {
  orders: Table<Order, OrderId, OrderIndexes>,
}

struct TradingSchemaTxn {
  orders: TableTxn<Order, OrderId, OrderIndexes>,
}

impl Schema for TradingSchema {
  type Txn = TradingSchemaTxn;

  fn begin(&self) -> Self::Txn {
    TradingSchemaTxn {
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

#[test]
fn unsync_inline_copy_rows_crud_and_snapshot_isolation() {
  let db = unsync::Radex::<TradingSchema>::default();
  let empty = db.snapshot();
  assert!(empty.orders.is_empty());

  {
    let mut tx = db.write();
    assert!(!tx.orders.is_dirty());
    // Removing a non-existent key keeps the table clean.
    assert!(tx.orders.remove(&99u64).is_none());
    assert!(!tx.orders.is_dirty());

    let o1 = Order {
      id: 1,
      account_id: 7,
      symbol: "BTC-USD",
    };
    let o2 = Order {
      id: 2,
      account_id: 7,
      symbol: "ETH-USD",
    };
    let o3 = Order {
      id: 3,
      account_id: 8,
      symbol: "BTC-PERP",
    };
    assert_eq!(tx.orders.insert(o1).unwrap(), None);
    assert_eq!(tx.orders.insert(o2).unwrap(), None);
    assert_eq!(tx.orders.insert(o3).unwrap(), None);
    assert!(tx.orders.is_dirty());
    assert_eq!(tx.orders.get(&2u64), Some(&o2));
    tx.commit();
  }

  assert!(empty.orders.is_empty());

  let snap = db.snapshot();
  assert_eq!(snap.orders.len(), 3);
  assert_eq!(snap.orders.indexes().0.count_exact(&7u64), 2);
  let btc_ids: Vec<u64> = snap
    .orders
    .indexes()
    .1
    .iter_prefix("BTC")
    .map(|o| o.id)
    .collect();
  assert_eq!(btc_ids, alloc::vec![3, 1]);

  // Update moves row across buckets and removes stale secondary entry.
  {
    let mut tx = db.write();
    let updated = Order {
      id: 1,
      account_id: 9,
      symbol: "SOL-USD",
    };
    let prev = tx.orders.insert(updated).unwrap().unwrap();
    assert_eq!(prev.account_id, 7);
    tx.commit();
  }

  let snap2 = db.snapshot();
  assert_eq!(snap2.orders.indexes().0.count_exact(&7u64), 1);
  assert_eq!(snap2.orders.indexes().0.count_exact(&9u64), 1);
  assert_eq!(snap2.orders.indexes().1.count_exact("BTC-USD"), 0);
  assert_eq!(snap2.orders.indexes().1.count_exact("SOL-USD"), 1);

  // Uncommitted transaction aborts cleanly on drop.
  {
    let mut tx = db.write();
    assert!(tx.orders.remove(&2u64).is_some());
    assert_eq!(tx.orders.len(), 2);
  }
  assert_eq!(db.snapshot().orders.len(), 3);
}

#[derive(Debug)]
struct User {
  id: u64,
  email: String,
  role: String,
  tags: Vec<String>,
}

type UserRow = Arc<User>;

struct UserId;

impl PrimaryKey<UserRow> for UserId {
  type Key = u64;
  type Ref<'a> = &'a u64;

  fn extract(row: &UserRow) -> Self::Ref<'_> {
    &row.id
  }
}

struct ByEmail;

impl KeyExtractor<UserRow> for ByEmail {
  const NAME: &'static str = "users.email";
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &UserRow) -> Option<Self::Ref<'_>> {
    (!row.email.is_empty()).then_some(row.email.as_str())
  }
}

struct ByRole;

impl KeyExtractor<UserRow> for ByRole {
  const NAME: &'static str = "users.role";
  type Key = str;
  type Ref<'a> = &'a str;

  fn extract(row: &UserRow) -> Option<Self::Ref<'_>> {
    (!row.role.is_empty()).then_some(row.role.as_str())
  }
}

struct ByTag;

impl MultiKeyExtractor<UserRow> for ByTag {
  const NAME: &'static str = "users.tags";
  type Key = str;
  type Ref<'a> = &'a str;
  type Iter<'a> = core::iter::Map<core::slice::Iter<'a, String>, fn(&'a String) -> &'a str>;

  fn extract(row: &UserRow) -> Self::Iter<'_> {
    row.tags.iter().map(String::as_str as fn(&String) -> &str)
  }
}

type UserTupleIndexes = (
  UniqueIndex<UserRow, ByEmail>,
  SecondaryIndex<UserRow, ByRole>,
  MultiIndex<UserRow, ByTag>,
);

#[derive(Clone, Default)]
struct UserSchema {
  users: Table<UserRow, UserId, UserTupleIndexes>,
}

struct UserSchemaTxn {
  users: TableTxn<UserRow, UserId, UserTupleIndexes>,
}

impl Schema for UserSchema {
  type Txn = UserSchemaTxn;

  fn begin(&self) -> Self::Txn {
    UserSchemaTxn {
      users: self.users.txn(),
    }
  }

  fn commit(txn: &mut Self::Txn) -> Self {
    Self {
      users: Table::commit_table(&mut txn.users),
    }
  }

  #[cfg(feature = "watch")]
  fn notify_changes_since(&self, old: &Self) {
    self.users.notify_changes_since(&old.users);
  }
}

#[test]
fn statement_atomicity_and_ownership_preserving_insert_error() {
  let db = unsync::Radex::<UserSchema>::default();

  let mut tx = db.write();
  tx.users
    .insert(Arc::new(User {
      id: 1,
      email: "alice@example.com".into(),
      role: "admin".into(),
      tags: alloc::vec!["rust".into(), "db".into()],
    }))
    .unwrap();

  // Fail on the 2nd index (MissingKey on role) AFTER 1st index (email) would have passed:
  // must leave zero phantom entry in `email` and return the rejected row intact.
  let bad_role = tx
    .users
    .insert(Arc::new(User {
      id: 2,
      email: "phantom@example.com".into(),
      role: String::new(),
      tags: alloc::vec!["ghost".into()],
    }))
    .unwrap_err();
  assert_eq!(bad_role.kind(), Error::missing_key("users.role"));
  assert!(bad_role.kind().is_missing_key());
  assert_eq!(bad_role.kind().index(), "users.role");
  assert_eq!(bad_role.into_row().id, 2);

  // Fail on UniqueViolation for email.
  let dup_email = tx
    .users
    .insert(Arc::new(User {
      id: 3,
      email: "alice@example.com".into(),
      role: "member".into(),
      tags: alloc::vec!["rust".into()],
    }))
    .unwrap_err();
  assert_eq!(dup_email.kind(), Error::unique_violation("users.email"));
  assert!(dup_email.kind().is_unique_violation());
  assert_eq!(
    dup_email
      .kind()
      .try_unwrap_unique_violation()
      .unwrap()
      .index(),
    "users.email"
  );
  assert_eq!(dup_email.into_row().id, 3);

  // Updating an existing row while keeping its own unique email succeeds.
  tx.users
    .insert(Arc::new(User {
      id: 1,
      email: "alice@example.com".into(),
      role: "staff".into(),
      tags: alloc::vec!["rust".into(), "systems".into()],
    }))
    .unwrap();

  let snap = tx.commit();
  assert_eq!(snap.users.len(), 1);
  assert!(snap.users.indexes().0.get("phantom@example.com").is_none());
  assert_eq!(snap.users.indexes().1.count_exact("admin"), 0);
  assert_eq!(snap.users.indexes().1.count_exact("staff"), 1);
  assert_eq!(snap.users.indexes().2.count_exact("db"), 0);
  assert_eq!(snap.users.indexes().2.count_exact("rust"), 1);
  assert_eq!(snap.users.indexes().2.count_exact("systems"), 1);
}

#[cfg(all(feature = "std", feature = "watch"))]
#[test]
fn sync_radex_watch_and_watch_set_fire_after_publish() {
  use core::time::Duration;

  use radex::WatchSet;

  let db = radex::sync::Radex::<TradingSchema>::default();
  let snap0 = db.read();
  let watched_pk = snap0.orders.get_watch(&1u64);
  assert!(watched_pk.value().is_none());

  let mut ws = WatchSet::new();
  ws.push(snap0.orders.watch_all());
  let _ = snap0
    .orders
    .indexes()
    .1
    .iter_prefix_watch("HYPE")
    .track_in(&mut ws);
  assert_eq!(ws.len(), 2);
  assert!(!WatchSet::from(snap0.orders.watch(&999u64)).block_wait_timeout(Duration::ZERO));

  let mut tx = db.write();
  tx.orders
    .insert(Order {
      id: 1,
      account_id: 42,
      symbol: "HYPE-USD",
    })
    .unwrap();
  tx.commit();

  // Notification fired after publish, so both single Watch and WatchSet resolve immediately.
  watched_pk.into_watch().block_wait();
  assert!(ws.block_wait_timeout(Duration::ZERO));
  assert_eq!(db.read().orders.get(&1u64).unwrap().symbol, "HYPE-USD");
}

#[cfg(feature = "derive")]
#[test]
fn derive_schema_and_table_index_work_end_to_end() {
  use radex::{Schema as DeriveSchema, TableIndex as DeriveTableIndex};

  #[derive(Clone, Default, DeriveTableIndex)]
  #[radex(row = UserRow, pk = UserId)]
  struct DerivedUserIndexes {
    email: UniqueIndex<UserRow, ByEmail>,
    role: SecondaryIndex<UserRow, ByRole>,
    tags: MultiIndex<UserRow, ByTag>,
  }

  #[derive(Clone, Default, DeriveSchema)]
  struct DerivedAppSchema {
    users: Table<UserRow, UserId, DerivedUserIndexes>,
  }

  let db = unsync::Radex::<DerivedAppSchema>::default();
  let mut tx = db.write();
  tx.users
    .insert(Arc::new(User {
      id: 10,
      email: "derived@example.com".into(),
      role: "owner".into(),
      tags: alloc::vec!["macro".into()],
    }))
    .unwrap();
  let snap = tx.commit();

  assert_eq!(
    snap
      .users
      .indexes()
      .email
      .get(&String::from("derived@example.com"))
      .unwrap()
      .id,
    10
  );
  assert_eq!(snap.users.indexes().tags.count_exact("macro"), 1);
}

#[cfg(feature = "derive")]
#[test]
fn derive_supports_custom_crate_path_and_txn_rename() {
  use radex as custom_radex;

  #[derive(Clone, Default, custom_radex::TableIndex)]
  #[radex(
    crate = "custom_radex",
    row = UserRow,
    pk = UserId,
    txn = RenamedUserIndexesTxn
  )]
  struct CustomUserIndexes {
    email: UniqueIndex<UserRow, ByEmail>,
  }

  #[derive(Clone, Default, custom_radex::Schema)]
  #[radex(crate = "custom_radex", txn = "RenamedAppSchemaTxn")]
  struct CustomAppSchema {
    users: Table<UserRow, UserId, CustomUserIndexes>,
  }

  // Verify the renamed transaction struct names match the associated `Txn` types.
  let _idx_txn: RenamedUserIndexesTxn = <CustomUserIndexes as custom_radex::TableIndex<
    UserRow,
    UserId,
  >>::begin(&CustomUserIndexes::default());
  let _schema_txn: RenamedAppSchemaTxn =
    <CustomAppSchema as custom_radex::Schema>::begin(&CustomAppSchema::default());

  let db = custom_radex::unsync::Radex::<CustomAppSchema>::default();
  let mut tx = db.write();
  tx.users
    .insert(Arc::new(User {
      id: 20,
      email: "custom@example.com".into(),
      role: "member".into(),
      tags: alloc::vec![],
    }))
    .unwrap();
  let snap = tx.commit();
  assert_eq!(
    snap
      .users
      .indexes()
      .email
      .get("custom@example.com")
      .unwrap()
      .id,
    20
  );
}

#[test]
fn query_key_blanket_borrow_and_custom_streaming_wrapper() {
  use alloc::{borrow::Cow, boxed::Box};
  use core::{borrow::Borrow, cmp::Ordering};

  use radex::{QueryKey, RadixKey};

  struct EmailNewtype(String);

  impl Borrow<str> for EmailNewtype {
    fn borrow(&self) -> &str {
      self.0.as_str()
    }
  }

  fn to_ascii_lower(c: char) -> char {
    c.to_ascii_lowercase()
  }

  struct AsciiLower<'a>(&'a str);

  impl RadixKey for AsciiLower<'_> {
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
      self.0.chars().map(to_ascii_lower as fn(char) -> char)
    }

    fn to_owned(c: char) -> char {
      c
    }

    fn compare(owned: &char, walked: char) -> Ordering {
      owned.cmp(&walked)
    }
  }

  impl QueryKey<str> for AsciiLower<'_> {
    type Key = Self;

    fn as_query_key(&self) -> &Self::Key {
      self
    }
  }

  let db = unsync::Radex::<UserSchema>::default();
  let mut tx = db.write();
  tx.users
    .insert(Arc::new(User {
      id: 1,
      email: "alice@example.com".into(),
      role: "admin".into(),
      tags: alloc::vec!["rust".into()],
    }))
    .unwrap();
  let snap = tx.commit();
  let email_idx = &snap.users.indexes().0;

  assert_eq!(email_idx.get("alice@example.com").unwrap().id, 1);
  assert_eq!(
    email_idx
      .get(&String::from("alice@example.com"))
      .unwrap()
      .id,
    1
  );
  assert_eq!(
    email_idx
      .get(&Cow::Borrowed("alice@example.com"))
      .unwrap()
      .id,
    1
  );
  assert_eq!(
    email_idx
      .get(&Box::<str>::from("alice@example.com"))
      .unwrap()
      .id,
    1
  );
  assert_eq!(
    email_idx
      .get(&Arc::<str>::from("alice@example.com"))
      .unwrap()
      .id,
    1
  );
  assert_eq!(
    email_idx
      .get(&EmailNewtype(String::from("alice@example.com")))
      .unwrap()
      .id,
    1
  );
  assert_eq!(
    email_idx.get(&AsciiLower("ALICE@EXAMPLE.COM")).unwrap().id,
    1
  );
}

#[cfg(feature = "derive")]
#[test]
fn derive_visibility_skip_cfg_and_nested_schema() {
  mod encapsulated {
    use alloc::sync::Arc;
    use core::marker::PhantomData;

    use radex::{InsertError, Schema, Table, TableIndex, UniqueIndex};

    use super::{ByEmail, User, UserId, UserRow};

    #[derive(Clone, Default, TableIndex)]
    #[radex(row = UserRow, pk = UserId, txn(fields = "private"))]
    pub(super) struct GuardedUserIndexes {
      pub(super) email: UniqueIndex<UserRow, ByEmail>,
      #[radex(skip)]
      _marker: PhantomData<u8>,
    }

    #[derive(Clone, Default, Schema)]
    #[radex(txn(fields = "private"))]
    pub(super) struct SubSchema {
      pub(super) users: Table<UserRow, UserId, GuardedUserIndexes>,
      #[cfg(any())]
      pub(super) disabled_table: Table<UserRow, UserId, GuardedUserIndexes>,
    }

    impl SubSchemaTxn {
      pub(super) fn insert_user(
        &mut self,
        user: UserRow,
      ) -> Result<Option<UserRow>, InsertError<UserRow>> {
        self.users.insert(user)
      }
    }

    #[derive(Clone, Default, Schema)]
    #[radex(txn(name = GuardedRootTxn, vis = "pub(super)", fields = "private"))]
    pub(super) struct RootSchema {
      pub(super) sub: SubSchema,
      #[radex(skip)]
      pub(super) revision: u64,
      #[radex(vis = "pub(super)", skip)]
      pub(super) label: &'static str,
    }

    impl GuardedRootTxn {
      pub(super) fn register(&mut self, id: u64, email: &str) -> Result<(), InsertError<UserRow>> {
        self.sub.insert_user(Arc::new(User {
          id,
          email: email.into(),
          role: "member".into(),
          tags: alloc::vec![],
        }))?;
        self.revision += 1;
        Ok(())
      }
    }
  }

  let db = unsync::Radex::<encapsulated::RootSchema>::default();
  {
    let mut tx = db.write();
    tx.register(1, "guarded@example.com").unwrap();
    // Explicitly opt-in `#[radex(vis = "pub(super)")]` field is accessible outside the module.
    tx.label = "v1";
    tx.commit();
  }

  let snap = db.snapshot();
  assert_eq!(snap.revision, 1);
  assert_eq!(snap.label, "v1");
  assert_eq!(
    snap
      .sub
      .users
      .indexes()
      .email
      .get("guarded@example.com")
      .unwrap()
      .id,
    1
  );
}

#[cfg(feature = "derive")]
#[test]
fn derive_generic_schema_and_index_with_bound() {
  #[derive(Clone, Default, radex::TableIndex)]
  #[radex(
    row = UserRow,
    pk = UserId,
    txn(name = GenericIndexesTxn, fields = "private"),
    bound = "I: radex::TableIndex<UserRow, UserId>"
  )]
  struct GenericIndexes<I> {
    primary_sec: I,
  }

  #[derive(Clone, Default, radex::Schema)]
  #[radex(
    txn(name = GenericAppTxn, fields = "private"),
    bound = "I: radex::TableIndex<UserRow, UserId> + Clone"
  )]
  struct GenericApp<I> {
    users: Table<UserRow, UserId, GenericIndexes<I>>,
  }

  impl<I> GenericAppTxn<I>
  where
    I: radex::TableIndex<UserRow, UserId> + Clone,
  {
    fn add(&mut self, user: UserRow) -> Result<Option<UserRow>, radex::InsertError<UserRow>> {
      self.users.insert(user)
    }
  }

  let db = unsync::Radex::<GenericApp<UniqueIndex<UserRow, ByEmail>>>::default();
  let mut tx = db.write();
  tx.add(Arc::new(User {
    id: 42,
    email: "generic@example.com".into(),
    role: "admin".into(),
    tags: alloc::vec![],
  }))
  .unwrap();
  let snap = tx.commit();
  assert_eq!(
    snap
      .users
      .indexes()
      .primary_sec
      .get("generic@example.com")
      .unwrap()
      .id,
    42
  );
}
