//! End-to-end runnable example illustrating a typed `User` table (stored via `Arc<User>`) with
//! unique, secondary, and multi-value indexes derived via `#[derive(TableIndex)]` and
//! `#[derive(Schema)]` on [`radex::sync::Radex`].
//!
//! ```sh
//! cargo run -p radex --features derive --example users
//! ```

use std::sync::Arc;

use radex::{
  CheapClone, Error, InsertError, KeyExtractor, MultiIndex, MultiKeyExtractor, PrimaryKey, Schema,
  SecondaryIndex, Table, TableIndex, UniqueIndex, sync::Radex,
};

/// Domain row for a heap-heavy record.
///
/// Stored as `Arc<User>` in the table (`Arc<T>` implements [`CheapClone`]), so `User` itself does
/// not need `Clone`. Small `Copy` rows (e.g. `Order { id: u64, price: u64 }`) can be stored
/// directly in `Table<Order, ...>` with zero `Arc` allocation.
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

/// Named secondary index bundle for `UserRow`.
#[derive(Clone, Default, TableIndex)]
#[radex(row = UserRow, pk = UserId)]
struct UserIndexes {
  email: UniqueIndex<UserRow, ByEmail>,
  role: SecondaryIndex<UserRow, ByRole>,
  tags: MultiIndex<UserRow, ByTag>,
}

impl CheapClone for UserIndexes {}

/// Multi-table database schema.
#[derive(Clone, Default, Schema)]
struct AppSchema {
  users: Table<UserRow, UserId, UserIndexes>,
}

fn main() -> Result<(), InsertError<UserRow>> {
  let db = Radex::<AppSchema>::default();

  // Owned O(1) point-in-time snapshot held across a subsequent write transaction.
  let before = db.snapshot();
  assert!(before.users.is_empty());

  // Serialized atomic write transaction (dropping without `commit()` aborts cleanly).
  {
    let mut tx = db.write();
    tx.users.insert(Arc::new(User {
      id: 1,
      email: "alice@example.com".into(),
      role: "admin".into(),
      tags: vec!["rust".into(), "systems".into()],
    }))?;
    tx.users.insert(Arc::new(User {
      id: 2,
      email: "bob@example.com".into(),
      role: "admin".into(),
      tags: vec!["rust-async".into(), "networking".into()],
    }))?;

    // Duplicate email fails atomically and returns ownership of the rejected row.
    let err = tx
      .users
      .insert(Arc::new(User {
        id: 3,
        email: "alice@example.com".into(),
        role: "member".into(),
        tags: vec![],
      }))
      .unwrap_err();
    assert_eq!(err.kind(), Error::unique_violation("users.email"));
    assert_eq!(err.into_row().id, 3);

    tx.commit();
  }

  // The earlier snapshot stays completely isolated (MVCC).
  assert!(before.users.is_empty());

  // Per-thread reader observes the committed state without taking any lock when quiet.
  let mut reader = db.reader();
  let snap = reader.read();
  let alice = snap.users.get(&1u64).unwrap();
  let email = String::from("alice@example.com");
  let by_email = snap.users.indexes().email.get(&email).unwrap();
  let admin_count = snap.users.indexes().role.count_exact("admin");
  let admins: Vec<&UserRow> = snap.users.indexes().role.iter_exact("admin").collect();
  let rust_devs: Vec<&UserRow> = snap.users.indexes().tags.iter_prefix("rust").collect();

  assert_eq!(alice.id, by_email.id);
  assert_eq!(admin_count, 2);
  assert_eq!(admins.len(), 2);
  assert_eq!(rust_devs.len(), 2);

  println!(
    "alice={}, admin_count={admin_count}, rust_devs={}",
    alice.email,
    rust_devs.len(),
  );

  Ok(())
}
