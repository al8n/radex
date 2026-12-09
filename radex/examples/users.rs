//! End-to-end runnable example illustrating a typed `User` table (stored via `Arc<User>`) with
//! unique, secondary, and multi-value indexes on [`radex::sync::Radex`].
//!
//! ```sh
//! cargo run -p radex --example users
//! ```

use std::sync::Arc;

use radex::{
  CheapClone, Error, InsertError, KeyExtractor, MultiIndex, MultiIndexTxn, MultiKeyExtractor,
  PrimaryKey, Schema, SecondaryIndex, SecondaryIndexTxn, Table, TableIndex, TableTxn, UniqueIndex,
  UniqueIndexTxn, sync::Radex,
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

/// Named secondary index bundle for `UserRow` (can also be derived via `#[derive(TableIndex)]`).
#[derive(Clone, Default)]
struct UserIndexes {
  email: UniqueIndex<UserRow, ByEmail>,
  role: SecondaryIndex<UserRow, ByRole>,
  tags: MultiIndex<UserRow, ByTag>,
}

impl CheapClone for UserIndexes {}

struct UserIndexesTxn {
  email: UniqueIndexTxn<UserRow, ByEmail>,
  role: SecondaryIndexTxn<UserRow, ByRole>,
  tags: MultiIndexTxn<UserRow, ByTag>,
}

impl TableIndex<UserRow, UserId> for UserIndexes {
  type Txn = UserIndexesTxn;

  fn begin(&self) -> Self::Txn {
    UserIndexesTxn {
      email: <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::begin(&self.email),
      role: <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::begin(&self.role),
      tags: <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::begin(&self.tags),
    }
  }

  fn validate_insert(txn: &Self::Txn, pk: &u64, row: &UserRow) -> Result<(), Error> {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::validate_insert(
      &txn.email, pk, row,
    )?;
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::validate_insert(
      &txn.role, pk, row,
    )?;
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::validate_insert(
      &txn.tags, pk, row,
    )?;
    Ok(())
  }

  fn validate_update(txn: &Self::Txn, pk: &u64, old: &UserRow, new: &UserRow) -> Result<(), Error> {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::validate_update(
      &txn.email, pk, old, new,
    )?;
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::validate_update(
      &txn.role, pk, old, new,
    )?;
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::validate_update(
      &txn.tags, pk, old, new,
    )?;
    Ok(())
  }

  fn apply_insert(txn: &mut Self::Txn, pk: &u64, row: &UserRow) {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::apply_insert(
      &mut txn.email,
      pk,
      row,
    );
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::apply_insert(
      &mut txn.role,
      pk,
      row,
    );
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::apply_insert(
      &mut txn.tags,
      pk,
      row,
    );
  }

  fn apply_update(txn: &mut Self::Txn, pk: &u64, old: &UserRow, new: &UserRow) {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::apply_update(
      &mut txn.email,
      pk,
      old,
      new,
    );
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::apply_update(
      &mut txn.role,
      pk,
      old,
      new,
    );
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::apply_update(
      &mut txn.tags,
      pk,
      old,
      new,
    );
  }

  fn remove(txn: &mut Self::Txn, pk: &u64, old: &UserRow) {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::remove(&mut txn.email, pk, old);
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::remove(
      &mut txn.role,
      pk,
      old,
    );
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::remove(&mut txn.tags, pk, old);
  }

  fn commit(txn: Self::Txn) -> Self {
    Self {
      email: <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::commit(txn.email),
      role: <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::commit(txn.role),
      tags: <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::commit(txn.tags),
    }
  }

  #[cfg(feature = "watch")]
  fn notify_changes_since(&self, old: &Self) {
    <UniqueIndex<UserRow, ByEmail> as TableIndex<UserRow, UserId>>::notify_changes_since(
      &self.email,
      &old.email,
    );
    <SecondaryIndex<UserRow, ByRole> as TableIndex<UserRow, UserId>>::notify_changes_since(
      &self.role, &old.role,
    );
    <MultiIndex<UserRow, ByTag> as TableIndex<UserRow, UserId>>::notify_changes_since(
      &self.tags, &old.tags,
    );
  }
}

/// Multi-table database schema (can also be derived via `#[derive(Schema)]`).
#[derive(Clone, Default)]
struct AppSchema {
  users: Table<UserRow, UserId, UserIndexes>,
}

struct AppSchemaTxn {
  users: TableTxn<UserRow, UserId, UserIndexes>,
}

impl Schema for AppSchema {
  type Txn = AppSchemaTxn;

  fn begin(&self) -> Self::Txn {
    AppSchemaTxn {
      users: self.users.txn(),
    }
  }

  fn commit(txn: Self::Txn) -> Self {
    Self {
      users: txn.users.commit(),
    }
  }

  #[cfg(feature = "watch")]
  fn notify_changes_since(&self, old: &Self) {
    self.users.notify_changes_since(&old.users);
  }
}

fn main() -> Result<(), InsertError<UserRow>> {
  let db = Radex::<AppSchema>::default();

  // Wait-free O(1) point-in-time snapshot before any writes.
  let before = db.read();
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
    assert_eq!(
      err.kind(),
      &Error::UniqueViolation {
        index: "users.email"
      }
    );
    assert_eq!(err.into_row().id, 3);

    tx.commit();
  }

  // The earlier snapshot stays completely isolated (MVCC).
  assert!(before.users.is_empty());

  // New wait-free snapshot observes the committed state with full compile-time typing.
  let snap = db.read();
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
