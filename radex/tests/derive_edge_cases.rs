#![cfg(feature = "derive")]

extern crate alloc;

use alloc::{rc::Rc, string::String};
use core::marker::PhantomData;

use radex::{
  CheapClone, Error, KeyExtractor, PrimaryKey, Schema, SecondaryIndex, Table, TableIndex,
  UniqueIndex, unsync,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Row {
  id: u64,
  code: &'static str,
  group: &'static str,
}
impl CheapClone for Row {}

struct RowId;
impl PrimaryKey<Row> for RowId {
  type Key = u64;
  type Ref<'a> = &'a u64;
  fn extract(row: &Row) -> Self::Ref<'_> {
    &row.id
  }
}

struct RowCode;
impl KeyExtractor<Row> for RowCode {
  const NAME: &'static str = "rows.code";
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &Row) -> Option<Self::Ref<'_>> {
    (!row.code.is_empty()).then_some(row.code)
  }
}

struct RowGroup;
impl KeyExtractor<Row> for RowGroup {
  const NAME: &'static str = "rows.group";
  type Key = str;
  type Ref<'a> = &'a str;
  fn extract(row: &Row) -> Option<Self::Ref<'_>> {
    (!row.group.is_empty()).then_some(row.group)
  }
}

#[test]
fn derive_custom_crate_unquoted_and_quoted_and_txn_rename() {
  use radex as aliased;

  #[derive(Clone, Default, aliased::TableIndex)]
  #[radex(crate = aliased, row = Row, pk = RowId, txn(name = "UnquotedCrateIdxTxn"))]
  struct UnquotedCrateIdx {
    code: aliased::UniqueIndex<Row, RowCode>,
  }

  #[derive(Clone, Default, aliased::Schema)]
  #[radex(crate = "aliased", txn(name = UnquotedCrateSchemaTxn))]
  struct UnquotedCrateSchema {
    rows: aliased::Table<Row, RowId, UnquotedCrateIdx>,
  }

  let _i: UnquotedCrateIdxTxn =
    <UnquotedCrateIdx as aliased::TableIndex<Row, RowId>>::begin(&UnquotedCrateIdx::default());
  let _s: UnquotedCrateSchemaTxn =
    <UnquotedCrateSchema as aliased::Schema>::begin(&UnquotedCrateSchema::default());

  let db = aliased::unsync::Radex::<UnquotedCrateSchema>::default();
  let mut tx = db.write();
  tx.rows
    .insert(Row {
      id: 1,
      code: "c1",
      group: "g1",
    })
    .unwrap();
  let snap = tx.commit();
  assert_eq!(snap.rows.indexes().code.get("c1").unwrap().id, 1);

  // Verify clean-table pre-validation runs through derived TableIndex without dirtying the table!
  let mut tx2 = db.write();
  assert!(!tx2.rows.is_dirty());
  let err = tx2
    .rows
    .insert(Row {
      id: 2,
      code: "c1",
      group: "g1",
    })
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("rows.code"));
  assert!(!tx2.rows.is_dirty());
}

#[test]
fn derive_visibility_forms_empty_cfg_disabled_deprecated_and_raw_or_colliding_fields() {
  mod inner {
    use super::{Row, RowCode, RowGroup, RowId};
    use radex::{Schema, SecondaryIndex, Table, TableIndex, UniqueIndex};

    // Unquoted visibility forms: pub(super), private, empty string "".
    #[derive(Clone, Default, TableIndex)]
    #[radex(row = Row, pk = RowId, txn(name = VisIdxTxn, vis = pub(super), fields = private))]
    pub(super) struct VisIdx {
      #[radex(vis = pub(super))]
      pub(super) code: UniqueIndex<Row, RowCode>,
      pub(super) group: SecondaryIndex<Row, RowGroup>,
    }

    #[derive(Clone, Default, Schema)]
    #[radex(txn(name = VisSchemaTxn, vis = "pub(super)", fields = ""))]
    pub(super) struct VisSchema {
      #[radex(vis = "pub(super)")]
      pub(super) rows: Table<Row, RowId, VisIdx>,
    }

    // Empty schema & empty TableIndex structs (and all-cfg-disabled structs).
    #[derive(Clone, Default, TableIndex)]
    #[radex(row = Row, pk = RowId)]
    pub(super) struct EmptyIdx {}

    #[derive(Clone, Default, Schema)]
    pub(super) struct EmptySchema {}

    #[derive(Clone, Default, TableIndex)]
    #[radex(row = Row, pk = RowId)]
    pub(super) struct DisabledIdx {
      #[cfg(any())]
      pub(super) off: UniqueIndex<Row, RowCode>,
    }

    #[derive(Clone, Default, Schema)]
    pub(super) struct DisabledSchema {
      #[cfg(any())]
      pub(super) off: Table<Row, RowId, DisabledIdx>,
    }

    // Raw identifier & method-parameter-colliding field names (txn, old, pk, row, new, r#type).
    #[derive(Clone, Default, TableIndex)]
    #[radex(row = Row, pk = RowId)]
    pub(super) struct CollidingIdx {
      pub(super) txn: UniqueIndex<Row, RowCode>,
      pub(super) old: SecondaryIndex<Row, RowGroup>,
      #[radex(skip)]
      pub(super) pk: u8,
      #[radex(skip)]
      pub(super) row: u8,
      #[radex(skip)]
      pub(super) new: u8,
      #[radex(skip)]
      pub(super) r#type: u8,
    }

    #[derive(Clone, Default, Schema)]
    pub(super) struct CollidingSchema {
      pub(super) txn: Table<Row, RowId, CollidingIdx>,
      #[radex(skip)]
      pub(super) old: u32,
      #[radex(skip)]
      pub(super) r#type: u32,
    }

    // Deprecated schema & index structs under deny(deprecated).
    #[deny(deprecated)]
    pub(super) mod deprecated_check {
      use super::{Row, RowCode, RowId};
      use radex::{Schema, Table, TableIndex, UniqueIndex};

      #[deprecated(note = "legacy index")]
      #[derive(Clone, Default, TableIndex)]
      #[radex(row = Row, pk = RowId)]
      pub struct LegacyIdx {
        pub code: UniqueIndex<Row, RowCode>,
      }

      #[deprecated(note = "legacy schema")]
      #[derive(Clone, Default, Schema)]
      pub struct LegacySchema {
        #[allow(deprecated)]
        pub rows: Table<Row, RowId, LegacyIdx>,
      }
    }
  }

  let db = unsync::Radex::<inner::VisSchema>::default();
  let mut tx = db.write();
  tx.rows
    .insert(Row {
      id: 1,
      code: "c1",
      group: "g1",
    })
    .unwrap();
  let snap = tx.commit();
  assert_eq!(snap.rows.indexes().code.get("c1").unwrap().id, 1);
  assert_eq!(snap.rows.indexes().group.count_exact("g1"), 1);

  let _empty_db = unsync::Radex::<inner::EmptySchema>::default()
    .write()
    .commit();
  let _disabled_db = unsync::Radex::<inner::DisabledSchema>::default()
    .write()
    .commit();
  let _empty_tbl = Table::<Row, RowId, inner::EmptyIdx>::new();
  let _disabled_tbl = Table::<Row, RowId, inner::DisabledIdx>::new();
  #[allow(deprecated)]
  let _legacy_db = unsync::Radex::<inner::deprecated_check::LegacySchema>::default()
    .write()
    .commit();

  let cdb = unsync::Radex::<inner::CollidingSchema>::default();
  let mut ctx = cdb.write();
  ctx
    .txn
    .insert(Row {
      id: 7,
      code: "col",
      group: "grp",
    })
    .unwrap();
  ctx.old = 11;
  ctx.r#type = 22;
  let csnap = ctx.commit();
  assert_eq!(csnap.txn.indexes().txn.get("col").unwrap().id, 7);
  assert_eq!(csnap.txn.indexes().old.count_exact("grp"), 1);
  assert_eq!(csnap.txn.indexes().pk, 0);
  assert_eq!(csnap.txn.indexes().row, 0);
  assert_eq!(csnap.txn.indexes().new, 0);
  assert_eq!(csnap.txn.indexes().r#type, 0);
  assert_eq!(csnap.old, 11);
  assert_eq!(csnap.r#type, 22);
}

#[test]
fn derive_generics_lifetimes_default_params_and_repeatable_bounds() {
  #[derive(Clone, Default, TableIndex)]
  #[radex(
    row = Row,
    pk = RowId,
    bound = "I: radex::TableIndex<Row, RowId>",
    bound = "T: Clone"
  )]
  struct GenericWithLifetime<'a, T, I = UniqueIndex<Row, RowCode>> {
    idx: I,
    #[radex(skip)]
    tag: T,
    #[radex(skip)]
    _lt: PhantomData<&'a ()>,
  }

  #[derive(Clone, Default, Schema)]
  #[radex(bound = "I: radex::TableIndex<Row, RowId> + Clone", bound = "T: Clone")]
  struct GenericSchema<'a, T, I = UniqueIndex<Row, RowCode>> {
    rows: Table<Row, RowId, GenericWithLifetime<'a, T, I>>,
    #[radex(skip)]
    meta: T,
  }

  let db = unsync::Radex::<GenericSchema<'_, u32>>::default();
  let mut tx = db.write();
  tx.rows
    .insert(Row {
      id: 5,
      code: "gen",
      group: "g",
    })
    .unwrap();
  tx.meta = 99;
  let snap = tx.commit();
  assert_eq!(snap.meta, 99);
  assert_eq!(snap.rows.indexes().tag, 0);
  assert_eq!(snap.rows.indexes().idx.get("gen").unwrap().id, 5);
}

#[test]
fn derive_with_unsync_rc_tables_and_indexes() {
  #[derive(Debug)]
  struct Note {
    id: u64,
    slug: String,
    topic: String,
  }
  type NoteRow = Rc<Note>;

  struct NoteId;
  impl PrimaryKey<NoteRow> for NoteId {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &NoteRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct NoteSlug;
  impl KeyExtractor<NoteRow> for NoteSlug {
    const NAME: &'static str = "notes.slug";
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &NoteRow) -> Option<Self::Ref<'_>> {
      (!row.slug.is_empty()).then_some(row.slug.as_str())
    }
  }

  struct NoteTopic;
  impl KeyExtractor<NoteRow> for NoteTopic {
    const NAME: &'static str = "notes.topic";
    type Key = str;
    type Ref<'a> = &'a str;
    fn extract(row: &NoteRow) -> Option<Self::Ref<'_>> {
      (!row.topic.is_empty()).then_some(row.topic.as_str())
    }
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = NoteRow, pk = NoteId)]
  struct UnsyncNoteIndexes {
    slug: unsync::UniqueIndex<NoteRow, NoteSlug>,
    topic: unsync::SecondaryIndex<NoteRow, NoteTopic>,
  }

  #[derive(Clone, Default, Schema)]
  struct UnsyncNoteSchema {
    notes: unsync::Table<NoteRow, NoteId, UnsyncNoteIndexes>,
  }

  let db = unsync::Radex::<UnsyncNoteSchema>::default();
  {
    let mut tx = db.write();
    tx.notes
      .insert(Rc::new(Note {
        id: 1,
        slug: "hello".into(),
        topic: "rust".into(),
      }))
      .unwrap();
    tx.commit();
  }
  let snap = db.snapshot();
  assert_eq!(snap.notes.indexes().slug.get("hello").unwrap().id, 1);
  assert_eq!(snap.notes.indexes().topic.count_exact("rust"), 1);

  // Clean-table pre-validation via derived TableIndex on unsync::Table.
  let mut tx = db.write();
  assert!(!tx.notes.is_dirty());
  let err = tx
    .notes
    .insert(Rc::new(Note {
      id: 2,
      slug: "hello".into(),
      topic: "rust".into(),
    }))
    .unwrap_err();
  assert_eq!(err.kind(), Error::unique_violation("notes.slug"));
  assert!(!tx.notes.is_dirty());
}

#[test]
fn derive_hygiene_under_shadowed_names() {
  mod shadowed_scope {
    #![allow(dead_code, non_camel_case_types, unused_imports)]

    // Shadow every prelude, std, core, and radex name in the local module scope.
    mod core {}
    mod radex {}
    type Result<T> = T;
    struct Ok;
    struct Err;
    struct Option;
    trait Clone {}
    trait Schema {}
    trait SchemaTable {}
    trait TableIndex {}
    trait PrimaryKey {}
    trait RadixKey {}
    trait CheapClone {}
    struct Error;

    use super::{Row, RowCode, RowGroup, RowId};

    #[derive(::core::clone::Clone, ::core::default::Default, ::radex::TableIndex)]
    #[radex(row = Row, pk = RowId)]
    pub struct HygienicIndexes {
      pub code: ::radex::UniqueIndex<Row, RowCode>,
      pub group: ::radex::SecondaryIndex<Row, RowGroup>,
      #[radex(skip)]
      pub rev: u64,
    }

    #[derive(::core::clone::Clone, ::core::default::Default, ::radex::Schema)]
    pub struct HygienicSchema {
      pub rows: ::radex::Table<Row, RowId, HygienicIndexes>,
      #[radex(skip)]
      pub version: u64,
    }
  }

  let db = unsync::Radex::<shadowed_scope::HygienicSchema>::default();
  {
    let mut tx = db.write();
    tx.rows
      .insert(Row {
        id: 1,
        code: "hyg",
        group: "ok",
      })
      .unwrap();
    tx.version = 3;
    tx.commit();
  }
  let snap = db.snapshot();
  assert_eq!(snap.version, 3);
  assert_eq!(snap.rows.indexes().rev, 0);
  assert_eq!(snap.rows.indexes().code.get("hyg").unwrap().id, 1);
  assert_eq!(snap.rows.indexes().group.count_exact("ok"), 1);
}

#[test]
fn derive_table_index_propagates_supports_clean_validation() {
  use core::cell::Cell;

  // Custom index opting out of direct clean validation (default `SUPPORTS_CLEAN_VALIDATION = false`).
  #[derive(Clone, Default)]
  struct CountingCustomIdx {
    begins: Rc<Cell<usize>>,
    seen_inserts: Rc<Cell<usize>>,
  }

  struct CountingCustomIdxTxn {
    begins: Rc<Cell<usize>>,
    seen_inserts: Rc<Cell<usize>>,
    staged: usize,
  }

  impl TableIndex<Row, RowId> for CountingCustomIdx {
    type Txn = CountingCustomIdxTxn;

    fn begin(&self) -> Self::Txn {
      self.begins.set(self.begins.get() + 1);
      CountingCustomIdxTxn {
        begins: Rc::clone(&self.begins),
        seen_inserts: Rc::clone(&self.seen_inserts),
        staged: 0,
      }
    }

    fn validate_insert(_txn: &Self::Txn, _pk: &[u8], row: &Row) -> Result<(), Error> {
      if row.code == "bad" {
        return Err(Error::missing_key("custom.code"));
      }
      Ok(())
    }

    fn validate_update(_txn: &Self::Txn, _pk: &[u8], _old: &Row, row: &Row) -> Result<(), Error> {
      if row.code == "bad" {
        return Err(Error::missing_key("custom.code"));
      }
      Ok(())
    }

    fn apply_insert(txn: &mut Self::Txn, _pk: &[u8], _row: &Row) {
      txn.staged += 1;
    }

    fn apply_update(txn: &mut Self::Txn, _pk: &[u8], _old: &Row, _new: &Row) {
      txn.staged += 1;
    }

    fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &Row) {}

    fn commit(txn: &mut Self::Txn) -> Self {
      txn
        .seen_inserts
        .set(txn.seen_inserts.get() + core::mem::take(&mut txn.staged));
      Self {
        begins: Rc::clone(&txn.begins),
        seen_inserts: Rc::clone(&txn.seen_inserts),
      }
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct AllBuiltinIdx {
    code: UniqueIndex<Row, RowCode>,
    group: SecondaryIndex<Row, RowGroup>,
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct MixedCustomIdx {
    code: UniqueIndex<Row, RowCode>,
    custom: CountingCustomIdx,
  }

  const { assert!(<AllBuiltinIdx as TableIndex<Row, RowId>>::SUPPORTS_CLEAN_VALIDATION) };
  const { assert!(!<MixedCustomIdx as TableIndex<Row, RowId>>::SUPPORTS_CLEAN_VALIDATION) };

  let begins = Rc::new(Cell::new(0));
  let seen = Rc::new(Cell::new(0));
  let table = Table::<Row, RowId, MixedCustomIdx>::with_indexes(MixedCustomIdx {
    code: UniqueIndex::new(),
    custom: CountingCustomIdx {
      begins: Rc::clone(&begins),
      seen_inserts: Rc::clone(&seen),
    },
  });

  // Failed insert on clean table opens candidate txn once and drops it keeping table clean.
  let mut tx = table.txn();
  let err = tx
    .insert(Row {
      id: 1,
      code: "bad",
      group: "g",
    })
    .unwrap_err();
  assert_eq!(err.kind(), Error::missing_key("custom.code"));
  assert!(!tx.is_dirty());
  assert_eq!(begins.get(), 1);

  // Successful insert on clean table opens candidate txn ONCE and promotes that same txn.
  tx.insert(Row {
    id: 2,
    code: "ok",
    group: "g",
  })
  .unwrap();
  assert!(tx.is_dirty());
  assert_eq!(begins.get(), 2);
  let committed = tx.commit();
  assert_eq!(seen.get(), 1);
  assert_eq!(committed.indexes().code.get("ok").unwrap().id, 2);
}

#[test]
fn derive_works_under_forbid_deprecated_and_forwards_owned_pk_bulk_delete() {
  #[forbid(deprecated)]
  mod forbid_deprecated_check {
    use super::{Row, RowCode, RowGroup, RowId};
    use radex::{Schema, SecondaryIndex, Table, TableIndex, UniqueIndex};

    #[derive(Clone, Default, TableIndex)]
    #[radex(row = Row, pk = RowId)]
    pub struct CleanIdx {
      pub code: UniqueIndex<Row, RowCode>,
      pub group: SecondaryIndex<Row, RowGroup>,
    }

    #[derive(Clone, Default, Schema)]
    pub struct CleanSchema {
      pub rows: Table<Row, RowId, CleanIdx>,
    }
  }

  let db = unsync::Radex::<forbid_deprecated_check::CleanSchema>::default();
  {
    let mut tx = db.write();
    tx.rows
      .insert(Row {
        id: 1,
        code: "c1",
        group: "g1",
      })
      .unwrap();
    tx.commit();
  }
  assert_eq!(db.snapshot().rows.indexes().code.get("c1").unwrap().id, 1);

  // Verify derived TableIndex forwards owned primary keys for RefMut PK extractors.
  use core::{
    cell::{RefCell, RefMut},
    ops::Deref,
  };

  #[derive(Debug)]
  struct GuardRow {
    id: RefCell<u64>,
    group: RefCell<&'static str>,
  }
  type GuardRowRc = Rc<GuardRow>;

  struct GuardU64<'a>(RefMut<'a, u64>);
  impl Deref for GuardU64<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
      &self.0
    }
  }
  struct GuardStr<'a>(RefMut<'a, &'static str>);
  impl Deref for GuardStr<'_> {
    type Target = str;
    fn deref(&self) -> &str {
      &self.0
    }
  }

  struct GuardPk;
  impl PrimaryKey<GuardRowRc> for GuardPk {
    type Key = u64;
    type Ref<'a> = GuardU64<'a>;
    fn extract(row: &GuardRowRc) -> Self::Ref<'_> {
      GuardU64(row.id.borrow_mut())
    }
  }
  struct GuardGroup;
  impl KeyExtractor<GuardRowRc> for GuardGroup {
    const NAME: &'static str = "guard.group";
    type Key = str;
    type Ref<'a> = GuardStr<'a>;
    fn extract(row: &GuardRowRc) -> Option<Self::Ref<'_>> {
      Some(GuardStr(row.group.borrow_mut()))
    }
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = GuardRowRc, pk = GuardPk)]
  struct DerivedGuardIdx {
    group: SecondaryIndex<GuardRowRc, GuardGroup>,
  }

  let tbl = Table::<GuardRowRc, GuardPk, DerivedGuardIdx>::new();
  let mut tx = tbl.txn();
  let r1 = Rc::new(GuardRow {
    id: RefCell::new(1),
    group: RefCell::new("g"),
  });
  tx.insert(Rc::clone(&r1)).unwrap();
  tx.insert(Rc::clone(&r1)).unwrap();
  assert_eq!(tx.clear(), 1);
  let snap = tx.commit();
  assert!(snap.is_empty());
  assert!(snap.indexes().group.is_empty());
}

#[test]
fn derive_table_index_propagates_needs_per_row_remove_and_validate_owned() {
  use core::{
    cell::{RefCell, RefMut},
    ops::Deref,
  };

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct SkipOnlyIdx {
    #[radex(skip)]
    meta: u64,
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct UnitWrappedIdx {
    empty: (),
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct ActiveIdx {
    code: UniqueIndex<Row, RowCode>,
  }

  const { assert!(!<SkipOnlyIdx as TableIndex<Row, RowId>>::NEEDS_PER_ROW_REMOVE) };
  const { assert!(!<UnitWrappedIdx as TableIndex<Row, RowId>>::NEEDS_PER_ROW_REMOVE) };
  const { assert!(<ActiveIdx as TableIndex<Row, RowId>>::NEEDS_PER_ROW_REMOVE) };

  // Exercise each derived index set at runtime so no fields/generated txn structs are unused.
  let skip_table = Table::<Row, RowId, SkipOnlyIdx>::new();
  let mut stx = skip_table.txn();
  stx
    .insert(Row {
      id: 1,
      code: "a",
      group: "g",
    })
    .unwrap();
  assert_eq!(stx.clear(), 1);
  let ssnap = stx.commit();
  assert_eq!(ssnap.indexes().meta, 0);

  let unit_table = Table::<Row, RowId, UnitWrappedIdx>::new();
  let mut utx = unit_table.txn();
  utx
    .insert(Row {
      id: 1,
      code: "a",
      group: "g",
    })
    .unwrap();
  assert_eq!(utx.remove_prefix(&1u64), 1);
  let usnap = utx.commit();
  let () = usnap.indexes().empty;

  let active_table = Table::<Row, RowId, ActiveIdx>::new();
  let mut atx = active_table.txn();
  atx
    .insert(Row {
      id: 1,
      code: "a",
      group: "g",
    })
    .unwrap();
  let asnap = atx.commit();
  assert_eq!(asnap.indexes().code.get("a").unwrap().id, 1);

  // Derived TableIndex forwards owned primary keys to both built-in and custom fields so PK and
  // index hooks sharing a RefCell never overlap on Phase 1 validation or Phase 2 mutation.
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

  struct SharedPk;
  impl PrimaryKey<SharedCellRow> for SharedPk {
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &SharedCellRow) -> Self::Ref<'_> {
      RefMutU64(RefMut::map(row.0.borrow_mut(), |t| &mut t.0))
    }
  }

  struct SharedCode;
  impl KeyExtractor<SharedCellRow> for SharedCode {
    const NAME: &'static str = "shared.code";
    type Key = u64;
    type Ref<'a> = RefMutU64<'a>;
    fn extract(row: &SharedCellRow) -> Option<Self::Ref<'_>> {
      Some(RefMutU64(RefMut::map(row.0.borrow_mut(), |t| &mut t.1)))
    }
  }

  #[derive(Clone, Default)]
  struct SharedCustomIdx;

  impl TableIndex<SharedCellRow, SharedPk> for SharedCustomIdx {
    type Txn = ();

    fn begin(&self) -> Self::Txn {}

    fn validate_insert(_txn: &Self::Txn, pk: &[u8], row: &SharedCellRow) -> Result<(), Error> {
      assert_eq!(pk, row.0.borrow_mut().0.to_be_bytes().as_slice());
      Ok(())
    }

    fn validate_update(
      _txn: &Self::Txn,
      pk: &[u8],
      old: &SharedCellRow,
      new: &SharedCellRow,
    ) -> Result<(), Error> {
      assert_eq!(pk, old.0.borrow_mut().0.to_be_bytes().as_slice());
      assert_eq!(pk, new.0.borrow_mut().0.to_be_bytes().as_slice());
      Ok(())
    }

    fn apply_insert(_txn: &mut Self::Txn, pk: &[u8], row: &SharedCellRow) {
      assert_eq!(pk, row.0.borrow_mut().0.to_be_bytes().as_slice());
    }

    fn apply_update(_txn: &mut Self::Txn, pk: &[u8], old: &SharedCellRow, new: &SharedCellRow) {
      assert_eq!(pk, old.0.borrow_mut().0.to_be_bytes().as_slice());
      assert_eq!(pk, new.0.borrow_mut().0.to_be_bytes().as_slice());
    }

    fn remove(_txn: &mut Self::Txn, pk: &[u8], old: &SharedCellRow) {
      assert_eq!(pk, old.0.borrow_mut().0.to_be_bytes().as_slice());
    }

    fn commit(_txn: &mut Self::Txn) -> Self {
      Self
    }

    #[cfg(feature = "watch")]
    fn notify_changes_since(&self, _old: &Self) {}
  }

  #[derive(Clone, Default, TableIndex)]
  #[radex(row = SharedCellRow, pk = SharedPk)]
  struct DerivedSharedIdx {
    code: UniqueIndex<SharedCellRow, SharedCode>,
    custom: SharedCustomIdx,
  }

  let table = Table::<SharedCellRow, SharedPk, DerivedSharedIdx>::new();
  let row = SharedCellRow(Rc::new(RefCell::new((1, 10))));
  let mut tx = table.txn();
  tx.insert(row.clone()).unwrap();
  tx.insert(SharedCellRow(Rc::new(RefCell::new((1, 11)))))
    .unwrap();
  let snap = tx.commit();
  assert_eq!(snap.indexes().code.get(&11u64).unwrap().0.borrow().0, 1);
  let mut tx_del = snap.txn();
  assert!(tx_del.remove(&1u64).is_some());
  assert!(tx_del.commit().is_empty());
}

#[cfg(feature = "std")]
#[test]
fn derived_schema_and_table_index_commit_stage_outputs_until_unlock() {
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::{
    sync::{Arc, Weak},
    time::Duration,
  };

  let (done_tx, done_rx) = std::sync::mpsc::channel();
  let handle = std::thread::spawn(move || {
    struct U64Pk;
    impl PrimaryKey<u64> for U64Pk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &u64) -> Self::Ref<'_> {
        row
      }
    }

    struct ReentrantMeta {
      db: Weak<radex::sync::Radex<StagedDeriveSchema>>,
      probing: Arc<AtomicBool>,
      drops: Arc<AtomicUsize>,
    }

    impl Clone for ReentrantMeta {
      fn clone(&self) -> Self {
        Self {
          db: Weak::clone(&self.db),
          probing: Arc::clone(&self.probing),
          drops: Arc::clone(&self.drops),
        }
      }
    }

    impl Drop for ReentrantMeta {
      fn drop(&mut self) {
        if !self.probing.swap(true, Ordering::SeqCst) {
          if let Some(db) = self.db.upgrade() {
            // Deadlocks if triggered while the outer writer mutex is still held.
            let tx = db.write();
            tx.abort();
          }
          self.drops.fetch_add(1, Ordering::SeqCst);
          self.probing.store(false, Ordering::SeqCst);
        }
      }
    }

    #[derive(Clone)]
    struct PanicCommitLeaf {
      armed: Arc<AtomicBool>,
    }

    impl TableIndex<u64, U64Pk> for PanicCommitLeaf {
      type Txn = Arc<AtomicBool>;
      const SUPPORTS_CLEAN_VALIDATION: bool = true;

      fn begin(&self) -> Self::Txn {
        Arc::clone(&self.armed)
      }

      fn validate_insert(_txn: &Self::Txn, _pk: &[u8], _row: &u64) -> Result<(), Error> {
        Ok(())
      }

      fn validate_update(
        _txn: &Self::Txn,
        _pk: &[u8],
        _old: &u64,
        _new: &u64,
      ) -> Result<(), Error> {
        Ok(())
      }

      fn apply_insert(_txn: &mut Self::Txn, _pk: &[u8], _row: &u64) {}

      fn apply_update(_txn: &mut Self::Txn, _pk: &[u8], _old: &u64, _new: &u64) {}

      fn remove(_txn: &mut Self::Txn, _pk: &[u8], _old: &u64) {}

      fn commit(txn: &mut Self::Txn) -> Self {
        if txn.swap(false, Ordering::SeqCst) {
          panic!("derived-commit-boom");
        }
        Self {
          armed: Arc::clone(txn),
        }
      }

      #[cfg(feature = "watch")]
      fn notify_changes_since(&self, _old: &Self) {}
    }

    #[derive(Clone, TableIndex)]
    #[radex(row = u64, pk = U64Pk)]
    struct StagedDerivedIndexes {
      #[radex(skip)]
      idx_meta: ReentrantMeta,
      leaf: PanicCommitLeaf,
    }

    #[derive(Clone, Schema)]
    struct StagedDeriveSchema {
      #[radex(skip)]
      schema_meta: ReentrantMeta,
      rows: Table<u64, U64Pk, StagedDerivedIndexes>,
    }

    let probing = Arc::new(AtomicBool::new(false));
    let drops = Arc::new(AtomicUsize::new(0));
    let armed = Arc::new(AtomicBool::new(false));

    let db = Arc::new_cyclic(|weak| {
      let mk_meta = || ReentrantMeta {
        db: Weak::clone(weak),
        probing: Arc::clone(&probing),
        drops: Arc::clone(&drops),
      };
      radex::sync::Radex::new(StagedDeriveSchema {
        schema_meta: mk_meta(),
        rows: Table::with_indexes(StagedDerivedIndexes {
          idx_meta: mk_meta(),
          leaf: PanicCommitLeaf {
            armed: Arc::clone(&armed),
          },
        }),
      })
    });

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut tx = db.write();
      assert!(tx.rows.insert(1u64).unwrap().is_none());
      armed.store(true, Ordering::SeqCst);
      let _ = tx.commit();
    }));
    assert_eq!(
      res.unwrap_err().downcast_ref::<&str>(),
      Some(&"derived-commit-boom")
    );
    // Both derived `#[radex(skip)]` clones (`schema_meta` and `idx_meta`), their transaction
    // copies, and the clean base-table clone must drop strictly after writer unlock (5 outer drops
    // total, 0 deadlocks).
    assert_eq!(drops.load(Ordering::SeqCst), 5);
    assert!(db.read().rows.is_empty());

    let _ = done_tx.send(());
  });

  let timeout = if cfg!(miri) {
    Duration::from_secs(600)
  } else {
    Duration::from_secs(60)
  };
  done_rx
    .recv_timeout(timeout)
    .expect("derived commit staged field drop deadlocked under writer mutex");
  handle.join().expect("worker thread panicked");
}

#[cfg(feature = "std")]
#[test]
fn derived_schema_and_table_index_commit_reject_retry_after_unwind() {
  use core::sync::atomic::{AtomicBool, Ordering};
  use std::sync::Arc;

  struct OneShotPanicClone {
    armed: Arc<AtomicBool>,
  }

  impl Clone for OneShotPanicClone {
    fn clone(&self) -> Self {
      if self.armed.swap(false, Ordering::SeqCst) {
        panic!("flaky-skip-clone-boom");
      }
      Self {
        armed: Arc::clone(&self.armed),
      }
    }
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = Row, pk = RowId)]
  struct RetryDerivedIdx {
    #[radex(skip)]
    rev: u64,
    #[radex(skip)]
    flaky: OneShotPanicClone,
    code: UniqueIndex<Row, RowCode>,
  }

  #[derive(Clone, Schema)]
  struct RetryDerivedSchema {
    #[radex(skip)]
    rev: u64,
    #[radex(skip)]
    flaky: OneShotPanicClone,
    rows: Table<Row, RowId>,
  }

  // TableIndex: unwind mid-commit then retry must panic instead of reusing stale `rev`.
  let idx_armed = Arc::new(AtomicBool::new(false));
  let idx = RetryDerivedIdx {
    rev: 0,
    flaky: OneShotPanicClone {
      armed: Arc::clone(&idx_armed),
    },
    code: UniqueIndex::new(),
  };
  let mut itxn = <RetryDerivedIdx as TableIndex<Row, RowId>>::begin(&idx);
  itxn.rev = 1;
  idx_armed.store(true, Ordering::SeqCst);
  let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedIdx as TableIndex<Row, RowId>>::commit(&mut itxn)
  }));
  assert_eq!(
    first.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("flaky-skip-clone-boom")
  );
  itxn.rev = 2;
  let retry = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedIdx as TableIndex<Row, RowId>>::commit(&mut itxn)
  }));
  assert_eq!(
    retry.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("derived transaction commit cannot be called more than once")
  );

  let mut itxn_ok = <RetryDerivedIdx as TableIndex<Row, RowId>>::begin(&idx);
  itxn_ok.rev = 7;
  let committed_idx = <RetryDerivedIdx as TableIndex<Row, RowId>>::commit(&mut itxn_ok);
  assert_eq!(committed_idx.rev, 7);
  assert!(!committed_idx.flaky.armed.load(Ordering::SeqCst));
  assert!(committed_idx.code.is_empty());
  let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedIdx as TableIndex<Row, RowId>>::commit(&mut itxn_ok)
  }));
  assert_eq!(
    second.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("derived transaction commit cannot be called more than once")
  );

  // Schema: unwind mid-commit then retry must panic instead of reusing stale `rev`.
  let schema_armed = Arc::new(AtomicBool::new(false));
  let schema = RetryDerivedSchema {
    rev: 0,
    flaky: OneShotPanicClone {
      armed: Arc::clone(&schema_armed),
    },
    rows: Table::new(),
  };
  let mut stxn = <RetryDerivedSchema as Schema>::begin(&schema);
  stxn.rev = 1;
  schema_armed.store(true, Ordering::SeqCst);
  let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedSchema as Schema>::commit(&mut stxn)
  }));
  assert_eq!(
    first.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("flaky-skip-clone-boom")
  );
  stxn.rev = 2;
  let retry = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedSchema as Schema>::commit(&mut stxn)
  }));
  assert_eq!(
    retry.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("derived transaction commit cannot be called more than once")
  );

  let mut stxn_ok = <RetryDerivedSchema as Schema>::begin(&schema);
  stxn_ok.rev = 9;
  let committed_schema = <RetryDerivedSchema as Schema>::commit(&mut stxn_ok);
  assert_eq!(committed_schema.rev, 9);
  assert!(!committed_schema.flaky.armed.load(Ordering::SeqCst));
  assert!(committed_schema.rows.is_empty());
  let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    <RetryDerivedSchema as Schema>::commit(&mut stxn_ok)
  }));
  assert_eq!(
    second.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("derived transaction commit cannot be called more than once")
  );
}

#[cfg(feature = "std")]
#[test]
fn derived_schema_and_table_index_skip_field_drops_before_builtin_txn_preventing_double_panic() {
  use core::sync::atomic::{AtomicBool, Ordering};
  use std::sync::Arc;

  #[derive(Debug)]
  struct PanicDropRow {
    id: u64,
    armed: bool,
    dropped: Arc<AtomicBool>,
  }

  impl Clone for PanicDropRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        armed: false,
        dropped: Arc::clone(&self.dropped),
      }
    }
  }

  impl CheapClone for PanicDropRow {}

  impl Drop for PanicDropRow {
    fn drop(&mut self) {
      if self.armed {
        self.dropped.store(true, Ordering::SeqCst);
        panic!("row-drop-boom");
      }
    }
  }

  struct PanicDropPk;
  impl PrimaryKey<PanicDropRow> for PanicDropPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &PanicDropRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct ArcPanicDropPk;
  impl PrimaryKey<Arc<PanicDropRow>> for ArcPanicDropPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &Arc<PanicDropRow>) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct ArcPanicDropKey;
  impl KeyExtractor<Arc<PanicDropRow>> for ArcPanicDropKey {
    const NAME: &'static str = "panic_drop.id";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &Arc<PanicDropRow>) -> Option<Self::Ref<'_>> {
      Some(&row.id)
    }
  }

  struct PanicSkipMeta {
    armed: bool,
  }

  impl Clone for PanicSkipMeta {
    fn clone(&self) -> Self {
      Self { armed: false }
    }
  }

  impl Drop for PanicSkipMeta {
    fn drop(&mut self) {
      if self.armed {
        panic!("skip-meta-drop-boom");
      }
    }
  }

  #[derive(Clone, Schema)]
  struct SkipAfterTableSchema {
    // Declared before `skip_meta` on the schema; generated `*Txn` declares `skip_meta` first so a
    // panicking skipped field unwinds into `TableTxn`'s panic-isolated `Drop` instead of aborting.
    rows: Table<PanicDropRow, PanicDropPk>,
    #[radex(skip)]
    skip_meta: PanicSkipMeta,
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = Arc<PanicDropRow>, pk = ArcPanicDropPk)]
  struct SkipAfterBuiltinIdx {
    // Declared before `skip_meta` on the index bundle; generated `*Txn` declares `skip_meta` first
    // so a panicking skipped field unwinds into `UniqueIndexTxn`'s panic-isolated `Drop`.
    by_id: UniqueIndex<Arc<PanicDropRow>, ArcPanicDropKey>,
    #[radex(skip)]
    skip_meta: PanicSkipMeta,
  }

  let db = radex::sync::Radex::new(SkipAfterTableSchema {
    rows: Table::new(),
    skip_meta: PanicSkipMeta { armed: false },
  });

  let row_dropped = Arc::new(AtomicBool::new(false));
  let defer_ran = Arc::new(AtomicBool::new(false));
  let row_dropped_clone = Arc::clone(&row_dropped);
  let defer_ran_clone = Arc::clone(&defer_ran);

  let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
    let mut tx = db.write();
    assert!(
      tx.rows
        .insert(PanicDropRow {
          id: 99,
          armed: true,
          dropped: row_dropped_clone,
        })
        .unwrap()
        .is_none()
    );
    assert_eq!(tx.rows.clear(), 1);
    tx.skip_meta.armed = true;
    tx.defer(move || {
      defer_ran_clone.store(true, Ordering::SeqCst);
    });
    let _ = tx.commit();
  }));

  assert_eq!(
    res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("skip-meta-drop-boom")
  );
  assert!(row_dropped.load(Ordering::SeqCst));
  assert!(defer_ran.load(Ordering::SeqCst));

  let idx_row_dropped = Arc::new(AtomicBool::new(false));
  let idx = SkipAfterBuiltinIdx {
    by_id: UniqueIndex::new(),
    skip_meta: PanicSkipMeta { armed: false },
  };
  let mut itxn =
    <SkipAfterBuiltinIdx as TableIndex<Arc<PanicDropRow>, ArcPanicDropPk>>::begin(&idx);
  let row = Arc::new(PanicDropRow {
    id: 7,
    armed: true,
    dropped: Arc::clone(&idx_row_dropped),
  });
  let pk = 7u64.to_be_bytes();
  <SkipAfterBuiltinIdx as TableIndex<Arc<PanicDropRow>, ArcPanicDropPk>>::apply_insert(
    &mut itxn, &pk, &row,
  );
  drop(row);
  itxn.skip_meta.armed = true;
  let idx_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(itxn)));
  assert_eq!(
    idx_res
      .err()
      .and_then(|p| p.downcast_ref::<&str>().copied()),
    Some("skip-meta-drop-boom")
  );
  assert!(idx_row_dropped.load(Ordering::SeqCst));
}

#[cfg(feature = "std")]
fn run_nested_derived_teardown_mode(mode: &str) {
  use alloc::vec::Vec;
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use std::sync::{Arc, Mutex};

  #[derive(Debug)]
  struct NestedRow {
    id: u64,
    code: u64,
    armed: bool,
    dropped: Arc<AtomicBool>,
  }

  impl Clone for NestedRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        code: self.code,
        armed: self.armed,
        dropped: Arc::clone(&self.dropped),
      }
    }
  }

  impl CheapClone for NestedRow {}

  impl Drop for NestedRow {
    fn drop(&mut self) {
      if self.armed {
        self.dropped.store(true, Ordering::SeqCst);
        panic!("row-drop-boom");
      }
    }
  }

  struct NestedRowPk;
  impl PrimaryKey<NestedRow> for NestedRowPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &NestedRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  struct NestedRowCode;
  impl KeyExtractor<NestedRow> for NestedRowCode {
    const NAME: &'static str = "nested.code";
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &NestedRow) -> Option<Self::Ref<'_>> {
      Some(&row.code)
    }
  }

  struct NestedSkipMeta {
    id: usize,
    next_id: Arc<AtomicUsize>,
    armed_id: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
  }

  impl NestedSkipMeta {
    fn new(
      next_id: Arc<AtomicUsize>,
      armed_id: Arc<AtomicUsize>,
      dropped: Arc<AtomicBool>,
    ) -> Self {
      let id = next_id.fetch_add(1, Ordering::SeqCst);
      Self {
        id,
        next_id,
        armed_id,
        dropped,
      }
    }
  }

  impl Clone for NestedSkipMeta {
    fn clone(&self) -> Self {
      Self {
        id: self.next_id.fetch_add(1, Ordering::SeqCst),
        next_id: Arc::clone(&self.next_id),
        armed_id: Arc::clone(&self.armed_id),
        dropped: Arc::clone(&self.dropped),
      }
    }
  }

  impl Drop for NestedSkipMeta {
    fn drop(&mut self) {
      if self.armed_id.load(Ordering::SeqCst) == self.id {
        self.dropped.store(true, Ordering::SeqCst);
        panic!("skip-meta-drop-boom");
      }
    }
  }

  #[derive(Clone, Schema)]
  struct InnerSyncSchema {
    #[radex(skip)]
    skip_meta: NestedSkipMeta,
  }

  #[derive(Clone, Schema)]
  struct OuterSyncSchema {
    // Table is declared BEFORE the nested schema containing a panicking skipped field.
    rows: Table<NestedRow, NestedRowPk>,
    inner: InnerSyncSchema,
  }

  #[derive(Clone, Schema)]
  struct InnerUnsyncSchema {
    #[radex(skip)]
    skip_meta: NestedSkipMeta,
  }

  #[derive(Clone, Schema)]
  struct OuterUnsyncSchema {
    rows: unsync::Table<NestedRow, NestedRowPk>,
    inner: InnerUnsyncSchema,
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = NestedRow, pk = NestedRowPk)]
  struct InnerSyncIdx {
    #[radex(skip)]
    skip_meta: NestedSkipMeta,
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = NestedRow, pk = NestedRowPk)]
  struct OuterSyncIdx {
    // Built-in index is declared BEFORE the nested index bundle containing a panicking skip field.
    by_code: UniqueIndex<NestedRow, NestedRowCode>,
    inner: InnerSyncIdx,
  }

  #[derive(Clone, Schema)]
  struct OuterSyncIdxSchema {
    rows: Table<NestedRow, NestedRowPk, OuterSyncIdx>,
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = NestedRow, pk = NestedRowPk)]
  struct InnerUnsyncIdx {
    #[radex(skip)]
    skip_meta: NestedSkipMeta,
  }

  #[derive(Clone, TableIndex)]
  #[radex(row = NestedRow, pk = NestedRowPk)]
  struct OuterUnsyncIdx {
    by_code: unsync::UniqueIndex<NestedRow, NestedRowCode>,
    inner: InnerUnsyncIdx,
  }

  #[derive(Clone, Schema)]
  struct OuterUnsyncIdxSchema {
    rows: unsync::Table<NestedRow, NestedRowPk, OuterUnsyncIdx>,
  }

  let next_id = Arc::new(AtomicUsize::new(0));
  let armed_id = Arc::new(AtomicUsize::new(usize::MAX));
  let skip_dropped = Arc::new(AtomicBool::new(false));
  let row_dropped = Arc::new(AtomicBool::new(false));
  let defer_order = Arc::new(Mutex::new(Vec::<u8>::new()));

  match mode {
    "sync-schema-commit" => {
      let db = radex::sync::Radex::new(OuterSyncSchema {
        rows: Table::new(),
        inner: InnerSyncSchema {
          skip_meta: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        assert_eq!(tx.rows.clear(), 1);
        armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert!(db.read().rows.is_empty());
    }
    "sync-schema-abort" => {
      let db = radex::sync::Radex::new(OuterSyncSchema {
        rows: Table::new(),
        inner: InnerSyncSchema {
          skip_meta: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        tx.abort();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert!(defer_order.lock().unwrap().is_empty());
    }
    "unsync-schema-commit" => {
      let db = unsync::Radex::new(OuterUnsyncSchema {
        rows: unsync::Table::new(),
        inner: InnerUnsyncSchema {
          skip_meta: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        assert_eq!(tx.rows.clear(), 1);
        armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert!(db.snapshot().rows.is_empty());
    }
    "unsync-schema-abort" => {
      let db = unsync::Radex::new(OuterUnsyncSchema {
        rows: unsync::Table::new(),
        inner: InnerUnsyncSchema {
          skip_meta: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        tx.abort();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert!(defer_order.lock().unwrap().is_empty());
    }
    "sync-index-commit" => {
      let db = radex::sync::Radex::new(OuterSyncIdxSchema {
        rows: Table::with_indexes(OuterSyncIdx {
          by_code: UniqueIndex::new(),
          inner: InnerSyncIdx {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&next_id),
              Arc::clone(&armed_id),
              Arc::clone(&skip_dropped),
            ),
          },
        }),
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        // `ensure_dirty` just cloned `OuterSyncIdx`'s `skip_meta` for the active index txn.
        let dirty_skip_id = next_id.load(Ordering::SeqCst) - 1;
        // Replace row 1 so primary holds a disarmed row while `by_code` retains the armed copy
        // in its `DeferredRows`.
        let mut displaced = tx
          .rows
          .insert(NestedRow {
            id: 1,
            code: 20,
            armed: false,
            dropped: Arc::clone(&row_dropped),
          })
          .unwrap()
          .expect("displaced primary row");
        displaced.armed = false;
        drop(displaced);
        armed_id.store(dirty_skip_id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert_eq!(db.read().rows.indexes().by_code.get(&20u64).unwrap().id, 1);
    }
    "sync-index-abort" => {
      let db = radex::sync::Radex::new(OuterSyncIdxSchema {
        rows: Table::with_indexes(OuterSyncIdx {
          by_code: UniqueIndex::new(),
          inner: InnerSyncIdx {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&next_id),
              Arc::clone(&armed_id),
              Arc::clone(&skip_dropped),
            ),
          },
        }),
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        let dirty_skip_id = next_id.load(Ordering::SeqCst) - 1;
        let mut displaced = tx
          .rows
          .insert(NestedRow {
            id: 1,
            code: 20,
            armed: false,
            dropped: Arc::clone(&row_dropped),
          })
          .unwrap()
          .expect("displaced primary row");
        displaced.armed = false;
        drop(displaced);
        armed_id.store(dirty_skip_id, Ordering::SeqCst);
        tx.abort();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
    }
    "unsync-index-commit" => {
      let db = unsync::Radex::new(OuterUnsyncIdxSchema {
        rows: unsync::Table::with_indexes(OuterUnsyncIdx {
          by_code: unsync::UniqueIndex::new(),
          inner: InnerUnsyncIdx {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&next_id),
              Arc::clone(&armed_id),
              Arc::clone(&skip_dropped),
            ),
          },
        }),
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        let dirty_skip_id = next_id.load(Ordering::SeqCst) - 1;
        let mut displaced = tx
          .rows
          .insert(NestedRow {
            id: 1,
            code: 20,
            armed: false,
            dropped: Arc::clone(&row_dropped),
          })
          .unwrap()
          .expect("displaced primary row");
        displaced.armed = false;
        drop(displaced);
        armed_id.store(dirty_skip_id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert_eq!(
        db.snapshot().rows.indexes().by_code.get(&20u64).unwrap().id,
        1
      );
    }
    "unsync-index-abort" => {
      let db = unsync::Radex::new(OuterUnsyncIdxSchema {
        rows: unsync::Table::with_indexes(OuterUnsyncIdx {
          by_code: unsync::UniqueIndex::new(),
          inner: InnerUnsyncIdx {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&next_id),
              Arc::clone(&armed_id),
              Arc::clone(&skip_dropped),
            ),
          },
        }),
      });
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        let dirty_skip_id = next_id.load(Ordering::SeqCst) - 1;
        let mut displaced = tx
          .rows
          .insert(NestedRow {
            id: 1,
            code: 20,
            armed: false,
            dropped: Arc::clone(&row_dropped),
          })
          .unwrap()
          .expect("displaced primary row");
        displaced.armed = false;
        drop(displaced);
        armed_id.store(dirty_skip_id, Ordering::SeqCst);
        tx.abort();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
    }
    "standalone-schema-txn" => {
      let schema = OuterSyncSchema {
        rows: Table::new(),
        inner: InnerSyncSchema {
          skip_meta: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
      };
      let mut stxn = <OuterSyncSchema as Schema>::begin(&schema);
      assert!(
        stxn
          .rows
          .insert(NestedRow {
            id: 1,
            code: 10,
            armed: true,
            dropped: Arc::clone(&row_dropped),
          })
          .unwrap()
          .is_none()
      );
      armed_id.store(stxn.inner.skip_meta.id, Ordering::SeqCst);
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(stxn)));
      assert!(res.is_err());
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
    }
    "sync-index-free-base-drop" => {
      #[derive(Clone, Schema)]
      struct IndexFreeSyncSchema {
        // Index-free `Table` declared BEFORE `skip_meta` on the immutable schema so `base` drop
        // drops the primary table first and then `skip_meta`.
        rows: Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
      }

      let db = radex::sync::Radex::new(IndexFreeSyncSchema {
        rows: Table::new(),
        skip_meta: NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        ),
      });
      {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        let snap = tx.commit();
        armed_id.store(snap.skip_meta.id, Ordering::SeqCst);
      }
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert_eq!(tx.rows.clear(), 1);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert!(db.read().rows.is_empty());
    }
    "unsync-index-free-base-drop" => {
      #[derive(Clone, Schema)]
      struct IndexFreeUnsyncSchema {
        rows: unsync::Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
      }

      let db = unsync::Radex::new(IndexFreeUnsyncSchema {
        rows: unsync::Table::new(),
        skip_meta: NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        ),
      });
      {
        let mut tx = db.write();
        assert!(
          tx.rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: Arc::clone(&row_dropped),
            })
            .unwrap()
            .is_none()
        );
        let _ = tx.commit();
      }
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut tx = db.write();
        assert_eq!(tx.rows.clear(), 1);
        armed_id.store(tx.base().skip_meta.id, Ordering::SeqCst);
        let d1 = Arc::clone(&defer_order);
        tx.defer(move || d1.lock().unwrap().push(1));
        let d2 = Arc::clone(&defer_order);
        tx.defer(move || d2.lock().unwrap().push(2));
        let _ = tx.commit();
      }));
      assert_eq!(
        res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("row-drop-boom")
      );
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
      assert_eq!(*defer_order.lock().unwrap(), [2, 1]);
      assert!(db.snapshot().rows.is_empty());
    }
    "tls-teardown-nested-derived" => {
      use core::cell::RefCell;

      struct CatchingTlsHolder {
        txn: Option<OuterSyncSchemaTxn>,
        caught: Arc<AtomicBool>,
      }

      impl Drop for CatchingTlsHolder {
        fn drop(&mut self) {
          if let Some(txn) = self.txn.take() {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(txn)));
            if res.is_err() {
              self.caught.store(true, Ordering::SeqCst);
            }
          }
        }
      }

      std::thread_local! {
        static USER_HELD_TXN: RefCell<Option<CatchingTlsHolder>> = const { RefCell::new(None) };
      }

      let caught = Arc::new(AtomicBool::new(false));
      let caught_t = Arc::clone(&caught);
      let row_dropped_t = Arc::clone(&row_dropped);
      let skip_dropped_t = Arc::clone(&skip_dropped);
      let next_id_t = Arc::clone(&next_id);
      let armed_id_t = Arc::clone(&armed_id);

      let handle = std::thread::spawn(move || {
        // Register `USER_HELD_TXN` BEFORE `radex`'s `DROP_SCOPES` TLS key so reverse-order TLS
        // teardown destroys `DROP_SCOPES` first and exercises the fallback collector.
        USER_HELD_TXN.with(|slot| {
          *slot.borrow_mut() = None;
        });

        let schema = OuterSyncSchema {
          rows: Table::new(),
          inner: InnerSyncSchema {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&next_id_t),
              Arc::clone(&armed_id_t),
              Arc::clone(&skip_dropped_t),
            ),
          },
        };
        // Drop a clean derived txn now so `DROP_SCOPES` is initialized after `USER_HELD_TXN`.
        drop(<OuterSyncSchema as Schema>::begin(&schema));

        let mut stxn = <OuterSyncSchema as Schema>::begin(&schema);
        assert!(
          stxn
            .rows
            .insert(NestedRow {
              id: 1,
              code: 10,
              armed: true,
              dropped: row_dropped_t,
            })
            .unwrap()
            .is_none()
        );
        armed_id_t.store(stxn.inner.skip_meta.id, Ordering::SeqCst);
        USER_HELD_TXN.with(|slot| {
          *slot.borrow_mut() = Some(CatchingTlsHolder {
            txn: Some(stxn),
            caught: caught_t,
          });
        });
      });

      handle.join().expect("worker thread completed TLS teardown");
      assert!(caught.load(Ordering::SeqCst));
      assert!(row_dropped.load(Ordering::SeqCst));
      assert!(skip_dropped.load(Ordering::SeqCst));
    }
    "standalone-table-copy-row-composite-idx-sync"
    | "standalone-table-copy-row-composite-idx-unsync" => {
      use core::cell::Cell;

      std::thread_local! {
        static KEY_ARMED: Cell<bool> = const { Cell::new(false) };
        static KEY_DROPPED: Cell<bool> = const { Cell::new(false) };
      }

      #[derive(Debug, Clone, Copy)]
      struct CopyRow {
        id: u64,
        key_val: u8,
      }
      impl CheapClone for CopyRow {}

      const { assert!(!core::mem::needs_drop::<CopyRow>()) };

      struct CopyRowPk;
      impl PrimaryKey<CopyRow> for CopyRowPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &CopyRow) -> Self::Ref<'_> {
          &row.id
        }
      }

      #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
      struct PanicOwnedComp(u8);

      impl Drop for PanicOwnedComp {
        fn drop(&mut self) {
          if KEY_ARMED.with(Cell::get) {
            KEY_DROPPED.with(|d| d.set(true));
            panic!("owned-key-drop-boom");
          }
        }
      }

      struct PanicOwnedKeyRef([PanicOwnedComp; 1]);
      impl core::ops::Deref for PanicOwnedKeyRef {
        type Target = [PanicOwnedComp];
        fn deref(&self) -> &[PanicOwnedComp] {
          &self.0
        }
      }

      struct PanicOwnedKeyExt;
      impl KeyExtractor<CopyRow> for PanicOwnedKeyExt {
        const NAME: &'static str = "copy_row.owned_key";
        type Key = [PanicOwnedComp];
        type Ref<'a> = PanicOwnedKeyRef;
        fn extract(row: &CopyRow) -> Option<Self::Ref<'_>> {
          Some(PanicOwnedKeyRef([PanicOwnedComp(row.key_val)]))
        }
      }

      KEY_ARMED.with(|a| a.set(false));
      KEY_DROPPED.with(|d| d.set(false));

      if mode == "standalone-table-copy-row-composite-idx-sync" {
        #[derive(Clone, TableIndex)]
        #[radex(row = CopyRow, pk = CopyRowPk)]
        struct CopyRowSyncIdx {
          by_key: UniqueIndex<CopyRow, PanicOwnedKeyExt>,
          #[radex(skip)]
          sentinel: NestedSkipMeta,
        }

        let tbl = Table::<CopyRow, CopyRowPk, CopyRowSyncIdx>::with_indexes(CopyRowSyncIdx {
          by_key: UniqueIndex::new(),
          sentinel: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        });
        let mut tx = tbl.txn();
        assert!(tx.insert(CopyRow { id: 1, key_val: 7 }).unwrap().is_none());
        let committed = tx.commit();
        drop(tbl);

        armed_id.store(committed.indexes().sentinel.id, Ordering::SeqCst);
        KEY_ARMED.with(|a| a.set(true));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(committed)));
        KEY_ARMED.with(|a| a.set(false));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("owned-key-drop-boom")
        );
      } else {
        #[derive(Clone, TableIndex)]
        #[radex(row = CopyRow, pk = CopyRowPk)]
        struct CopyRowUnsyncIdx {
          by_key: unsync::UniqueIndex<CopyRow, PanicOwnedKeyExt>,
          #[radex(skip)]
          sentinel: NestedSkipMeta,
        }

        let tbl =
          unsync::Table::<CopyRow, CopyRowPk, CopyRowUnsyncIdx>::with_indexes(CopyRowUnsyncIdx {
            by_key: unsync::UniqueIndex::new(),
            sentinel: NestedSkipMeta::new(
              Arc::clone(&next_id),
              Arc::clone(&armed_id),
              Arc::clone(&skip_dropped),
            ),
          });
        let mut tx = tbl.txn();
        assert!(tx.insert(CopyRow { id: 1, key_val: 7 }).unwrap().is_none());
        let committed = tx.commit();
        drop(tbl);

        armed_id.store(committed.indexes().sentinel.id, Ordering::SeqCst);
        KEY_ARMED.with(|a| a.set(true));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(committed)));
        KEY_ARMED.with(|a| a.set(false));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("owned-key-drop-boom")
        );
      }

      assert!(KEY_DROPPED.with(Cell::get));
      assert!(skip_dropped.load(Ordering::SeqCst));
    }
    "sync-skip-snapshot-abort-and-drop" => {
      struct U64Pk;
      impl PrimaryKey<u64> for U64Pk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &u64) -> Self::Ref<'_> {
          row
        }
      }

      #[derive(Clone, Schema)]
      struct CachedSyncSnap {
        table: Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        sentinel: NestedSkipMeta,
      }

      #[derive(Clone, Schema)]
      struct OuterWithSkippedSyncSnap {
        #[radex(skip)]
        cached: CachedSyncSnap,
        rows: Table<u64, U64Pk>,
      }

      let db = radex::sync::Radex::new(OuterWithSkippedSyncSnap {
        cached: CachedSyncSnap {
          table: Table::new(),
          sentinel: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
        rows: Table::new(),
      });

      for use_explicit_abort in [true, false] {
        row_dropped.store(false, Ordering::SeqCst);
        skip_dropped.store(false, Ordering::SeqCst);
        armed_id.store(usize::MAX, Ordering::SeqCst);

        let fresh_table = {
          let empty = Table::<NestedRow, NestedRowPk>::new();
          let mut ttx = empty.txn();
          assert!(
            ttx
              .insert(NestedRow {
                id: 1,
                code: 10,
                armed: true,
                dropped: Arc::clone(&row_dropped),
              })
              .unwrap()
              .is_none()
          );
          ttx.commit()
        };
        let fresh_sentinel = NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        );
        let target_id = fresh_sentinel.id;

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          tx.cached = CachedSyncSnap {
            table: fresh_table,
            sentinel: fresh_sentinel,
          };
          armed_id.store(target_id, Ordering::SeqCst);
          if use_explicit_abort {
            tx.abort();
          } else {
            drop(tx);
          }
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("row-drop-boom")
        );
        assert!(row_dropped.load(Ordering::SeqCst));
        assert!(skip_dropped.load(Ordering::SeqCst));
      }
    }
    "unsync-skip-snapshot-abort-and-drop" => {
      struct U64Pk;
      impl PrimaryKey<u64> for U64Pk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &u64) -> Self::Ref<'_> {
          row
        }
      }

      #[derive(Clone, Schema)]
      struct CachedUnsyncSnap {
        table: unsync::Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        sentinel: NestedSkipMeta,
      }

      #[derive(Clone, Schema)]
      struct OuterWithSkippedUnsyncSnap {
        #[radex(skip)]
        cached: CachedUnsyncSnap,
        rows: unsync::Table<u64, U64Pk>,
      }

      let db = unsync::Radex::new(OuterWithSkippedUnsyncSnap {
        cached: CachedUnsyncSnap {
          table: unsync::Table::new(),
          sentinel: NestedSkipMeta::new(
            Arc::clone(&next_id),
            Arc::clone(&armed_id),
            Arc::clone(&skip_dropped),
          ),
        },
        rows: unsync::Table::new(),
      });

      for use_explicit_abort in [true, false] {
        row_dropped.store(false, Ordering::SeqCst);
        skip_dropped.store(false, Ordering::SeqCst);
        armed_id.store(usize::MAX, Ordering::SeqCst);

        let fresh_table = {
          let empty = unsync::Table::<NestedRow, NestedRowPk>::new();
          let mut ttx = empty.txn();
          assert!(
            ttx
              .insert(NestedRow {
                id: 1,
                code: 10,
                armed: true,
                dropped: Arc::clone(&row_dropped),
              })
              .unwrap()
              .is_none()
          );
          ttx.commit()
        };
        let fresh_sentinel = NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        );
        let target_id = fresh_sentinel.id;

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          tx.cached = CachedUnsyncSnap {
            table: fresh_table,
            sentinel: fresh_sentinel,
          };
          armed_id.store(target_id, Ordering::SeqCst);
          if use_explicit_abort {
            tx.abort();
          } else {
            drop(tx);
          }
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("row-drop-boom")
        );
        assert!(row_dropped.load(Ordering::SeqCst));
        assert!(skip_dropped.load(Ordering::SeqCst));
      }
    }
    "sync-defer-capture-snapshot-abort-and-drop" => {
      #[derive(Clone, Schema)]
      struct CapturedSyncSnap {
        table: Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        sentinel: NestedSkipMeta,
      }

      #[derive(Clone, Default, Schema)]
      struct HostSyncSchema {
        rows: Table<Row, RowId>,
      }

      let db = radex::sync::Radex::<HostSyncSchema>::default();
      for use_explicit_abort in [true, false] {
        row_dropped.store(false, Ordering::SeqCst);
        skip_dropped.store(false, Ordering::SeqCst);
        armed_id.store(usize::MAX, Ordering::SeqCst);

        let snap_table = {
          let empty = Table::<NestedRow, NestedRowPk>::new();
          let mut ttx = empty.txn();
          assert!(
            ttx
              .insert(NestedRow {
                id: 1,
                code: 10,
                armed: true,
                dropped: Arc::clone(&row_dropped),
              })
              .unwrap()
              .is_none()
          );
          ttx.commit()
        };
        let sentinel = NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        );
        let target_id = sentinel.id;
        let snap = CapturedSyncSnap {
          table: snap_table,
          sentinel,
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          tx.defer(move || {
            drop(snap);
          });
          armed_id.store(target_id, Ordering::SeqCst);
          if use_explicit_abort {
            tx.abort();
          } else {
            drop(tx);
          }
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("row-drop-boom")
        );
        assert!(row_dropped.load(Ordering::SeqCst));
        assert!(skip_dropped.load(Ordering::SeqCst));
      }
    }
    "unsync-defer-capture-snapshot-abort-and-drop" => {
      #[derive(Clone, Schema)]
      struct CapturedUnsyncSnap {
        table: unsync::Table<NestedRow, NestedRowPk>,
        #[radex(skip)]
        sentinel: NestedSkipMeta,
      }

      #[derive(Clone, Default, Schema)]
      struct HostUnsyncSchema {
        rows: unsync::Table<Row, RowId>,
      }

      let db = unsync::Radex::<HostUnsyncSchema>::default();
      for use_explicit_abort in [true, false] {
        row_dropped.store(false, Ordering::SeqCst);
        skip_dropped.store(false, Ordering::SeqCst);
        armed_id.store(usize::MAX, Ordering::SeqCst);

        let snap_table = {
          let empty = unsync::Table::<NestedRow, NestedRowPk>::new();
          let mut ttx = empty.txn();
          assert!(
            ttx
              .insert(NestedRow {
                id: 1,
                code: 10,
                armed: true,
                dropped: Arc::clone(&row_dropped),
              })
              .unwrap()
              .is_none()
          );
          ttx.commit()
        };
        let sentinel = NestedSkipMeta::new(
          Arc::clone(&next_id),
          Arc::clone(&armed_id),
          Arc::clone(&skip_dropped),
        );
        let target_id = sentinel.id;
        let snap = CapturedUnsyncSnap {
          table: snap_table,
          sentinel,
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx = db.write();
          tx.defer(move || {
            drop(snap);
          });
          armed_id.store(target_id, Ordering::SeqCst);
          if use_explicit_abort {
            tx.abort();
          } else {
            drop(tx);
          }
        }));
        assert_eq!(
          res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
          Some("row-drop-boom")
        );
        assert!(row_dropped.load(Ordering::SeqCst));
        assert!(skip_dropped.load(Ordering::SeqCst));
      }
    }
    "explicit-ops-during-unwind-sync" => {
      #[derive(Clone, Schema)]
      struct InnerSyncRows {
        rows: Table<NestedRow, NestedRowPk>,
      }

      struct SyncUnwindProbeSkip {
        active: bool,
        abort_ok: Arc<AtomicBool>,
        commit_ok: Arc<AtomicBool>,
        table_commit_ok: Arc<AtomicBool>,
        implicit_dropped: Arc<AtomicBool>,
      }

      impl Clone for SyncUnwindProbeSkip {
        fn clone(&self) -> Self {
          Self {
            active: false,
            abort_ok: Arc::clone(&self.abort_ok),
            commit_ok: Arc::clone(&self.commit_ok),
            table_commit_ok: Arc::clone(&self.table_commit_ok),
            implicit_dropped: Arc::clone(&self.implicit_dropped),
          }
        }
      }

      impl Drop for SyncUnwindProbeSkip {
        fn drop(&mut self) {
          if !self.active {
            return;
          }
          assert!(std::thread::panicking());

          let db1 = radex::sync::Radex::new(InnerSyncRows { rows: Table::new() });
          let dropped1 = Arc::new(AtomicBool::new(false));
          let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db1.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&dropped1),
                })
                .unwrap()
                .is_none()
            );
            tx.abort();
          }));
          if res1.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped1.load(Ordering::SeqCst)
          {
            self.abort_ok.store(true, Ordering::SeqCst);
          }

          let db2 = radex::sync::Radex::new(InnerSyncRows { rows: Table::new() });
          let dropped2 = Arc::new(AtomicBool::new(false));
          let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db2.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 2,
                  code: 20,
                  armed: true,
                  dropped: Arc::clone(&dropped2),
                })
                .unwrap()
                .is_none()
            );
            assert_eq!(tx.rows.clear(), 1);
            let _ = tx.commit();
          }));
          if res2.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped2.load(Ordering::SeqCst)
          {
            self.commit_ok.store(true, Ordering::SeqCst);
          }

          let tbl = Table::<NestedRow, NestedRowPk>::new();
          let dropped3 = Arc::new(AtomicBool::new(false));
          let res3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            assert!(
              ttx
                .insert(NestedRow {
                  id: 3,
                  code: 30,
                  armed: true,
                  dropped: Arc::clone(&dropped3),
                })
                .unwrap()
                .is_none()
            );
            assert_eq!(ttx.clear(), 1);
            let _ = ttx.commit();
          }));
          if res3.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped3.load(Ordering::SeqCst)
          {
            self.table_commit_ok.store(true, Ordering::SeqCst);
          }

          let db4 = radex::sync::Radex::new(InnerSyncRows { rows: Table::new() });
          let mut implicit_tx = db4.write();
          assert!(
            implicit_tx
              .rows
              .insert(NestedRow {
                id: 4,
                code: 40,
                armed: true,
                dropped: Arc::clone(&self.implicit_dropped),
              })
              .unwrap()
              .is_none()
          );
          drop(implicit_tx);
        }
      }

      #[derive(Clone, Schema)]
      struct OuterSyncUnwindSchema {
        #[radex(skip)]
        probe: SyncUnwindProbeSkip,
        rows: Table<Row, RowId>,
      }

      let abort_ok = Arc::new(AtomicBool::new(false));
      let commit_ok = Arc::new(AtomicBool::new(false));
      let table_commit_ok = Arc::new(AtomicBool::new(false));
      let implicit_dropped = Arc::new(AtomicBool::new(false));

      let db = radex::sync::Radex::new(OuterSyncUnwindSchema {
        probe: SyncUnwindProbeSkip {
          active: false,
          abort_ok: Arc::clone(&abort_ok),
          commit_ok: Arc::clone(&commit_ok),
          table_commit_ok: Arc::clone(&table_commit_ok),
          implicit_dropped: Arc::clone(&implicit_dropped),
        },
        rows: Table::new(),
      });

      let outer_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut outer_tx = db.write();
        outer_tx.probe.active = true;
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(abort_ok.load(Ordering::SeqCst));
      assert!(commit_ok.load(Ordering::SeqCst));
      assert!(table_commit_ok.load(Ordering::SeqCst));
      assert!(implicit_dropped.load(Ordering::SeqCst));
    }
    "explicit-ops-during-unwind-unsync" => {
      #[derive(Clone, Schema)]
      struct InnerUnsyncRows {
        rows: unsync::Table<NestedRow, NestedRowPk>,
      }

      struct UnsyncUnwindProbeSkip {
        active: bool,
        abort_ok: Arc<AtomicBool>,
        commit_ok: Arc<AtomicBool>,
        table_commit_ok: Arc<AtomicBool>,
        implicit_dropped: Arc<AtomicBool>,
      }

      impl Clone for UnsyncUnwindProbeSkip {
        fn clone(&self) -> Self {
          Self {
            active: false,
            abort_ok: Arc::clone(&self.abort_ok),
            commit_ok: Arc::clone(&self.commit_ok),
            table_commit_ok: Arc::clone(&self.table_commit_ok),
            implicit_dropped: Arc::clone(&self.implicit_dropped),
          }
        }
      }

      impl Drop for UnsyncUnwindProbeSkip {
        fn drop(&mut self) {
          if !self.active {
            return;
          }
          assert!(std::thread::panicking());

          let db1 = unsync::Radex::new(InnerUnsyncRows {
            rows: unsync::Table::new(),
          });
          let dropped1 = Arc::new(AtomicBool::new(false));
          let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db1.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&dropped1),
                })
                .unwrap()
                .is_none()
            );
            tx.abort();
          }));
          if res1.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped1.load(Ordering::SeqCst)
          {
            self.abort_ok.store(true, Ordering::SeqCst);
          }

          let db2 = unsync::Radex::new(InnerUnsyncRows {
            rows: unsync::Table::new(),
          });
          let dropped2 = Arc::new(AtomicBool::new(false));
          let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db2.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 2,
                  code: 20,
                  armed: true,
                  dropped: Arc::clone(&dropped2),
                })
                .unwrap()
                .is_none()
            );
            assert_eq!(tx.rows.clear(), 1);
            let _ = tx.commit();
          }));
          if res2.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped2.load(Ordering::SeqCst)
          {
            self.commit_ok.store(true, Ordering::SeqCst);
          }

          let tbl = unsync::Table::<NestedRow, NestedRowPk>::new();
          let dropped3 = Arc::new(AtomicBool::new(false));
          let res3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            assert!(
              ttx
                .insert(NestedRow {
                  id: 3,
                  code: 30,
                  armed: true,
                  dropped: Arc::clone(&dropped3),
                })
                .unwrap()
                .is_none()
            );
            assert_eq!(ttx.clear(), 1);
            let _ = ttx.commit();
          }));
          if res3.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("row-drop-boom")
            && dropped3.load(Ordering::SeqCst)
          {
            self.table_commit_ok.store(true, Ordering::SeqCst);
          }

          let db4 = unsync::Radex::new(InnerUnsyncRows {
            rows: unsync::Table::new(),
          });
          let mut implicit_tx = db4.write();
          assert!(
            implicit_tx
              .rows
              .insert(NestedRow {
                id: 4,
                code: 40,
                armed: true,
                dropped: Arc::clone(&self.implicit_dropped),
              })
              .unwrap()
              .is_none()
          );
          drop(implicit_tx);
        }
      }

      #[derive(Clone, Schema)]
      struct OuterUnsyncUnwindSchema {
        #[radex(skip)]
        probe: UnsyncUnwindProbeSkip,
        rows: unsync::Table<Row, RowId>,
      }

      let abort_ok = Arc::new(AtomicBool::new(false));
      let commit_ok = Arc::new(AtomicBool::new(false));
      let table_commit_ok = Arc::new(AtomicBool::new(false));
      let implicit_dropped = Arc::new(AtomicBool::new(false));

      let db = unsync::Radex::new(OuterUnsyncUnwindSchema {
        probe: UnsyncUnwindProbeSkip {
          active: false,
          abort_ok: Arc::clone(&abort_ok),
          commit_ok: Arc::clone(&commit_ok),
          table_commit_ok: Arc::clone(&table_commit_ok),
          implicit_dropped: Arc::clone(&implicit_dropped),
        },
        rows: unsync::Table::new(),
      });

      let outer_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut outer_tx = db.write();
        outer_tx.probe.active = true;
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(abort_ok.load(Ordering::SeqCst));
      assert!(commit_ok.load(Ordering::SeqCst));
      assert!(table_commit_ok.load(Ordering::SeqCst));
      assert!(implicit_dropped.load(Ordering::SeqCst));
    }
    "explicit-unwind-deferred-index-rows-sync" => {
      #[derive(Debug)]
      struct ArcRowInner {
        id: u64,
        code: u64,
        tag: u64,
        dropped: Arc<AtomicBool>,
      }
      impl Drop for ArcRowInner {
        fn drop(&mut self) {
          self.dropped.store(true, Ordering::SeqCst);
          panic!("arc-row-drop-boom");
        }
      }

      #[derive(Debug, Clone)]
      struct ArcRow(Arc<ArcRowInner>);
      impl CheapClone for ArcRow {}

      struct ArcRowPk;
      impl PrimaryKey<ArcRow> for ArcRowPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &ArcRow) -> Self::Ref<'_> {
          &row.0.id
        }
      }

      struct ArcRowCode;
      impl KeyExtractor<ArcRow> for ArcRowCode {
        const NAME: &'static str = "arc.code";
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &ArcRow) -> Option<Self::Ref<'_>> {
          Some(&row.0.code)
        }
      }

      struct ArcRowTags;
      impl radex::MultiKeyExtractor<ArcRow> for ArcRowTags {
        const NAME: &'static str = "arc.tags";
        type Key = u64;
        type Ref<'a> = &'a u64;
        type Iter<'a> = core::iter::Once<&'a u64>;
        fn extract(row: &ArcRow) -> Self::Iter<'_> {
          core::iter::once(&row.0.tag)
        }
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = ArcRow, pk = ArcRowPk)]
      struct AllSyncIdx {
        uniq: UniqueIndex<ArcRow, ArcRowCode>,
        sec: SecondaryIndex<ArcRow, ArcRowCode>,
        multi: radex::MultiIndex<ArcRow, ArcRowTags>,
      }

      #[derive(Clone, Schema)]
      struct IndexedSyncSchema {
        uniq_rows: Table<ArcRow, ArcRowPk, UniqueIndex<ArcRow, ArcRowCode>>,
        sec_rows: Table<ArcRow, ArcRowPk, SecondaryIndex<ArcRow, ArcRowCode>>,
        multi_rows: Table<ArcRow, ArcRowPk, radex::MultiIndex<ArcRow, ArcRowTags>>,
        all_rows: Table<ArcRow, ArcRowPk, AllSyncIdx>,
      }

      struct ProbeOnUnwind {
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());

          let make_schema = || IndexedSyncSchema {
            uniq_rows: Table::with_indexes(UniqueIndex::new()),
            sec_rows: Table::with_indexes(SecondaryIndex::new()),
            multi_rows: Table::with_indexes(radex::MultiIndex::new()),
            all_rows: Table::with_indexes(AllSyncIdx {
              uniq: UniqueIndex::new(),
              sec: SecondaryIndex::new(),
              multi: radex::MultiIndex::new(),
            }),
          };

          // Exercise UniqueIndex, SecondaryIndex, MultiIndex, and composite TableIndex across
          // explicit `Txn::abort`, `Txn::commit`, and `TableTxn::commit` while unwinding.
          let mut all_ok = true;
          for which in 0..4u8 {
            for do_commit in [false, true] {
              let db = radex::sync::Radex::new(make_schema());
              let dropped = Arc::new(AtomicBool::new(false));
              let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut tx = db.write();
                let row = ArcRow(Arc::new(ArcRowInner {
                  id: 1,
                  code: 10,
                  tag: 20,
                  dropped: Arc::clone(&dropped),
                }));
                let removed = match which {
                  0 => {
                    assert!(tx.uniq_rows.insert(row).unwrap().is_none());
                    tx.uniq_rows.remove(&1u64).unwrap()
                  }
                  1 => {
                    assert!(tx.sec_rows.insert(row).unwrap().is_none());
                    tx.sec_rows.remove(&1u64).unwrap()
                  }
                  2 => {
                    assert!(tx.multi_rows.insert(row).unwrap().is_none());
                    tx.multi_rows.remove(&1u64).unwrap()
                  }
                  _ => {
                    assert!(tx.all_rows.insert(row).unwrap().is_none());
                    tx.all_rows.remove(&1u64).unwrap()
                  }
                };
                // Drop the returned handle while index `DeferredRows` still retains a clone, so
                // `DeferredRows` becomes the last owner of the `ArcRowInner`.
                drop(removed);
                assert!(!dropped.load(Ordering::SeqCst));
                if do_commit {
                  let _ = tx.commit();
                } else {
                  tx.abort();
                }
              }));
              let msg = res.err().and_then(|p| p.downcast_ref::<&str>().copied());
              if msg != Some("arc-row-drop-boom") || !dropped.load(Ordering::SeqCst) {
                all_ok = false;
              }
            }
          }

          let tbl = Table::<ArcRow, ArcRowPk, SecondaryIndex<ArcRow, ArcRowCode>>::with_indexes(
            SecondaryIndex::new(),
          );
          let dropped = Arc::new(AtomicBool::new(false));
          let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            let row = ArcRow(Arc::new(ArcRowInner {
              id: 1,
              code: 10,
              tag: 20,
              dropped: Arc::clone(&dropped),
            }));
            assert!(ttx.insert(row).unwrap().is_none());
            let removed = ttx.remove(&1u64).unwrap();
            drop(removed);
            assert!(!dropped.load(Ordering::SeqCst));
            let _ = ttx.commit();
          }));
          if res.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("arc-row-drop-boom")
            || !dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    "explicit-unwind-deferred-index-rows-unsync" => {
      #[derive(Debug)]
      struct ArcRowInner {
        id: u64,
        code: u64,
        tag: u64,
        dropped: Arc<AtomicBool>,
      }
      impl Drop for ArcRowInner {
        fn drop(&mut self) {
          self.dropped.store(true, Ordering::SeqCst);
          panic!("arc-row-drop-boom");
        }
      }

      #[derive(Debug, Clone)]
      struct ArcRow(Arc<ArcRowInner>);
      impl CheapClone for ArcRow {}

      struct ArcRowPk;
      impl PrimaryKey<ArcRow> for ArcRowPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &ArcRow) -> Self::Ref<'_> {
          &row.0.id
        }
      }

      struct ArcRowCode;
      impl KeyExtractor<ArcRow> for ArcRowCode {
        const NAME: &'static str = "arc.code";
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &ArcRow) -> Option<Self::Ref<'_>> {
          Some(&row.0.code)
        }
      }

      struct ArcRowTags;
      impl radex::MultiKeyExtractor<ArcRow> for ArcRowTags {
        const NAME: &'static str = "arc.tags";
        type Key = u64;
        type Ref<'a> = &'a u64;
        type Iter<'a> = core::iter::Once<&'a u64>;
        fn extract(row: &ArcRow) -> Self::Iter<'_> {
          core::iter::once(&row.0.tag)
        }
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = ArcRow, pk = ArcRowPk)]
      struct AllUnsyncIdx {
        uniq: unsync::UniqueIndex<ArcRow, ArcRowCode>,
        sec: unsync::SecondaryIndex<ArcRow, ArcRowCode>,
        multi: unsync::MultiIndex<ArcRow, ArcRowTags>,
      }

      #[derive(Clone, Schema)]
      struct IndexedUnsyncSchema {
        uniq_rows: unsync::Table<ArcRow, ArcRowPk, unsync::UniqueIndex<ArcRow, ArcRowCode>>,
        sec_rows: unsync::Table<ArcRow, ArcRowPk, unsync::SecondaryIndex<ArcRow, ArcRowCode>>,
        multi_rows: unsync::Table<ArcRow, ArcRowPk, unsync::MultiIndex<ArcRow, ArcRowTags>>,
        all_rows: unsync::Table<ArcRow, ArcRowPk, AllUnsyncIdx>,
      }

      struct ProbeOnUnwind {
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());

          let make_schema = || IndexedUnsyncSchema {
            uniq_rows: unsync::Table::with_indexes(unsync::UniqueIndex::new()),
            sec_rows: unsync::Table::with_indexes(unsync::SecondaryIndex::new()),
            multi_rows: unsync::Table::with_indexes(unsync::MultiIndex::new()),
            all_rows: unsync::Table::with_indexes(AllUnsyncIdx {
              uniq: unsync::UniqueIndex::new(),
              sec: unsync::SecondaryIndex::new(),
              multi: unsync::MultiIndex::new(),
            }),
          };

          let mut all_ok = true;
          for which in 0..4u8 {
            for do_commit in [false, true] {
              let db = unsync::Radex::new(make_schema());
              let dropped = Arc::new(AtomicBool::new(false));
              let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut tx = db.write();
                let row = ArcRow(Arc::new(ArcRowInner {
                  id: 1,
                  code: 10,
                  tag: 20,
                  dropped: Arc::clone(&dropped),
                }));
                let removed = match which {
                  0 => {
                    assert!(tx.uniq_rows.insert(row).unwrap().is_none());
                    tx.uniq_rows.remove(&1u64).unwrap()
                  }
                  1 => {
                    assert!(tx.sec_rows.insert(row).unwrap().is_none());
                    tx.sec_rows.remove(&1u64).unwrap()
                  }
                  2 => {
                    assert!(tx.multi_rows.insert(row).unwrap().is_none());
                    tx.multi_rows.remove(&1u64).unwrap()
                  }
                  _ => {
                    assert!(tx.all_rows.insert(row).unwrap().is_none());
                    tx.all_rows.remove(&1u64).unwrap()
                  }
                };
                drop(removed);
                assert!(!dropped.load(Ordering::SeqCst));
                if do_commit {
                  let _ = tx.commit();
                } else {
                  tx.abort();
                }
              }));
              let msg = res.err().and_then(|p| p.downcast_ref::<&str>().copied());
              if msg != Some("arc-row-drop-boom") || !dropped.load(Ordering::SeqCst) {
                all_ok = false;
              }
            }
          }

          let tbl = unsync::Table::<
            ArcRow,
            ArcRowPk,
            unsync::SecondaryIndex<ArcRow, ArcRowCode>,
          >::with_indexes(unsync::SecondaryIndex::new());
          let dropped = Arc::new(AtomicBool::new(false));
          let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            let row = ArcRow(Arc::new(ArcRowInner {
              id: 1,
              code: 10,
              tag: 20,
              dropped: Arc::clone(&dropped),
            }));
            assert!(ttx.insert(row).unwrap().is_none());
            let removed = ttx.remove(&1u64).unwrap();
            drop(removed);
            assert!(!dropped.load(Ordering::SeqCst));
            let _ = ttx.commit();
          }));
          if res.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("arc-row-drop-boom")
            || !dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    "explicit-unwind-derived-field-order-sync" => {
      #[derive(Clone, Schema)]
      struct SkipThenTableSync {
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
        rows: Table<NestedRow, NestedRowPk>,
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = NestedRow, pk = NestedRowPk)]
      struct SkipThenIdxSync {
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
        by_code: UniqueIndex<NestedRow, NestedRowCode>,
      }

      #[derive(Clone, Schema)]
      struct SkipThenIdxSchemaSync {
        rows: Table<NestedRow, NestedRowPk, SkipThenIdxSync>,
      }

      struct ProbeOnUnwind {
        next_id: Arc<AtomicUsize>,
        armed_id: Arc<AtomicUsize>,
        skip_dropped: Arc<AtomicBool>,
        row_dropped: Arc<AtomicBool>,
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let mut all_ok = true;

          // Order 1 (Schema): direct `#[radex(skip)]` panics BEFORE `TableTxn` row drops.
          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db1 = radex::sync::Radex::new(SkipThenTableSync {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&self.next_id),
              Arc::clone(&self.armed_id),
              Arc::clone(&self.skip_dropped),
            ),
            rows: Table::new(),
          });
          let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db1.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            self.armed_id.store(tx.skip_meta.id, Ordering::SeqCst);
            tx.abort();
          }));
          if res1.err().and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("skip-meta-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // Order 2 (Schema): `TableTxn` row panics BEFORE nested `inner.skip_meta`.
          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db2 = radex::sync::Radex::new(OuterSyncSchema {
            rows: Table::new(),
            inner: InnerSyncSchema {
              skip_meta: NestedSkipMeta::new(
                Arc::clone(&self.next_id),
                Arc::clone(&self.armed_id),
                Arc::clone(&self.skip_dropped),
              ),
            },
          });
          let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db2.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            self.armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
            tx.abort();
          }));
          if res2.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("row-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // Order 3 (TableIndex): direct `#[radex(skip)]` panics BEFORE `by_code` deferred row.
          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db3 = radex::sync::Radex::new(SkipThenIdxSchemaSync {
            rows: Table::with_indexes(SkipThenIdxSync {
              skip_meta: NestedSkipMeta::new(
                Arc::clone(&self.next_id),
                Arc::clone(&self.armed_id),
                Arc::clone(&self.skip_dropped),
              ),
              by_code: UniqueIndex::new(),
            }),
          });
          let res3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db3.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            let dirty_skip_id = self.next_id.load(Ordering::SeqCst) - 1;
            let mut displaced = tx
              .rows
              .insert(NestedRow {
                id: 1,
                code: 20,
                armed: false,
                dropped: Arc::clone(&self.row_dropped),
              })
              .unwrap()
              .expect("displaced primary row");
            displaced.armed = false;
            drop(displaced);
            self.armed_id.store(dirty_skip_id, Ordering::SeqCst);
            tx.abort();
          }));
          if res3.err().and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("skip-meta-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // Order 4 (TableIndex): `by_code` deferred row panics BEFORE nested `inner.skip_meta`.
          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db4 = radex::sync::Radex::new(OuterSyncIdxSchema {
            rows: Table::with_indexes(OuterSyncIdx {
              by_code: UniqueIndex::new(),
              inner: InnerSyncIdx {
                skip_meta: NestedSkipMeta::new(
                  Arc::clone(&self.next_id),
                  Arc::clone(&self.armed_id),
                  Arc::clone(&self.skip_dropped),
                ),
              },
            }),
          });
          let res4 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db4.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            let dirty_skip_id = self.next_id.load(Ordering::SeqCst) - 1;
            let mut displaced = tx
              .rows
              .insert(NestedRow {
                id: 1,
                code: 20,
                armed: false,
                dropped: Arc::clone(&self.row_dropped),
              })
              .unwrap()
              .expect("displaced primary row");
            displaced.armed = false;
            drop(displaced);
            self.armed_id.store(dirty_skip_id, Ordering::SeqCst);
            tx.abort();
          }));
          if res4.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("row-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          next_id: Arc::clone(&next_id),
          armed_id: Arc::clone(&armed_id),
          skip_dropped: Arc::clone(&skip_dropped),
          row_dropped: Arc::clone(&row_dropped),
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    "explicit-unwind-derived-field-order-unsync" => {
      #[derive(Clone, Schema)]
      struct SkipThenTableUnsync {
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
        rows: unsync::Table<NestedRow, NestedRowPk>,
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = NestedRow, pk = NestedRowPk)]
      struct SkipThenIdxUnsync {
        #[radex(skip)]
        skip_meta: NestedSkipMeta,
        by_code: unsync::UniqueIndex<NestedRow, NestedRowCode>,
      }

      #[derive(Clone, Schema)]
      struct SkipThenIdxSchemaUnsync {
        rows: unsync::Table<NestedRow, NestedRowPk, SkipThenIdxUnsync>,
      }

      struct ProbeOnUnwind {
        next_id: Arc<AtomicUsize>,
        armed_id: Arc<AtomicUsize>,
        skip_dropped: Arc<AtomicBool>,
        row_dropped: Arc<AtomicBool>,
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let mut all_ok = true;

          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db1 = unsync::Radex::new(SkipThenTableUnsync {
            skip_meta: NestedSkipMeta::new(
              Arc::clone(&self.next_id),
              Arc::clone(&self.armed_id),
              Arc::clone(&self.skip_dropped),
            ),
            rows: unsync::Table::new(),
          });
          let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db1.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            self.armed_id.store(tx.skip_meta.id, Ordering::SeqCst);
            tx.abort();
          }));
          if res1.err().and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("skip-meta-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db2 = unsync::Radex::new(OuterUnsyncSchema {
            rows: unsync::Table::new(),
            inner: InnerUnsyncSchema {
              skip_meta: NestedSkipMeta::new(
                Arc::clone(&self.next_id),
                Arc::clone(&self.armed_id),
                Arc::clone(&self.skip_dropped),
              ),
            },
          });
          let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db2.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            self.armed_id.store(tx.inner.skip_meta.id, Ordering::SeqCst);
            tx.abort();
          }));
          if res2.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("row-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db3 = unsync::Radex::new(SkipThenIdxSchemaUnsync {
            rows: unsync::Table::with_indexes(SkipThenIdxUnsync {
              skip_meta: NestedSkipMeta::new(
                Arc::clone(&self.next_id),
                Arc::clone(&self.armed_id),
                Arc::clone(&self.skip_dropped),
              ),
              by_code: unsync::UniqueIndex::new(),
            }),
          });
          let res3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db3.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            let dirty_skip_id = self.next_id.load(Ordering::SeqCst) - 1;
            let mut displaced = tx
              .rows
              .insert(NestedRow {
                id: 1,
                code: 20,
                armed: false,
                dropped: Arc::clone(&self.row_dropped),
              })
              .unwrap()
              .expect("displaced primary row");
            displaced.armed = false;
            drop(displaced);
            self.armed_id.store(dirty_skip_id, Ordering::SeqCst);
            tx.abort();
          }));
          if res3.err().and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("skip-meta-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.skip_dropped.store(false, Ordering::SeqCst);
          self.row_dropped.store(false, Ordering::SeqCst);
          self.armed_id.store(usize::MAX, Ordering::SeqCst);
          let db4 = unsync::Radex::new(OuterUnsyncIdxSchema {
            rows: unsync::Table::with_indexes(OuterUnsyncIdx {
              by_code: unsync::UniqueIndex::new(),
              inner: InnerUnsyncIdx {
                skip_meta: NestedSkipMeta::new(
                  Arc::clone(&self.next_id),
                  Arc::clone(&self.armed_id),
                  Arc::clone(&self.skip_dropped),
                ),
              },
            }),
          });
          let res4 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db4.write();
            assert!(
              tx.rows
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            let dirty_skip_id = self.next_id.load(Ordering::SeqCst) - 1;
            let mut displaced = tx
              .rows
              .insert(NestedRow {
                id: 1,
                code: 20,
                armed: false,
                dropped: Arc::clone(&self.row_dropped),
              })
              .unwrap()
              .expect("displaced primary row");
            displaced.armed = false;
            drop(displaced);
            self.armed_id.store(dirty_skip_id, Ordering::SeqCst);
            tx.abort();
          }));
          if res4.err().and_then(|p| p.downcast_ref::<&str>().copied()) != Some("row-drop-boom")
            || !self.skip_dropped.load(Ordering::SeqCst)
            || !self.row_dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          next_id: Arc::clone(&next_id),
          armed_id: Arc::clone(&armed_id),
          skip_dropped: Arc::clone(&skip_dropped),
          row_dropped: Arc::clone(&row_dropped),
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    "failed-table-commit-isolated-from-outer-abort-sync" => {
      struct ClonePanicMeta {
        armed: Arc<AtomicBool>,
      }

      impl Clone for ClonePanicMeta {
        fn clone(&self) -> Self {
          if self.armed.load(Ordering::SeqCst) {
            panic!("idx-commit-clone-boom");
          }
          Self {
            armed: Arc::clone(&self.armed),
          }
        }
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = NestedRow, pk = NestedRowPk)]
      struct CommitClonePanicSyncIdx {
        #[radex(skip)]
        meta: ClonePanicMeta,
        by_code: UniqueIndex<NestedRow, NestedRowCode>,
      }

      #[derive(Clone, Default, Schema)]
      struct EmptyHostSyncSchema {
        rows: Table<Row, RowId>,
      }

      struct InnerCommitCapture {
        row_dropped: Arc<AtomicBool>,
        inner_commit_ok: Arc<AtomicBool>,
      }

      impl Drop for InnerCommitCapture {
        fn drop(&mut self) {
          let clone_armed = Arc::new(AtomicBool::new(false));
          let tbl = Table::<NestedRow, NestedRowPk, CommitClonePanicSyncIdx>::with_indexes(
            CommitClonePanicSyncIdx {
              meta: ClonePanicMeta {
                armed: Arc::clone(&clone_armed),
              },
              by_code: UniqueIndex::new(),
            },
          );
          let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            assert!(
              ttx
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            clone_armed.store(true, Ordering::SeqCst);
            let _ = ttx.commit();
          }));
          if res.err().and_then(|p| p.downcast_ref::<&str>().copied())
            == Some("idx-commit-clone-boom")
          {
            self.inner_commit_ok.store(true, Ordering::SeqCst);
          }
        }
      }

      struct ProbeOnUnwind {
        row_dropped: Arc<AtomicBool>,
        inner_commit_ok: Arc<AtomicBool>,
        outer_abort_ok: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let db = radex::sync::Radex::<EmptyHostSyncSchema>::default();
          let cap = InnerCommitCapture {
            row_dropped: Arc::clone(&self.row_dropped),
            inner_commit_ok: Arc::clone(&self.inner_commit_ok),
          };
          let outer_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db.write();
            tx.defer(move || {
              drop(cap);
            });
            tx.abort();
          }));
          if outer_abort.is_ok() {
            self.outer_abort_ok.store(true, Ordering::SeqCst);
          }
        }
      }

      let inner_row_dropped = Arc::new(AtomicBool::new(false));
      let inner_commit_ok = Arc::new(AtomicBool::new(false));
      let outer_abort_ok = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          row_dropped: Arc::clone(&inner_row_dropped),
          inner_commit_ok: Arc::clone(&inner_commit_ok),
          outer_abort_ok: Arc::clone(&outer_abort_ok),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(inner_commit_ok.load(Ordering::SeqCst));
      assert!(inner_row_dropped.load(Ordering::SeqCst));
      assert!(outer_abort_ok.load(Ordering::SeqCst));
    }
    "failed-table-commit-isolated-from-outer-abort-unsync" => {
      struct ClonePanicMeta {
        armed: Arc<AtomicBool>,
      }

      impl Clone for ClonePanicMeta {
        fn clone(&self) -> Self {
          if self.armed.load(Ordering::SeqCst) {
            panic!("idx-commit-clone-boom");
          }
          Self {
            armed: Arc::clone(&self.armed),
          }
        }
      }

      #[derive(Clone, TableIndex)]
      #[radex(row = NestedRow, pk = NestedRowPk)]
      struct CommitClonePanicUnsyncIdx {
        #[radex(skip)]
        meta: ClonePanicMeta,
        by_code: unsync::UniqueIndex<NestedRow, NestedRowCode>,
      }

      #[derive(Clone, Default, Schema)]
      struct EmptyHostUnsyncSchema {
        rows: unsync::Table<Row, RowId>,
      }

      struct InnerCommitCapture {
        row_dropped: Arc<AtomicBool>,
        inner_commit_ok: Arc<AtomicBool>,
      }

      impl Drop for InnerCommitCapture {
        fn drop(&mut self) {
          let clone_armed = Arc::new(AtomicBool::new(false));
          let tbl =
            unsync::Table::<NestedRow, NestedRowPk, CommitClonePanicUnsyncIdx>::with_indexes(
              CommitClonePanicUnsyncIdx {
                meta: ClonePanicMeta {
                  armed: Arc::clone(&clone_armed),
                },
                by_code: unsync::UniqueIndex::new(),
              },
            );
          let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ttx = tbl.txn();
            assert!(
              ttx
                .insert(NestedRow {
                  id: 1,
                  code: 10,
                  armed: true,
                  dropped: Arc::clone(&self.row_dropped),
                })
                .unwrap()
                .is_none()
            );
            clone_armed.store(true, Ordering::SeqCst);
            let _ = ttx.commit();
          }));
          if res.err().and_then(|p| p.downcast_ref::<&str>().copied())
            == Some("idx-commit-clone-boom")
          {
            self.inner_commit_ok.store(true, Ordering::SeqCst);
          }
        }
      }

      struct ProbeOnUnwind {
        row_dropped: Arc<AtomicBool>,
        inner_commit_ok: Arc<AtomicBool>,
        outer_abort_ok: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let db = unsync::Radex::<EmptyHostUnsyncSchema>::default();
          let cap = InnerCommitCapture {
            row_dropped: Arc::clone(&self.row_dropped),
            inner_commit_ok: Arc::clone(&self.inner_commit_ok),
          };
          let outer_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db.write();
            tx.defer(move || {
              drop(cap);
            });
            tx.abort();
          }));
          if outer_abort.is_ok() {
            self.outer_abort_ok.store(true, Ordering::SeqCst);
          }
        }
      }

      let inner_row_dropped = Arc::new(AtomicBool::new(false));
      let inner_commit_ok = Arc::new(AtomicBool::new(false));
      let outer_abort_ok = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          row_dropped: Arc::clone(&inner_row_dropped),
          inner_commit_ok: Arc::clone(&inner_commit_ok),
          outer_abort_ok: Arc::clone(&outer_abort_ok),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(inner_commit_ok.load(Ordering::SeqCst));
      assert!(inner_row_dropped.load(Ordering::SeqCst));
      assert!(outer_abort_ok.load(Ordering::SeqCst));
    }
    "nested-table-in-table-explicit-abort-during-unwind-sync" => {
      #[derive(Debug)]
      struct BombRow {
        id: u64,
        armed: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
      }

      impl Clone for BombRow {
        fn clone(&self) -> Self {
          Self {
            id: self.id,
            armed: Arc::clone(&self.armed),
            dropped: Arc::clone(&self.dropped),
          }
        }
      }
      impl CheapClone for BombRow {}
      impl Drop for BombRow {
        fn drop(&mut self) {
          self.dropped.store(true, Ordering::SeqCst);
          if self.armed.load(Ordering::SeqCst) {
            panic!("nested-table-bomb");
          }
        }
      }

      struct BombPk;
      impl PrimaryKey<BombRow> for BombPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &BombRow) -> Self::Ref<'_> {
          &row.id
        }
      }

      #[derive(Clone)]
      struct OuterRow {
        id: u64,
        _inner: Table<BombRow, BombPk>,
      }
      impl core::fmt::Debug for OuterRow {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
          f.debug_struct("OuterRow").field("id", &self.id).finish()
        }
      }
      impl CheapClone for OuterRow {}

      struct OuterPk;
      impl PrimaryKey<OuterRow> for OuterPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &OuterRow) -> Self::Ref<'_> {
          &row.id
        }
      }

      #[derive(Clone, Default, Schema)]
      struct HostSyncSchema {
        rows: Table<Row, RowId>,
      }

      #[derive(Clone, Default, Schema)]
      struct NestedHostSyncSchema {
        nested: Table<OuterRow, OuterPk>,
      }

      struct ProbeOnUnwind {
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let mut all_ok = true;
          let make_outer_table = |armed: &Arc<AtomicBool>, dropped: &Arc<AtomicBool>| {
            let inner = Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(armed),
                  dropped: Arc::clone(dropped),
                })
                .unwrap()
                .is_none()
            );
            let inner = itx.commit();
            let outer = Table::<OuterRow, OuterPk>::new();
            let mut otx = outer.txn();
            assert!(
              otx
                .insert(OuterRow {
                  id: 1,
                  _inner: inner
                })
                .unwrap()
                .is_none()
            );
            otx.commit()
          };

          // 1. Explicit `Txn::abort()` with sole `Table<Table<Bomb, _>, _>` in uninvoked defer.
          let armed = Arc::new(AtomicBool::new(false));
          let dropped = Arc::new(AtomicBool::new(false));
          let outer_table = make_outer_table(&armed, &dropped);
          let db = radex::sync::Radex::<HostSyncSchema>::default();
          armed.store(true, Ordering::SeqCst);
          let res_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db.write();
            tx.defer(move || {
              drop(outer_table);
            });
            tx.abort();
          }));
          if res_abort
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // 2. Implicit `Drop` of `Txn` during outer unwind suppresses without aborting.
          let armed2 = Arc::new(AtomicBool::new(false));
          let dropped2 = Arc::new(AtomicBool::new(false));
          let outer_table2 = make_outer_table(&armed2, &dropped2);
          armed2.store(true, Ordering::SeqCst);
          {
            let mut tx = db.write();
            tx.defer(move || {
              drop(outer_table2);
            });
            drop(tx);
          }
          if !dropped2.load(Ordering::SeqCst) {
            all_ok = false;
          }

          // 3. Explicit `TableTxn::commit()` clearing sole `Table<Table<Bomb, _>, _>` during unwind.
          let armed3 = Arc::new(AtomicBool::new(false));
          let dropped3 = Arc::new(AtomicBool::new(false));
          let outer_table3 = make_outer_table(&armed3, &dropped3);
          let mut ttx = outer_table3.txn();
          assert_eq!(ttx.clear(), 1);
          drop(outer_table3);
          armed3.store(true, Ordering::SeqCst);
          let res_tcommit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ttx.commit();
          }));
          if res_tcommit
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped3.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // 4. Explicit `Txn::commit()` clearing nested table schema during unwind.
          let armed4 = Arc::new(AtomicBool::new(false));
          let dropped4 = Arc::new(AtomicBool::new(false));
          let inner4 = {
            let inner = Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(&armed4),
                  dropped: Arc::clone(&dropped4),
                })
                .unwrap()
                .is_none()
            );
            itx.commit()
          };
          let ndb = radex::sync::Radex::<NestedHostSyncSchema>::default();
          {
            let mut tx = ndb.write();
            assert!(
              tx.nested
                .insert(OuterRow {
                  id: 1,
                  _inner: inner4,
                })
                .unwrap()
                .is_none()
            );
            let _ = tx.commit();
          }
          armed4.store(true, Ordering::SeqCst);
          let res_commit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = ndb.write();
            assert_eq!(tx.nested.clear(), 1);
            let _ = tx.commit();
          }));
          if res_commit
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped4.load(Ordering::SeqCst)
            || !ndb.read().nested.is_empty()
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    "nested-table-in-table-explicit-abort-during-unwind-unsync" => {
      #[derive(Debug)]
      struct BombRow {
        id: u64,
        armed: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
      }

      impl Clone for BombRow {
        fn clone(&self) -> Self {
          Self {
            id: self.id,
            armed: Arc::clone(&self.armed),
            dropped: Arc::clone(&self.dropped),
          }
        }
      }
      impl CheapClone for BombRow {}
      impl Drop for BombRow {
        fn drop(&mut self) {
          self.dropped.store(true, Ordering::SeqCst);
          if self.armed.load(Ordering::SeqCst) {
            panic!("nested-table-bomb");
          }
        }
      }

      struct BombPk;
      impl PrimaryKey<BombRow> for BombPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &BombRow) -> Self::Ref<'_> {
          &row.id
        }
      }

      #[derive(Clone)]
      struct OuterRow {
        id: u64,
        _inner: unsync::Table<BombRow, BombPk>,
      }
      impl core::fmt::Debug for OuterRow {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
          f.debug_struct("OuterRow").field("id", &self.id).finish()
        }
      }
      impl CheapClone for OuterRow {}

      struct OuterPk;
      impl PrimaryKey<OuterRow> for OuterPk {
        type Key = u64;
        type Ref<'a> = &'a u64;
        fn extract(row: &OuterRow) -> Self::Ref<'_> {
          &row.id
        }
      }

      #[derive(Clone, Default, Schema)]
      struct HostUnsyncSchema {
        rows: unsync::Table<Row, RowId>,
      }

      #[derive(Clone, Default, Schema)]
      struct NestedHostUnsyncSchema {
        nested: unsync::Table<OuterRow, OuterPk>,
      }

      struct ProbeOnUnwind {
        passed: Arc<AtomicBool>,
      }

      impl Drop for ProbeOnUnwind {
        fn drop(&mut self) {
          assert!(std::thread::panicking());
          let mut all_ok = true;

          // 1. Explicit `Txn::abort()` with sole `unsync::Table<unsync::Table<Bomb, _>, _>` in defer.
          let armed = Arc::new(AtomicBool::new(false));
          let dropped = Arc::new(AtomicBool::new(false));
          let outer_table = {
            let inner = unsync::Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(&armed),
                  dropped: Arc::clone(&dropped),
                })
                .unwrap()
                .is_none()
            );
            let inner = itx.commit();
            let outer = unsync::Table::<OuterRow, OuterPk>::new();
            let mut otx = outer.txn();
            assert!(
              otx
                .insert(OuterRow {
                  id: 1,
                  _inner: inner
                })
                .unwrap()
                .is_none()
            );
            otx.commit()
          };
          let db = unsync::Radex::<HostUnsyncSchema>::default();
          armed.store(true, Ordering::SeqCst);
          let res_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = db.write();
            tx.defer(move || {
              drop(outer_table);
            });
            tx.abort();
          }));
          if res_abort
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // 2. Implicit `Drop` of `Txn` during outer unwind suppresses without aborting.
          let armed2 = Arc::new(AtomicBool::new(false));
          let dropped2 = Arc::new(AtomicBool::new(false));
          let outer_table2 = {
            let inner = unsync::Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(&armed2),
                  dropped: Arc::clone(&dropped2),
                })
                .unwrap()
                .is_none()
            );
            let inner = itx.commit();
            let outer = unsync::Table::<OuterRow, OuterPk>::new();
            let mut otx = outer.txn();
            assert!(
              otx
                .insert(OuterRow {
                  id: 1,
                  _inner: inner
                })
                .unwrap()
                .is_none()
            );
            otx.commit()
          };
          armed2.store(true, Ordering::SeqCst);
          {
            let mut tx = db.write();
            tx.defer(move || {
              drop(outer_table2);
            });
            drop(tx);
          }
          if !dropped2.load(Ordering::SeqCst) {
            all_ok = false;
          }

          // 3. Explicit `TableTxn::commit()` clearing sole nested unsync table during unwind.
          let armed3 = Arc::new(AtomicBool::new(false));
          let dropped3 = Arc::new(AtomicBool::new(false));
          let outer_table3 = {
            let inner = unsync::Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(&armed3),
                  dropped: Arc::clone(&dropped3),
                })
                .unwrap()
                .is_none()
            );
            let inner = itx.commit();
            let outer = unsync::Table::<OuterRow, OuterPk>::new();
            let mut otx = outer.txn();
            assert!(
              otx
                .insert(OuterRow {
                  id: 1,
                  _inner: inner
                })
                .unwrap()
                .is_none()
            );
            otx.commit()
          };
          let mut ttx = outer_table3.txn();
          assert_eq!(ttx.clear(), 1);
          drop(outer_table3);
          armed3.store(true, Ordering::SeqCst);
          let res_tcommit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ttx.commit();
          }));
          if res_tcommit
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped3.load(Ordering::SeqCst)
          {
            all_ok = false;
          }

          // 4. Explicit `Txn::commit()` clearing nested unsync table schema during unwind.
          let armed4 = Arc::new(AtomicBool::new(false));
          let dropped4 = Arc::new(AtomicBool::new(false));
          let inner4 = {
            let inner = unsync::Table::<BombRow, BombPk>::new();
            let mut itx = inner.txn();
            assert!(
              itx
                .insert(BombRow {
                  id: 1,
                  armed: Arc::clone(&armed4),
                  dropped: Arc::clone(&dropped4),
                })
                .unwrap()
                .is_none()
            );
            itx.commit()
          };
          let ndb = unsync::Radex::<NestedHostUnsyncSchema>::default();
          {
            let mut tx = ndb.write();
            assert!(
              tx.nested
                .insert(OuterRow {
                  id: 1,
                  _inner: inner4,
                })
                .unwrap()
                .is_none()
            );
            let _ = tx.commit();
          }
          armed4.store(true, Ordering::SeqCst);
          let res_commit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut tx = ndb.write();
            assert_eq!(tx.nested.clear(), 1);
            let _ = tx.commit();
          }));
          if res_commit
            .err()
            .and_then(|p| p.downcast_ref::<&str>().copied())
            != Some("nested-table-bomb")
            || !dropped4.load(Ordering::SeqCst)
            || !ndb.snapshot().nested.is_empty()
          {
            all_ok = false;
          }

          self.passed.store(all_ok, Ordering::SeqCst);
        }
      }

      let passed = Arc::new(AtomicBool::new(false));
      let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _probe = ProbeOnUnwind {
          passed: Arc::clone(&passed),
        };
        panic!("outer-unwind");
      }));
      assert_eq!(
        outer.err().and_then(|p| p.downcast_ref::<&str>().copied()),
        Some("outer-unwind")
      );
      assert!(passed.load(Ordering::SeqCst));
    }
    other => panic!("unexpected nested teardown mode: {other}"),
  }
}

#[cfg(feature = "std")]
#[test]
fn nested_derived_schema_and_table_index_teardown_isolated() {
  use core::sync::atomic::{AtomicBool, Ordering};
  use std::sync::Arc;

  for mode in [
    "sync-schema-commit",
    "sync-schema-abort",
    "unsync-schema-commit",
    "unsync-schema-abort",
    "sync-index-commit",
    "sync-index-abort",
    "unsync-index-commit",
    "unsync-index-abort",
    "standalone-schema-txn",
    "sync-index-free-base-drop",
    "unsync-index-free-base-drop",
    "tls-teardown-nested-derived",
    "standalone-table-copy-row-composite-idx-sync",
    "standalone-table-copy-row-composite-idx-unsync",
    "sync-skip-snapshot-abort-and-drop",
    "unsync-skip-snapshot-abort-and-drop",
    "sync-defer-capture-snapshot-abort-and-drop",
    "unsync-defer-capture-snapshot-abort-and-drop",
    "explicit-ops-during-unwind-sync",
    "explicit-ops-during-unwind-unsync",
    "explicit-unwind-deferred-index-rows-sync",
    "explicit-unwind-deferred-index-rows-unsync",
    "explicit-unwind-derived-field-order-sync",
    "explicit-unwind-derived-field-order-unsync",
    "failed-table-commit-isolated-from-outer-abort-sync",
    "failed-table-commit-isolated-from-outer-abort-unsync",
    "nested-table-in-table-explicit-abort-during-unwind-sync",
    "nested-table-in-table-explicit-abort-during-unwind-unsync",
  ] {
    run_nested_derived_teardown_mode(mode);
  }

  // Verify failed derived `Schema::begin` and `TableIndex::begin` leave zero orphaned active
  // scopes on the current thread so subsequent standalone `TableTxn` drops still unwind normally.
  {
    struct PanicOnCloneField;
    impl Clone for PanicOnCloneField {
      fn clone(&self) -> Self {
        panic!("begin-clone-boom");
      }
    }

    #[derive(Clone, TableIndex)]
    #[radex(row = Row, pk = RowId)]
    struct FailingBeginIdx {
      #[radex(skip)]
      bad: PanicOnCloneField,
      code: UniqueIndex<Row, RowCode>,
    }

    #[derive(Clone, Schema)]
    struct FailingBeginSchema {
      #[radex(skip)]
      bad: PanicOnCloneField,
      rows: Table<Row, RowId>,
    }

    let bad_idx = FailingBeginIdx {
      bad: PanicOnCloneField,
      code: UniqueIndex::new(),
    };
    assert_eq!(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = <FailingBeginIdx as TableIndex<Row, RowId>>::begin(&bad_idx);
      }))
      .err()
      .and_then(|p| p.downcast_ref::<&str>().copied()),
      Some("begin-clone-boom")
    );

    let bad_schema = FailingBeginSchema {
      bad: PanicOnCloneField,
      rows: Table::new(),
    };
    assert_eq!(
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = <FailingBeginSchema as Schema>::begin(&bad_schema);
      }))
      .err()
      .and_then(|p| p.downcast_ref::<&str>().copied()),
      Some("begin-clone-boom")
    );

    #[derive(Debug)]
    struct AfterBeginRow {
      id: u64,
    }
    impl Clone for AfterBeginRow {
      fn clone(&self) -> Self {
        Self { id: self.id }
      }
    }
    impl CheapClone for AfterBeginRow {}
    impl Drop for AfterBeginRow {
      fn drop(&mut self) {
        panic!("after-failed-begin-boom");
      }
    }
    struct AfterBeginPk;
    impl PrimaryKey<AfterBeginRow> for AfterBeginPk {
      type Key = u64;
      type Ref<'a> = &'a u64;
      fn extract(row: &AfterBeginRow) -> Self::Ref<'_> {
        &row.id
      }
    }

    let tbl = Table::<AfterBeginRow, AfterBeginPk>::new();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut t = tbl.txn();
      assert!(t.insert(AfterBeginRow { id: 1 }).unwrap().is_none());
      drop(t);
    }));
    assert_eq!(
      res.err().and_then(|p| p.downcast_ref::<&str>().copied()),
      Some("after-failed-begin-boom")
    );
  }

  // Verify reentrant explicit `abort()` inside a `#[radex(skip)]` destructor propagates at its own
  // call boundary on both sync and unsync backends without transferring its panic to the outer
  // transaction.
  {
    struct PanicCapture;
    impl Drop for PanicCapture {
      fn drop(&mut self) {
        panic!("inner-abort-capture-boom");
      }
    }

    #[derive(Clone, Default, Schema)]
    struct EmptyInnerSchema {
      rows: Table<Row, RowId>,
    }

    #[derive(Clone, Default, Schema)]
    struct EmptyInnerUnsyncSchema {
      rows: unsync::Table<Row, RowId>,
    }

    struct ReentrantAbortSkip {
      active: bool,
      sync_abort_caught: Arc<AtomicBool>,
      unsync_abort_caught: Arc<AtomicBool>,
    }

    impl Clone for ReentrantAbortSkip {
      fn clone(&self) -> Self {
        Self {
          active: false,
          sync_abort_caught: Arc::clone(&self.sync_abort_caught),
          unsync_abort_caught: Arc::clone(&self.unsync_abort_caught),
        }
      }
    }

    impl Drop for ReentrantAbortSkip {
      fn drop(&mut self) {
        if !self.active {
          return;
        }
        let other_sync = radex::sync::Radex::<EmptyInnerSchema>::default();
        let sync_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx2 = other_sync.write();
          let cap = PanicCapture;
          tx2.defer(move || {
            drop(cap);
          });
          tx2.abort();
        }));
        if sync_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied())
          == Some("inner-abort-capture-boom")
        {
          self.sync_abort_caught.store(true, Ordering::SeqCst);
        }

        let other_unsync = unsync::Radex::<EmptyInnerUnsyncSchema>::default();
        let unsync_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
          let mut tx2 = other_unsync.write();
          let cap = PanicCapture;
          tx2.defer(move || {
            drop(cap);
          });
          tx2.abort();
        }));
        if unsync_res
          .err()
          .and_then(|p| p.downcast_ref::<&str>().copied())
          == Some("inner-abort-capture-boom")
        {
          self.unsync_abort_caught.store(true, Ordering::SeqCst);
        }
      }
    }

    #[derive(Clone, Schema)]
    struct OuterReentrantAbortSchema {
      #[radex(skip)]
      meta: ReentrantAbortSkip,
      rows: Table<Row, RowId>,
    }

    #[derive(Clone, Schema)]
    struct OuterReentrantAbortUnsyncSchema {
      #[radex(skip)]
      meta: ReentrantAbortSkip,
      rows: unsync::Table<Row, RowId>,
    }

    let sync_caught = Arc::new(AtomicBool::new(false));
    let unsync_caught = Arc::new(AtomicBool::new(false));
    let db_sync = radex::sync::Radex::new(OuterReentrantAbortSchema {
      meta: ReentrantAbortSkip {
        active: false,
        sync_abort_caught: Arc::clone(&sync_caught),
        unsync_abort_caught: Arc::clone(&unsync_caught),
      },
      rows: Table::new(),
    });
    {
      let mut tx = db_sync.write();
      tx.meta.active = true;
      let _ = tx.commit();
    }
    assert!(sync_caught.load(Ordering::SeqCst));
    assert!(unsync_caught.load(Ordering::SeqCst));

    let sync_caught_u = Arc::new(AtomicBool::new(false));
    let unsync_caught_u = Arc::new(AtomicBool::new(false));
    let db_unsync = unsync::Radex::new(OuterReentrantAbortUnsyncSchema {
      meta: ReentrantAbortSkip {
        active: false,
        sync_abort_caught: Arc::clone(&sync_caught_u),
        unsync_abort_caught: Arc::clone(&unsync_caught_u),
      },
      rows: unsync::Table::new(),
    });
    {
      let mut tx = db_unsync.write();
      tx.meta.active = true;
      let _ = tx.commit();
    }
    assert!(sync_caught_u.load(Ordering::SeqCst));
    assert!(unsync_caught_u.load(Ordering::SeqCst));
  }

  // Verify pausing the outer drop scope preserves normal panic delivery for a standalone
  // `TableTxn` dropped inside a user `Row::drop` callback.
  #[derive(Debug)]
  struct InnerPanicRow {
    id: u64,
  }
  impl Clone for InnerPanicRow {
    fn clone(&self) -> Self {
      Self { id: self.id }
    }
  }
  impl CheapClone for InnerPanicRow {}
  impl Drop for InnerPanicRow {
    fn drop(&mut self) {
      panic!("inner-standalone-boom");
    }
  }
  struct InnerPanicPk;
  impl PrimaryKey<InnerPanicRow> for InnerPanicPk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &InnerPanicRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  #[derive(Debug)]
  struct OuterProbeRow {
    id: u64,
    inner_caught: Arc<AtomicBool>,
  }
  impl Clone for OuterProbeRow {
    fn clone(&self) -> Self {
      Self {
        id: self.id,
        inner_caught: Arc::clone(&self.inner_caught),
      }
    }
  }
  impl CheapClone for OuterProbeRow {}
  impl Drop for OuterProbeRow {
    fn drop(&mut self) {
      let inner_table = Table::<InnerPanicRow, InnerPanicPk>::new();
      let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut t = inner_table.txn();
        assert!(t.insert(InnerPanicRow { id: 1 }).unwrap().is_none());
        drop(t);
      }));
      if res.err().and_then(|p| p.downcast_ref::<&str>().copied()) == Some("inner-standalone-boom")
      {
        self.inner_caught.store(true, Ordering::SeqCst);
      }
    }
  }
  struct OuterProbePk;
  impl PrimaryKey<OuterProbeRow> for OuterProbePk {
    type Key = u64;
    type Ref<'a> = &'a u64;
    fn extract(row: &OuterProbeRow) -> Self::Ref<'_> {
      &row.id
    }
  }

  #[derive(Clone, Schema)]
  struct OuterProbeSchema {
    rows: Table<OuterProbeRow, OuterProbePk>,
  }

  let inner_caught = Arc::new(AtomicBool::new(false));
  let db = radex::sync::Radex::new(OuterProbeSchema { rows: Table::new() });
  {
    let mut tx = db.write();
    assert!(
      tx.rows
        .insert(OuterProbeRow {
          id: 1,
          inner_caught: Arc::clone(&inner_caught),
        })
        .unwrap()
        .is_none()
    );
    assert_eq!(tx.rows.clear(), 1);
    let _ = tx.commit();
  }
  assert!(inner_caught.load(Ordering::SeqCst));
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn nested_derived_schema_and_table_index_teardown_subprocess() {
  const CHILD_ENV: &str = "RADEX_NESTED_DERIVE_TEARDOWN_MODE";

  if let Ok(mode) = std::env::var(CHILD_ENV) {
    run_nested_derived_teardown_mode(&mode);
    return;
  }

  let exe = std::env::current_exe().expect("test binary path");
  for mode in [
    "sync-schema-commit",
    "sync-schema-abort",
    "unsync-schema-commit",
    "unsync-schema-abort",
    "sync-index-commit",
    "sync-index-abort",
    "unsync-index-commit",
    "unsync-index-abort",
    "standalone-schema-txn",
    "sync-index-free-base-drop",
    "unsync-index-free-base-drop",
    "tls-teardown-nested-derived",
    "standalone-table-copy-row-composite-idx-sync",
    "standalone-table-copy-row-composite-idx-unsync",
    "sync-skip-snapshot-abort-and-drop",
    "unsync-skip-snapshot-abort-and-drop",
    "sync-defer-capture-snapshot-abort-and-drop",
    "unsync-defer-capture-snapshot-abort-and-drop",
    "explicit-ops-during-unwind-sync",
    "explicit-ops-during-unwind-unsync",
    "explicit-unwind-deferred-index-rows-sync",
    "explicit-unwind-deferred-index-rows-unsync",
    "explicit-unwind-derived-field-order-sync",
    "explicit-unwind-derived-field-order-unsync",
    "failed-table-commit-isolated-from-outer-abort-sync",
    "failed-table-commit-isolated-from-outer-abort-unsync",
    "nested-table-in-table-explicit-abort-during-unwind-sync",
    "nested-table-in-table-explicit-abort-during-unwind-unsync",
  ] {
    let output = std::process::Command::new(&exe)
      .arg("--exact")
      .arg("nested_derived_schema_and_table_index_teardown_subprocess")
      .env(CHILD_ENV, mode)
      .output()
      .expect("spawn nested derived teardown subprocess");
    assert!(
      output.status.success(),
      "mode={mode} failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
      output.status,
      String::from_utf8_lossy(&output.stdout),
      String::from_utf8_lossy(&output.stderr),
    );
  }
}
