#![doc = include_str!("../README.md")]
#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

mod error;
mod index;
mod key;
mod schema;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod sync;
mod table;
pub mod unsync;

pub use among::{self, Among};
pub use error::Error;
pub use index::{
  IndexSet, KeyExtractor, MultiIndex, MultiIndexTxn, MultiKeyExtractor, PrimaryKey, SecondaryIndex,
  SecondaryIndexTxn, UniqueIndex, UniqueIndexTxn,
};
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
pub use iradix::RuntimeLite;
#[cfg(feature = "smol")]
#[cfg_attr(docsrs, doc(cfg(feature = "smol")))]
pub use iradix::SmolRuntime;
#[cfg(feature = "tokio")]
#[cfg_attr(docsrs, doc(cfg(feature = "tokio")))]
pub use iradix::TokioRuntime;
#[cfg(feature = "watch")]
#[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
pub use iradix::sync::Watch;
pub use iradix::{self, RadixKey};
pub use key::{OwnedKey, PairComp, PairKey, PairKeyIter};
#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use radex_derive::{IndexSet, Schema};
pub use schema::Schema;
pub use table::{LazyTableTxn, Table, TableTxn};
