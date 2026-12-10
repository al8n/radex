#![doc = include_str!("../README.md")]
#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

#[cfg(not(any(feature = "std", test)))]
extern crate alloc as std;

#[cfg(any(feature = "std", test))]
extern crate std;

mod bucket;
mod error;
mod index;
mod key;
mod schema;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod sync;
mod table;
pub mod unsync;
#[cfg(feature = "watch")]
mod watch;

pub use bucket::{Bucket, BucketIter};
pub use cheap_clone::{self, CheapClone};
pub use error::{Error, InsertError, MissingKey, UniqueViolation};
pub use index::{
  KeyExtractor, MultiIndex, MultiIndexTxn, MultiKeyExtractor, PrimaryKey, SecondaryIndex,
  SecondaryIndexTxn, TableIndex, UniqueIndex, UniqueIndexTxn,
};
#[cfg(feature = "smol")]
#[cfg_attr(docsrs, doc(cfg(feature = "smol")))]
pub use iradix::SmolRuntime;
#[cfg(feature = "tokio")]
#[cfg_attr(docsrs, doc(cfg(feature = "tokio")))]
pub use iradix::TokioRuntime;
#[cfg(feature = "watch")]
#[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
pub use iradix::sync::{Changed, Watch};
pub use iradix::{self, RadixKey};
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
pub use iradix::{RuntimeLite, sync::ChangedTimeout};
pub use key::{OwnedKey, QueryKey};
#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use radex_derive::{Schema, TableIndex};
pub use schema::{Schema, SchemaTable};
pub use table::{Table, TableTxn};
#[cfg(feature = "future")]
#[cfg_attr(docsrs, doc(cfg(feature = "future")))]
pub use watch::WatchSetChangedTimeout;
#[cfg(feature = "watch")]
#[cfg_attr(docsrs, doc(cfg(feature = "watch")))]
pub use watch::{WatchSet, WatchSetChanged, Watched};

#[doc(hidden)]
#[allow(missing_docs)]
pub mod __private {
  pub use cheap_clone::CheapClone;
  pub use core::{self, clone::Clone};

  pub use crate::{
    error::Error,
    index::{PrimaryKey, TableIndex},
    schema::{Schema, SchemaTable},
  };
}

/// Executes post-commit deferred callbacks in LIFO order, ensuring remaining callbacks still run
/// even if a prior post-publication step or an earlier callback panicked.
#[cfg(feature = "std")]
pub(crate) fn run_deferred_lifo<F>(
  mut deferred: std::vec::Vec<F>,
  invoke: fn(F),
  mut first_panic: Option<std::boxed::Box<dyn core::any::Any + Send>>,
) {
  while let Some(f) = deferred.pop() {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| invoke(f)))
      && first_panic.is_none()
    {
      first_panic = Some(payload);
    }
  }
  if let Some(payload) = first_panic {
    std::panic::resume_unwind(payload);
  }
}

/// Drop guard that drains post-commit deferred callbacks in LIFO order on `no_std + alloc`,
/// ensuring remaining callbacks still execute if post-publication cleanup or an earlier callback
/// unwinds.
#[cfg(not(feature = "std"))]
pub(crate) struct DeferredLifoGuard<F> {
  deferred: std::vec::Vec<F>,
  invoke: fn(F),
}

#[cfg(not(feature = "std"))]
impl<F> DeferredLifoGuard<F> {
  #[inline]
  pub(crate) const fn new(deferred: std::vec::Vec<F>, invoke: fn(F)) -> Self {
    Self { deferred, invoke }
  }

  #[inline]
  pub(crate) fn run(mut self) {
    while let Some(f) = self.deferred.pop() {
      (self.invoke)(f);
    }
  }
}

#[cfg(not(feature = "std"))]
impl<F> Drop for DeferredLifoGuard<F> {
  fn drop(&mut self) {
    while let Some(f) = self.deferred.pop() {
      (self.invoke)(f);
    }
  }
}
