use core::fmt;

/// Errors returned by [`radex`](crate) table and index mutations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
  /// A unique index constraint was violated by a conflicting row.
  UniqueViolation {
    /// Name of the index that rejected the write.
    index: &'static str,
  },
  /// A required (non-optional) index key could not be extracted from the row.
  MissingKey {
    /// Name of the index missing a key.
    index: &'static str,
  },
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::UniqueViolation { index } => {
        write!(f, "unique constraint violation on index `{index}`")
      }
      Self::MissingKey { index } => {
        write!(f, "missing required key for index `{index}`")
      }
    }
  }
}

impl core::error::Error for Error {}
