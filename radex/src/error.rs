use core::fmt;

/// Errors returned by [`radex`](crate) index validation.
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

/// Error returned by [`TableTxn::insert`](crate::TableTxn::insert) when index validation fails,
/// returning ownership of the rejected row to the caller without cloning or rebuilding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertError<Row> {
  row: Row,
  kind: Error,
}

impl<Row> InsertError<Row> {
  /// Creates a new `InsertError` pairing the rejected `row` with the validation `kind`.
  #[inline]
  pub const fn new(row: Row, kind: Error) -> Self {
    Self { row, kind }
  }

  /// Returns the underlying validation error kind.
  #[inline]
  pub const fn kind(&self) -> &Error {
    &self.kind
  }

  /// Borrows the rejected row.
  #[inline]
  pub const fn row(&self) -> &Row {
    &self.row
  }

  /// Consumes the error and returns the rejected row.
  #[inline]
  pub fn into_row(self) -> Row {
    self.row
  }

  /// Consumes the error and returns `(row, kind)`.
  #[inline]
  pub fn into_parts(self) -> (Row, Error) {
    (self.row, self.kind)
  }
}

impl<Row> fmt::Display for InsertError<Row> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.kind, f)
  }
}

impl<Row: fmt::Debug> core::error::Error for InsertError<Row> {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    Some(&self.kind)
  }
}
