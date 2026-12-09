use core::fmt;

/// Error payload indicating a unique secondary index constraint was violated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UniqueViolation {
  index: &'static str,
}

impl UniqueViolation {
  /// Creates a new `UniqueViolation` for the named `index`.
  #[inline]
  pub const fn new(index: &'static str) -> Self {
    Self { index }
  }

  /// Returns the name of the index that rejected the write.
  #[inline]
  pub const fn index(&self) -> &'static str {
    self.index
  }
}

impl fmt::Display for UniqueViolation {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "unique constraint violation on index `{}`", self.index)
  }
}

impl core::error::Error for UniqueViolation {}

/// Error payload indicating a required (non-optional) index key could not be extracted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MissingKey {
  index: &'static str,
}

impl MissingKey {
  /// Creates a new `MissingKey` for the named `index`.
  #[inline]
  pub const fn new(index: &'static str) -> Self {
    Self { index }
  }

  /// Returns the name of the index missing a required key.
  #[inline]
  pub const fn index(&self) -> &'static str {
    self.index
  }
}

impl fmt::Display for MissingKey {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "missing required key for index `{}`", self.index)
  }
}

impl core::error::Error for MissingKey {}

/// Errors returned by [`radex`](crate) index validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Error {
  /// A unique index constraint was violated by a conflicting row.
  UniqueViolation(UniqueViolation),
  /// A required (non-optional) index key could not be extracted from the row.
  MissingKey(MissingKey),
}

impl Error {
  /// Creates a [`UniqueViolation`](Self::UniqueViolation) error for `index`.
  #[inline]
  pub const fn unique_violation(index: &'static str) -> Self {
    Self::UniqueViolation(UniqueViolation::new(index))
  }

  /// Creates a [`MissingKey`](Self::MissingKey) error for `index`.
  #[inline]
  pub const fn missing_key(index: &'static str) -> Self {
    Self::MissingKey(MissingKey::new(index))
  }

  /// Returns the name of the index that produced this error.
  #[inline]
  pub const fn index(&self) -> &'static str {
    match self {
      Self::UniqueViolation(err) => err.index(),
      Self::MissingKey(err) => err.index(),
    }
  }

  /// Returns `true` if this error is a [`UniqueViolation`](Self::UniqueViolation).
  #[inline]
  pub const fn is_unique_violation(&self) -> bool {
    matches!(self, Self::UniqueViolation(_))
  }

  /// Returns `true` if this error is a [`MissingKey`](Self::MissingKey).
  #[inline]
  pub const fn is_missing_key(&self) -> bool {
    matches!(self, Self::MissingKey(_))
  }

  /// Extracts the [`UniqueViolation`] payload if this error is a unique violation.
  #[inline]
  pub const fn try_unwrap_unique_violation(self) -> Option<UniqueViolation> {
    match self {
      Self::UniqueViolation(err) => Some(err),
      Self::MissingKey(_) => None,
    }
  }

  /// Extracts the [`MissingKey`] payload if this error is a missing-key error.
  #[inline]
  pub const fn try_unwrap_missing_key(self) -> Option<MissingKey> {
    match self {
      Self::MissingKey(err) => Some(err),
      Self::UniqueViolation(_) => None,
    }
  }
}

impl From<UniqueViolation> for Error {
  #[inline]
  fn from(err: UniqueViolation) -> Self {
    Self::UniqueViolation(err)
  }
}

impl From<MissingKey> for Error {
  #[inline]
  fn from(err: MissingKey) -> Self {
    Self::MissingKey(err)
  }
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::UniqueViolation(err) => fmt::Display::fmt(err, f),
      Self::MissingKey(err) => fmt::Display::fmt(err, f),
    }
  }
}

impl core::error::Error for Error {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::UniqueViolation(err) => Some(err),
      Self::MissingKey(err) => Some(err),
    }
  }
}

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
  pub const fn kind(&self) -> Error {
    self.kind
  }

  /// Borrows the rejected row.
  #[inline]
  pub const fn row(&self) -> &Row {
    &self.row
  }

  /// Mutably borrows the rejected row.
  #[inline]
  pub const fn row_mut(&mut self) -> &mut Row {
    &mut self.row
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
