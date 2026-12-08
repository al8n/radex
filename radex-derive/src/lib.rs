//! Derive macros for [`radex`](https://docs.rs/radex): `#[derive(Schema)]` and
//! `#[derive(TableIndex)]`.

#![deny(missing_docs)]

use proc_macro::TokenStream;
use quote::quote_spanned;
use syn::{DeriveInput, parse_macro_input};

/// Derives `radex::Schema` and generates the companion transaction struct for a multi-table
/// database schema struct.
#[proc_macro_derive(Schema, attributes(radex))]
pub fn derive_schema(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  let span = input.ident.span();
  quote_spanned! { span =>
    compile_error!("`#[derive(Schema)]` is not implemented yet");
  }
  .into()
}

/// Derives `radex::TableIndex` and generates the companion transaction struct for a named
/// secondary index container struct.
#[proc_macro_derive(TableIndex, attributes(radex))]
pub fn derive_table_index(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  let span = input.ident.span();
  quote_spanned! { span =>
    compile_error!("`#[derive(TableIndex)]` is not implemented yet");
  }
  .into()
}
