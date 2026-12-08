//! Derive macros for [`radex`](https://docs.rs/radex): `#[derive(Schema)]` and
//! `#[derive(IndexSet)]`.

#![deny(missing_docs)]

use proc_macro::TokenStream;
use quote::quote_spanned;
use syn::{DeriveInput, parse_macro_input};

/// Derives `radex::Schema` and generates the companion lazy transaction struct for a multi-table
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

/// Derives `radex::IndexSet` and generates the companion transaction struct for a named secondary
/// index container struct.
#[proc_macro_derive(IndexSet, attributes(radex))]
pub fn derive_index_set(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  let span = input.ident.span();
  quote_spanned! { span =>
    compile_error!("`#[derive(IndexSet)]` is not implemented yet");
  }
  .into()
}
