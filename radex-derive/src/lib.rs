//! Derive macros for [`radex`](https://docs.rs/radex): `#[derive(Schema)]` and
//! `#[derive(TableIndex)]`.

#![deny(missing_docs)]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
  Attribute, Data, DeriveInput, Error, Field, Fields, Ident, LitStr, Path, Token, Type, Visibility,
  WherePredicate, meta::ParseNestedMeta, parse::ParseStream, parse_macro_input, parse_quote,
  punctuated::Punctuated,
};

fn default_crate_path() -> Path {
  parse_quote!(::radex)
}

fn parse_crate_path(input: ParseStream<'_>) -> syn::Result<Path> {
  if input.peek(LitStr) {
    let lit: LitStr = input.parse()?;
    lit.parse::<Path>()
  } else {
    input.parse::<Path>()
  }
}

fn parse_ident(input: ParseStream<'_>) -> syn::Result<Ident> {
  if input.peek(LitStr) {
    let lit: LitStr = input.parse()?;
    lit.parse::<Ident>()
  } else {
    input.parse::<Ident>()
  }
}

fn parse_visibility(input: ParseStream<'_>) -> syn::Result<Visibility> {
  if input.peek(LitStr) {
    let lit: LitStr = input.parse()?;
    if lit.value().trim() == "private" {
      Ok(Visibility::Inherited)
    } else {
      lit.parse::<Visibility>()
    }
  } else if input.peek(Token![pub]) {
    input.parse::<Visibility>()
  } else if input.peek(Ident) {
    let ident: Ident = input.parse()?;
    if ident == "private" {
      Ok(Visibility::Inherited)
    } else {
      Err(Error::new_spanned(
        ident,
        "expected visibility (`pub`, `pub(crate)`, `pub(super)`, `private`, or \"\")",
      ))
    }
  } else {
    Err(input.error("expected visibility (`pub`, `pub(crate)`, `pub(super)`, `private`, or \"\")"))
  }
}

fn parse_where_predicates(
  input: ParseStream<'_>,
) -> syn::Result<Punctuated<WherePredicate, Token![,]>> {
  let lit: LitStr = input.parse()?;
  lit.parse_with(Punctuated::<WherePredicate, Token![,]>::parse_terminated)
}

#[derive(Default)]
struct TxnConfig {
  name: Option<Ident>,
  vis: Option<Visibility>,
  fields_vis: Option<Visibility>,
}

fn parse_txn_attr(meta: &ParseNestedMeta<'_>, cfg: &mut TxnConfig) -> syn::Result<()> {
  if meta.input.peek(Token![=]) {
    let val = meta.value()?;
    cfg.name = Some(parse_ident(val)?);
    Ok(())
  } else {
    meta.parse_nested_meta(|nested| {
      if nested.path.is_ident("name") {
        let val = nested.value()?;
        cfg.name = Some(parse_ident(val)?);
        Ok(())
      } else if nested.path.is_ident("vis") {
        let val = nested.value()?;
        cfg.vis = Some(parse_visibility(val)?);
        Ok(())
      } else if nested.path.is_ident("fields") {
        let val = nested.value()?;
        cfg.fields_vis = Some(parse_visibility(val)?);
        Ok(())
      } else {
        Err(nested.error("expected `name = ...`, `vis = ...`, or `fields = ...`"))
      }
    })
  }
}

struct FieldAttrs {
  skip: bool,
  vis: Option<Visibility>,
}

fn parse_field_attrs(field: &Field) -> syn::Result<FieldAttrs> {
  let mut skip = false;
  let mut vis: Option<Visibility> = None;

  for attr in &field.attrs {
    if !attr.path().is_ident("radex") {
      continue;
    }
    attr.parse_nested_meta(|meta| {
      if meta.path.is_ident("skip") {
        if meta.input.peek(Token![=]) {
          return Err(meta.error("`skip` does not take a value"));
        }
        skip = true;
        Ok(())
      } else if meta.path.is_ident("vis") {
        let val = meta.value()?;
        vis = Some(parse_visibility(val)?);
        Ok(())
      } else {
        Err(meta.error("expected `skip` or `vis = ...`"))
      }
    })?;
  }

  Ok(FieldAttrs { skip, vis })
}

fn cfg_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
  attrs
    .iter()
    .filter(|attr| attr.path().is_ident("cfg"))
    .collect()
}

fn list_mentions_deprecated(list: &syn::MetaList) -> bool {
  let mut found = false;
  let _ = list.parse_nested_meta(|nested| {
    if nested.path.is_ident("deprecated") {
      found = true;
    }
    if nested.input.peek(Token![=]) {
      let _ = nested.value()?.parse::<syn::Expr>();
    } else if nested.input.peek(syn::token::Paren) {
      let _content;
      syn::parenthesized!(_content in nested.input);
      let _ = _content.parse::<proc_macro2::TokenStream>();
    }
    Ok(())
  });
  found
}

fn collect_deprecated_allows(
  attrs: &[Attribute],
  always: &mut bool,
  cfg_preds: &mut Vec<syn::Meta>,
) {
  for attr in attrs {
    if attr.path().is_ident("deprecated") {
      *always = true;
      continue;
    }
    if (attr.path().is_ident("allow") || attr.path().is_ident("expect"))
      && let syn::Meta::List(list) = &attr.meta
      && list_mentions_deprecated(list)
    {
      *always = true;
      continue;
    }
    if attr.path().is_ident("cfg_attr")
      && let syn::Meta::List(list) = &attr.meta
    {
      let parsed = list.parse_args_with(|input: ParseStream<'_>| {
        let pred: syn::Meta = input.parse()?;
        input.parse::<Token![,]>()?;
        let metas: Punctuated<syn::Meta, Token![,]> = Punctuated::parse_terminated(input)?;
        Ok((pred, metas))
      });
      if let Ok((pred, metas)) = parsed {
        let mentions = metas.iter().any(|m| {
          m.path().is_ident("deprecated")
            || ((m.path().is_ident("allow") || m.path().is_ident("expect"))
              && matches!(m, syn::Meta::List(inner) if list_mentions_deprecated(inner)))
        });
        if mentions {
          cfg_preds.push(pred);
        }
      }
    }
  }
}

fn allow_deprecated_attr<'a>(
  input_attrs: &[Attribute],
  fields: impl IntoIterator<Item = &'a Field>,
) -> proc_macro2::TokenStream {
  let mut always = false;
  let mut cfg_preds = Vec::new();
  collect_deprecated_allows(input_attrs, &mut always, &mut cfg_preds);
  for f in fields {
    collect_deprecated_allows(&f.attrs, &mut always, &mut cfg_preds);
  }
  if always {
    quote!(#[allow(deprecated)])
  } else {
    quote!(#(#[cfg_attr(#cfg_preds, allow(deprecated))])*)
  }
}

/// Derives `radex::Schema` (and `radex::SchemaTable` for composable nested schemas) and generates
/// a companion transaction struct (defaulting to `<Name>Txn`) for a named struct of `radex::Table`
/// or `radex::SchemaTable` fields.
///
/// Supported struct attributes under `#[radex(...)]`:
/// - `txn = CustomTxn` or `txn = "CustomTxn"`: shorthand to rename the generated transaction
///   struct.
/// - `txn(name = ..., vis = ..., fields = ...)`: configures the generated transaction struct's
///   name, struct visibility, and default field visibility (e.g. `fields = "private"` or
///   `fields = "pub(crate)"` so snapshots can expose `pub` read-only tables while writes go
///   through validated methods on the transaction struct).
/// - `bound = "T: Trait, ..."`: appends extra `where` predicates to the generated transaction
///   struct and trait implementations (repeatable).
/// - `crate = "path::to::radex"`: overrides the `radex` crate path when re-exported or renamed.
///
/// Supported field attributes under `#[radex(...)]`:
/// - `skip`: carries a non-table field (such as a revision counter or `PhantomData`) into the
///   transaction by `Clone` on `begin` and clones it back on `commit`, skipping `SchemaTable` and
///   watch notifications. Under `std`, skipped fields drop within the enclosing transaction's
///   panic-collecting drop scope so nested tables or indexes cannot trigger a double-panic abort;
///   destructors that catch panics from another `radex` transaction locally should call explicit
///   `abort()` rather than relying on implicit `Drop`.
/// - `vis = ...`: overrides the visibility of this specific field on the generated transaction
///   struct (takes precedence over `txn(fields = ...)` and the schema field's visibility).
#[proc_macro_derive(Schema, attributes(radex))]
pub fn derive_schema(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  expand_schema(input)
    .unwrap_or_else(Error::into_compile_error)
    .into()
}

fn expand_schema(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
  let ident = &input.ident;

  let mut crate_path: Option<Path> = None;
  let mut txn_cfg = TxnConfig::default();
  let mut extra_bounds: Vec<WherePredicate> = Vec::new();

  for attr in &input.attrs {
    if !attr.path().is_ident("radex") {
      continue;
    }
    attr.parse_nested_meta(|meta| {
      if meta.path.is_ident("crate") {
        let val = meta.value()?;
        crate_path = Some(parse_crate_path(val)?);
        Ok(())
      } else if meta.path.is_ident("txn") {
        parse_txn_attr(&meta, &mut txn_cfg)
      } else if meta.path.is_ident("bound") {
        let val = meta.value()?;
        extra_bounds.extend(parse_where_predicates(val)?);
        Ok(())
      } else {
        Err(meta.error(
          "expected `crate = \"path::to::radex\"`, `txn = CustomTxn`, `txn(...)`, or `bound = \"...\"`",
        ))
      }
    })?;
  }

  let mut generics = input.generics.clone();
  if !extra_bounds.is_empty() {
    generics.make_where_clause().predicates.extend(extra_bounds);
  }
  let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

  let crate_path = crate_path.unwrap_or_else(default_crate_path);
  let txn_ident = txn_cfg.name.unwrap_or_else(|| format_ident!("{ident}Txn"));
  let staging_ident = format_ident!("__Radex{txn_ident}CommitStaging");
  let txn_vis = txn_cfg.vis.unwrap_or_else(|| input.vis.clone());
  let default_field_vis = txn_cfg.fields_vis;
  let priv_mod = quote!(#crate_path::__private);

  let fields = match &input.data {
    Data::Struct(data) => match &data.fields {
      Fields::Named(named) => &named.named,
      _ => {
        return Err(Error::new_spanned(
          ident,
          "`#[derive(Schema)]` only supports structs with named fields",
        ));
      }
    },
    _ => {
      return Err(Error::new_spanned(
        ident,
        "`#[derive(Schema)]` only supports structs",
      ));
    }
  };

  let mut skip_txn_fields = Vec::new();
  let mut non_skip_txn_fields = Vec::new();
  let mut skip_drop_pats = Vec::new();
  let mut non_skip_drop_pats = Vec::new();
  let mut skip_drop_stmts = Vec::new();
  let mut non_skip_drop_stmts = Vec::new();
  let mut staging_fields = Vec::with_capacity(fields.len());
  let mut staging_init_fields = Vec::with_capacity(fields.len());
  let mut staging_drop_stmts = Vec::with_capacity(fields.len());
  let mut begin_fields = Vec::with_capacity(fields.len());
  let mut commit_stage_stmts = Vec::with_capacity(fields.len());
  let mut commit_take_fields = Vec::with_capacity(fields.len());
  #[cfg(feature = "watch")]
  let mut notify_fields = Vec::with_capacity(fields.len());

  for (field_idx, f) in fields.iter().enumerate() {
    let fident = f.ident.as_ref().expect("named field");
    let binding = format_ident!("__radex_field_{field_idx}");
    let fty = &f.ty;
    let fattrs = parse_field_attrs(f)?;
    let cfgs = cfg_attrs(&f.attrs);
    let fvis = fattrs
      .vis
      .as_ref()
      .or(default_field_vis.as_ref())
      .unwrap_or(&f.vis);

    staging_fields.push(quote! {
      #(#cfgs)*
      #fident: #priv_mod::core::option::Option<#fty>
    });
    staging_init_fields.push(quote! {
      #(#cfgs)*
      #fident: #priv_mod::core::option::Option::None
    });
    staging_drop_stmts.push(quote! {
      #(#cfgs)*
      if let #priv_mod::core::option::Option::Some(__radex_val) = self.#fident.take() {
        __radex_drop.drop_val(__radex_val);
      }
    });
    commit_take_fields.push(quote! {
      #(#cfgs)*
      #fident: txn.__radex_commit_staging.#fident
        .take()
        .expect("staged schema commit field present")
    });

    if fattrs.skip {
      skip_txn_fields.push(quote! {
        #(#cfgs)*
        #fvis #fident: #fty
      });
      skip_drop_pats.push(quote! {
        #(#cfgs)*
        #fident: #binding
      });
      skip_drop_stmts.push(quote! {
        #(#cfgs)*
        __radex_drop.drop_val(#binding);
      });
      begin_fields.push(quote! {
        #(#cfgs)*
        #fident: <#fty as #priv_mod::Clone>::clone(&self.#fident)
      });
      commit_stage_stmts.push(quote! {
        #(#cfgs)*
        txn.__radex_commit_staging.#fident = #priv_mod::core::option::Option::Some(
          <#fty as #priv_mod::Clone>::clone(&txn.#fident),
        );
      });
    } else {
      non_skip_txn_fields.push(quote! {
        #(#cfgs)*
        #fvis #fident: <#fty as #priv_mod::SchemaTable>::Txn
      });
      non_skip_drop_pats.push(quote! {
        #(#cfgs)*
        #fident: #binding
      });
      non_skip_drop_stmts.push(quote! {
        #(#cfgs)*
        __radex_drop.drop_val_with(
          #binding,
          <#fty as #priv_mod::SchemaTable>::__drop_txn_isolated,
        );
      });
      begin_fields.push(quote! {
        #(#cfgs)*
        #fident: <#fty as #priv_mod::SchemaTable>::begin_table(&self.#fident)
      });
      commit_stage_stmts.push(quote! {
        #(#cfgs)*
        txn.__radex_commit_staging.#fident = #priv_mod::core::option::Option::Some(
          <#fty as #priv_mod::SchemaTable>::commit_table(&mut txn.#fident),
        );
      });
      #[cfg(feature = "watch")]
      notify_fields.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::SchemaTable>::notify_table_changes_since(&self.#fident, &old.#fident);
      });
    }
  }

  #[cfg(feature = "watch")]
  let watch_impl = quote! {
    #[inline]
    #[allow(unused_variables)]
    fn notify_changes_since(&self, old: &Self) {
      #(#notify_fields)*
    }
  };
  #[cfg(not(feature = "watch"))]
  let watch_impl = quote! {};

  #[cfg(feature = "watch")]
  let schema_table_watch_impl = quote! {
    #[inline]
    fn notify_table_changes_since(&self, old: &Self) {
      <Self as #priv_mod::Schema>::notify_changes_since(self, old);
    }
  };
  #[cfg(not(feature = "watch"))]
  let schema_table_watch_impl = quote! {};

  let allow_deprecated = allow_deprecated_attr(&input.attrs, fields);

  let staging_drop_impl = if fields.is_empty() {
    quote! {}
  } else {
    quote! {
      #allow_deprecated
      impl #impl_generics #priv_mod::core::ops::Drop for #staging_ident #ty_generics #where_clause {
        #[inline]
        #[allow(unused_mut, unused_variables)]
        fn drop(&mut self) {
          let mut __radex_drop = #priv_mod::DropIsolator::new();
          #(#staging_drop_stmts)*
          __radex_drop.finish();
        }
      }
    }
  };

  let (
    drop_scope_enter_field,
    drop_scope_exit_field,
    drop_scope_enter_init,
    drop_scope_exit_init,
    drop_scope_enter_pat,
    drop_scope_exit_pat,
    drop_scope_disarm_stmts,
  ) = if fields.is_empty() {
    (
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
    )
  } else {
    (
      quote! { __radex_drop_scope_enter: #priv_mod::DropScopeEnter, },
      quote! { __radex_drop_scope_exit: #priv_mod::DropScopeExit, },
      quote! { __radex_drop_scope_enter: #priv_mod::DropScopeEnter::new(), },
      quote! { __radex_drop_scope_exit: #priv_mod::DropScopeExit::new(), },
      quote! { __radex_drop_scope_enter, },
      quote! { __radex_drop_scope_exit, },
      quote! {
        __radex_drop_scope_enter.disarm();
        __radex_drop_scope_exit.disarm();
      },
    )
  };

  Ok(quote! {
    #[doc(hidden)]
    #[allow(missing_docs, non_camel_case_types)]
    #allow_deprecated
    #txn_vis struct #staging_ident #impl_generics #where_clause {
      __radex_commit_attempted: #priv_mod::core::primitive::bool,
      #(#staging_fields,)*
    }

    #staging_drop_impl

    #[allow(missing_docs)]
    #allow_deprecated
    #txn_vis struct #txn_ident #impl_generics #where_clause {
      #drop_scope_enter_field
      #(#skip_txn_fields,)*
      #(#non_skip_txn_fields,)*
      __radex_commit_staging: #staging_ident #ty_generics,
      #drop_scope_exit_field
    }

    #allow_deprecated
    impl #impl_generics #priv_mod::Schema for #ident #ty_generics #where_clause {
      type Txn = #txn_ident #ty_generics;

      #[inline]
      fn begin(&self) -> Self::Txn {
        // Initialize all infallible drop-scope guards together after every fallible field
        // initializer so a panicking `begin()` cannot drop an enter guard without its exit guard.
        #txn_ident {
          #(#begin_fields,)*
          __radex_commit_staging: #staging_ident {
            __radex_commit_attempted: false,
            #(#staging_init_fields,)*
          },
          #drop_scope_enter_init
          #drop_scope_exit_init
        }
      }

      #[inline]
      #[allow(unused_variables)]
      fn commit(txn: &mut Self::Txn) -> Self {
        if txn.__radex_commit_staging.__radex_commit_attempted {
          #priv_mod::derived_commit_reentered();
        }
        txn.__radex_commit_staging.__radex_commit_attempted = true;
        #(#commit_stage_stmts)*
        Self {
          #(#commit_take_fields,)*
        }
      }

      #watch_impl

      #[doc(hidden)]
      #[inline]
      #[allow(unused_mut, unused_variables)]
      fn __drop_txn_isolated(__radex_txn: Self::Txn) {
        let #txn_ident {
          #drop_scope_enter_pat
          #(#skip_drop_pats,)*
          #(#non_skip_drop_pats,)*
          __radex_commit_staging,
          #drop_scope_exit_pat
        } = __radex_txn;
        #drop_scope_disarm_stmts
        let mut __radex_drop = #priv_mod::DropIsolator::new();
        #(#skip_drop_stmts)*
        #(#non_skip_drop_stmts)*
        __radex_drop.drop_val(__radex_commit_staging);
        __radex_drop.finish();
      }
    }

    #allow_deprecated
    impl #impl_generics #priv_mod::SchemaTable for #ident #ty_generics #where_clause {
      type Txn = #txn_ident #ty_generics;

      #[inline]
      fn begin_table(&self) -> Self::Txn {
        <Self as #priv_mod::Schema>::begin(self)
      }

      #[inline]
      fn commit_table(txn: &mut Self::Txn) -> Self {
        <Self as #priv_mod::Schema>::commit(txn)
      }

      #schema_table_watch_impl

      #[doc(hidden)]
      #[inline]
      fn __drop_txn_isolated(txn: Self::Txn) {
        <Self as #priv_mod::Schema>::__drop_txn_isolated(txn);
      }
    }
  })
}

/// Derives `radex::TableIndex<Row, Pk>` and generates a companion transaction struct (defaulting to
/// `<Name>Txn`) for a named struct of secondary indexes.
///
/// Supported struct attributes under `#[radex(...)]`:
/// - `row = RowType` (required)
/// - `pk = PrimaryKeyType` (required)
/// - `txn = CustomTxn` or `txn = "CustomTxn"`: shorthand to rename the generated transaction
///   struct.
/// - `txn(name = ..., vis = ..., fields = ...)`: configures the generated transaction struct's
///   name, struct visibility, and default field visibility.
/// - `bound = "T: Trait, ..."`: appends extra `where` predicates to the generated transaction
///   struct and `TableIndex` implementation (repeatable).
/// - `crate = "path::to::radex"`: overrides the `radex` crate path when re-exported or renamed.
///
/// Supported field attributes under `#[radex(...)]`:
/// - `skip`: carries a non-index field (such as `PhantomData`) by `Clone` on `begin` and clones it
///   back on `commit`, skipping index validation, mutation, and watch notifications. Under `std`,
///   skipped fields drop within the enclosing transaction's panic-collecting drop scope so nested
///   tables or indexes cannot trigger a double-panic abort; destructors that catch panics from
///   another `radex` transaction locally should call explicit `abort()` rather than relying on
///   implicit `Drop`.
/// - `vis = ...`: overrides the visibility of this specific field on the generated transaction
///   struct.
#[proc_macro_derive(TableIndex, attributes(radex))]
pub fn derive_table_index(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  expand_table_index(input)
    .unwrap_or_else(Error::into_compile_error)
    .into()
}

fn expand_table_index(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
  let ident = &input.ident;

  let mut row_ty: Option<Type> = None;
  let mut pk_ty: Option<Type> = None;
  let mut crate_path: Option<Path> = None;
  let mut txn_cfg = TxnConfig::default();
  let mut extra_bounds: Vec<WherePredicate> = Vec::new();

  for attr in &input.attrs {
    if !attr.path().is_ident("radex") {
      continue;
    }
    attr.parse_nested_meta(|meta| {
      if meta.path.is_ident("row") {
        let val = meta.value()?;
        row_ty = Some(val.parse()?);
        Ok(())
      } else if meta.path.is_ident("pk") {
        let val = meta.value()?;
        pk_ty = Some(val.parse()?);
        Ok(())
      } else if meta.path.is_ident("txn") {
        parse_txn_attr(&meta, &mut txn_cfg)
      } else if meta.path.is_ident("bound") {
        let val = meta.value()?;
        extra_bounds.extend(parse_where_predicates(val)?);
        Ok(())
      } else if meta.path.is_ident("crate") {
        let val = meta.value()?;
        crate_path = Some(parse_crate_path(val)?);
        Ok(())
      } else {
        Err(meta.error(
          "expected `row = ...`, `pk = ...`, `txn = CustomTxn`, `txn(...)`, `bound = \"...\"`, or `crate = \"path::to::radex\"`",
        ))
      }
    })?;
  }

  let row_ty = row_ty.ok_or_else(|| {
    Error::new_spanned(
      ident,
      "`#[derive(TableIndex)]` requires `#[radex(row = ..., pk = ...)]`",
    )
  })?;
  let pk_ty = pk_ty.ok_or_else(|| {
    Error::new_spanned(
      ident,
      "`#[derive(TableIndex)]` requires `#[radex(row = ..., pk = ...)]`",
    )
  })?;

  let mut generics = input.generics.clone();
  if !extra_bounds.is_empty() {
    generics.make_where_clause().predicates.extend(extra_bounds);
  }
  let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

  let crate_path = crate_path.unwrap_or_else(default_crate_path);
  let txn_ident = txn_cfg.name.unwrap_or_else(|| format_ident!("{ident}Txn"));
  let staging_ident = format_ident!("__Radex{txn_ident}CommitStaging");
  let txn_vis = txn_cfg.vis.unwrap_or_else(|| input.vis.clone());
  let default_field_vis = txn_cfg.fields_vis;
  let priv_mod = quote!(#crate_path::__private);

  let fields = match &input.data {
    Data::Struct(data) => match &data.fields {
      Fields::Named(named) => &named.named,
      _ => {
        return Err(Error::new_spanned(
          ident,
          "`#[derive(TableIndex)]` only supports structs with named fields",
        ));
      }
    },
    _ => {
      return Err(Error::new_spanned(
        ident,
        "`#[derive(TableIndex)]` only supports structs",
      ));
    }
  };

  let mut skip_txn_fields = Vec::new();
  let mut non_skip_txn_fields = Vec::new();
  let mut skip_drop_pats = Vec::new();
  let mut non_skip_drop_pats = Vec::new();
  let mut skip_drop_stmts = Vec::new();
  let mut non_skip_drop_stmts = Vec::new();
  let mut staging_fields = Vec::with_capacity(fields.len());
  let mut staging_init_fields = Vec::with_capacity(fields.len());
  let mut staging_drop_stmts = Vec::with_capacity(fields.len());
  let mut begin_fields = Vec::with_capacity(fields.len());
  let mut clean_support_flags = Vec::with_capacity(fields.len());
  let mut needs_per_row_remove_flags = Vec::with_capacity(fields.len());
  let mut supports_bulk_clear_flags = Vec::with_capacity(fields.len());
  let mut validate_insert_clean_stmts = Vec::with_capacity(fields.len());
  let mut validate_update_clean_stmts = Vec::with_capacity(fields.len());
  let mut validate_insert_stmts = Vec::with_capacity(fields.len());
  let mut validate_update_stmts = Vec::with_capacity(fields.len());
  let mut apply_insert_stmts = Vec::with_capacity(fields.len());
  let mut apply_update_stmts = Vec::with_capacity(fields.len());
  let mut remove_stmts = Vec::with_capacity(fields.len());
  let mut clear_stmts = Vec::with_capacity(fields.len());
  let mut remove_batch_stmts = Vec::with_capacity(fields.len());
  let mut commit_stage_stmts = Vec::with_capacity(fields.len());
  let mut commit_take_fields = Vec::with_capacity(fields.len());
  #[cfg(feature = "watch")]
  let mut notify_stmts = Vec::with_capacity(fields.len());

  for (field_idx, f) in fields.iter().enumerate() {
    let fident = f.ident.as_ref().expect("named field");
    let binding = format_ident!("__radex_field_{field_idx}");
    let fty = &f.ty;
    let fattrs = parse_field_attrs(f)?;
    let cfgs = cfg_attrs(&f.attrs);
    let fvis = fattrs
      .vis
      .as_ref()
      .or(default_field_vis.as_ref())
      .unwrap_or(&f.vis);

    staging_fields.push(quote! {
      #(#cfgs)*
      #fident: #priv_mod::core::option::Option<#fty>
    });
    staging_init_fields.push(quote! {
      #(#cfgs)*
      #fident: #priv_mod::core::option::Option::None
    });
    staging_drop_stmts.push(quote! {
      #(#cfgs)*
      if let #priv_mod::core::option::Option::Some(__radex_val) = self.#fident.take() {
        __radex_drop.drop_val(__radex_val);
      }
    });
    commit_take_fields.push(quote! {
      #(#cfgs)*
      #fident: txn.__radex_commit_staging.#fident
        .take()
        .expect("staged index commit field present")
    });

    if fattrs.skip {
      skip_txn_fields.push(quote! {
        #(#cfgs)*
        #fvis #fident: #fty
      });
      skip_drop_pats.push(quote! {
        #(#cfgs)*
        #fident: #binding
      });
      skip_drop_stmts.push(quote! {
        #(#cfgs)*
        __radex_drop.drop_val(#binding);
      });
      begin_fields.push(quote! {
        #(#cfgs)*
        #fident: <#fty as #priv_mod::Clone>::clone(&self.#fident)
      });
      commit_stage_stmts.push(quote! {
        #(#cfgs)*
        txn.__radex_commit_staging.#fident = #priv_mod::core::option::Option::Some(
          <#fty as #priv_mod::Clone>::clone(&txn.#fident),
        );
      });
    } else {
      non_skip_txn_fields.push(quote! {
        #(#cfgs)*
        #fvis #fident: <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::Txn
      });
      non_skip_drop_pats.push(quote! {
        #(#cfgs)*
        #fident: #binding
      });
      non_skip_drop_stmts.push(quote! {
        #(#cfgs)*
        __radex_drop.drop_val_with(
          #binding,
          <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::__drop_txn_isolated,
        );
      });
      begin_fields.push(quote! {
        #(#cfgs)*
        #fident: <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::begin(&self.#fident)
      });
      clean_support_flags.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::SUPPORTS_CLEAN_VALIDATION
      });
      needs_per_row_remove_flags.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::NEEDS_PER_ROW_REMOVE
      });
      supports_bulk_clear_flags.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::__SUPPORTS_BULK_CLEAR
      });
      validate_insert_clean_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_insert_clean(&self.#fident, pk, row)?;
      });
      validate_update_clean_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_update_clean(&self.#fident, pk, old, new)?;
      });
      validate_insert_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_insert(&txn.#fident, pk, row)?;
      });
      validate_update_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_update(&txn.#fident, pk, old, new)?;
      });
      apply_insert_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::apply_insert(&mut txn.#fident, pk, row);
      });
      apply_update_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::apply_update(&mut txn.#fident, pk, old, new);
      });
      remove_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::remove(&mut txn.#fident, pk, old);
      });
      clear_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::__clear(&mut txn.#fident);
      });
      remove_batch_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::__remove_batch(&mut txn.#fident, rows);
      });
      commit_stage_stmts.push(quote! {
        #(#cfgs)*
        txn.__radex_commit_staging.#fident = #priv_mod::core::option::Option::Some(
          <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::commit(&mut txn.#fident),
        );
      });
      #[cfg(feature = "watch")]
      notify_stmts.push(quote! {
        #(#cfgs)*
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::notify_changes_since(
          &self.#fident,
          &old.#fident,
        );
      });
    }
  }

  #[cfg(feature = "watch")]
  let watch_impl = quote! {
    #[inline]
    #[allow(unused_variables)]
    fn notify_changes_since(&self, old: &Self) {
      #(#notify_stmts)*
    }
  };
  #[cfg(not(feature = "watch"))]
  let watch_impl = quote! {};

  let supports_clean_validation_expr = if clean_support_flags.is_empty() {
    quote!(true)
  } else {
    quote! {
      {
        let __radex_flags: &[#priv_mod::core::primitive::bool] = &[
          #(#clean_support_flags,)*
        ];
        let mut __radex_i = 0;
        while __radex_i < __radex_flags.len() {
          if !__radex_flags[__radex_i] {
            break;
          }
          __radex_i += 1;
        }
        __radex_i == __radex_flags.len()
      }
    }
  };

  let needs_per_row_remove_expr = if needs_per_row_remove_flags.is_empty() {
    quote!(false)
  } else {
    quote! {
      {
        let __radex_flags: &[#priv_mod::core::primitive::bool] = &[
          #(#needs_per_row_remove_flags,)*
        ];
        let mut __radex_i = 0;
        let mut __radex_any = false;
        while __radex_i < __radex_flags.len() {
          if __radex_flags[__radex_i] {
            __radex_any = true;
            break;
          }
          __radex_i += 1;
        }
        __radex_any
      }
    }
  };

  let supports_bulk_clear_expr = if supports_bulk_clear_flags.is_empty() {
    quote!(true)
  } else {
    quote! {
      {
        let __radex_flags: &[#priv_mod::core::primitive::bool] = &[
          #(#supports_bulk_clear_flags,)*
        ];
        let mut __radex_i = 0;
        while __radex_i < __radex_flags.len() {
          if !__radex_flags[__radex_i] {
            break;
          }
          __radex_i += 1;
        }
        __radex_i == __radex_flags.len()
      }
    }
  };

  let allow_deprecated = allow_deprecated_attr(&input.attrs, fields);

  let staging_drop_impl = if fields.is_empty() {
    quote! {}
  } else {
    quote! {
      #allow_deprecated
      impl #impl_generics #priv_mod::core::ops::Drop for #staging_ident #ty_generics #where_clause {
        #[inline]
        #[allow(unused_mut, unused_variables)]
        fn drop(&mut self) {
          let mut __radex_drop = #priv_mod::DropIsolator::new();
          #(#staging_drop_stmts)*
          __radex_drop.finish();
        }
      }
    }
  };

  let (
    drop_scope_enter_field,
    drop_scope_exit_field,
    drop_scope_enter_init,
    drop_scope_exit_init,
    drop_scope_enter_pat,
    drop_scope_exit_pat,
    drop_scope_disarm_stmts,
  ) = if fields.is_empty() {
    (
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
      quote! {},
    )
  } else {
    (
      quote! { __radex_drop_scope_enter: #priv_mod::DropScopeEnter, },
      quote! { __radex_drop_scope_exit: #priv_mod::DropScopeExit, },
      quote! { __radex_drop_scope_enter: #priv_mod::DropScopeEnter::new(), },
      quote! { __radex_drop_scope_exit: #priv_mod::DropScopeExit::new(), },
      quote! { __radex_drop_scope_enter, },
      quote! { __radex_drop_scope_exit, },
      quote! {
        __radex_drop_scope_enter.disarm();
        __radex_drop_scope_exit.disarm();
      },
    )
  };

  Ok(quote! {
    #[doc(hidden)]
    #[allow(missing_docs, non_camel_case_types)]
    #allow_deprecated
    #txn_vis struct #staging_ident #impl_generics #where_clause {
      __radex_commit_attempted: #priv_mod::core::primitive::bool,
      #(#staging_fields,)*
    }

    #staging_drop_impl

    #[allow(missing_docs)]
    #allow_deprecated
    #txn_vis struct #txn_ident #impl_generics #where_clause {
      #drop_scope_enter_field
      #(#skip_txn_fields,)*
      #(#non_skip_txn_fields,)*
      __radex_commit_staging: #staging_ident #ty_generics,
      #drop_scope_exit_field
    }

    #allow_deprecated
    impl #impl_generics #priv_mod::TableIndex<#row_ty, #pk_ty> for #ident #ty_generics #where_clause {
      type Txn = #txn_ident #ty_generics;

      const SUPPORTS_CLEAN_VALIDATION: #priv_mod::core::primitive::bool = #supports_clean_validation_expr;
      const NEEDS_PER_ROW_REMOVE: #priv_mod::core::primitive::bool = #needs_per_row_remove_expr;
      #[doc(hidden)]
      const __SUPPORTS_BULK_CLEAR: #priv_mod::core::primitive::bool = #supports_bulk_clear_expr;

      #[inline]
      fn begin(&self) -> Self::Txn {
        // Initialize all infallible drop-scope guards together after every fallible field
        // initializer so a panicking `begin()` cannot drop an enter guard without its exit guard.
        #txn_ident {
          #(#begin_fields,)*
          __radex_commit_staging: #staging_ident {
            __radex_commit_attempted: false,
            #(#staging_init_fields,)*
          },
          #drop_scope_enter_init
          #drop_scope_exit_init
        }
      }

      #[inline]
      #[allow(unused_variables)]
      fn validate_insert_clean(
        &self,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        row: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_insert_clean_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      #[allow(unused_variables)]
      fn validate_update_clean(
        &self,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        old: &#row_ty,
        new: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_update_clean_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      #[allow(unused_variables)]
      fn validate_insert(
        txn: &Self::Txn,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        row: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_insert_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      #[allow(unused_variables)]
      fn validate_update(
        txn: &Self::Txn,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        old: &#row_ty,
        new: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_update_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      #[allow(unused_variables)]
      fn apply_insert(
        txn: &mut Self::Txn,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        row: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#apply_insert_stmts)*
      }

      #[inline]
      #[allow(unused_variables)]
      fn apply_update(
        txn: &mut Self::Txn,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        old: &#row_ty,
        new: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#apply_update_stmts)*
      }

      #[inline]
      #[allow(unused_variables)]
      fn remove(
        txn: &mut Self::Txn,
        pk: &[<<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key as #priv_mod::RadixKey>::Owned],
        old: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#remove_stmts)*
      }

      #[doc(hidden)]
      #[inline]
      #[allow(unused_variables)]
      fn __clear(txn: &mut Self::Txn) {
        #(#clear_stmts)*
      }

      #[doc(hidden)]
      #[inline]
      #[allow(unused_variables)]
      fn __remove_batch(txn: &mut Self::Txn, rows: &[&#row_ty])
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#remove_batch_stmts)*
      }

      #[inline]
      #[allow(unused_variables)]
      fn commit(txn: &mut Self::Txn) -> Self {
        if txn.__radex_commit_staging.__radex_commit_attempted {
          #priv_mod::derived_commit_reentered();
        }
        txn.__radex_commit_staging.__radex_commit_attempted = true;
        #(#commit_stage_stmts)*
        Self {
          #(#commit_take_fields,)*
        }
      }

      #watch_impl

      #[doc(hidden)]
      #[inline]
      #[allow(unused_mut, unused_variables)]
      fn __drop_txn_isolated(__radex_txn: Self::Txn) {
        let #txn_ident {
          #drop_scope_enter_pat
          #(#skip_drop_pats,)*
          #(#non_skip_drop_pats,)*
          __radex_commit_staging,
          #drop_scope_exit_pat
        } = __radex_txn;
        #drop_scope_disarm_stmts
        let mut __radex_drop = #priv_mod::DropIsolator::new();
        #(#skip_drop_stmts)*
        #(#non_skip_drop_stmts)*
        __radex_drop.drop_val(__radex_commit_staging);
        __radex_drop.finish();
      }
    }
  })
}
