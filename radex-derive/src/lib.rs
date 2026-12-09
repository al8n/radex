//! Derive macros for [`radex`](https://docs.rs/radex): `#[derive(Schema)]` and
//! `#[derive(TableIndex)]`.

#![deny(missing_docs)]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
  Data, DeriveInput, Error, Fields, Ident, LitStr, Path, Type, parse::ParseStream,
  parse_macro_input, parse_quote,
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

/// Derives `radex::Schema` and generates a companion transaction struct (defaulting to `<Name>Txn`)
/// for a named struct of `radex::Table` (or `radex::SchemaTable`) fields.
///
/// Supported struct attributes under `#[radex(...)]`:
/// - `txn = CustomTxn` or `txn = "CustomTxn"`: renames the generated transaction struct.
/// - `crate = "path::to::radex"`: overrides the `radex` crate path when re-exported or renamed.
#[proc_macro_derive(Schema, attributes(radex))]
pub fn derive_schema(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  expand_schema(input)
    .unwrap_or_else(Error::into_compile_error)
    .into()
}

fn expand_schema(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
  let vis = &input.vis;
  let ident = &input.ident;
  let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

  let mut crate_path: Option<Path> = None;
  let mut txn_ident: Option<Ident> = None;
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
        let val = meta.value()?;
        txn_ident = Some(parse_ident(val)?);
        Ok(())
      } else {
        Err(meta.error("expected `crate = \"path::to::radex\"` or `txn = CustomTxn`"))
      }
    })?;
  }
  let crate_path = crate_path.unwrap_or_else(default_crate_path);
  let txn_ident = txn_ident.unwrap_or_else(|| format_ident!("{ident}Txn"));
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

  let txn_fields = fields.iter().map(|f| {
    let fvis = &f.vis;
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fvis #fident: <#fty as #priv_mod::SchemaTable>::Txn
    }
  });

  let begin_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as #priv_mod::SchemaTable>::begin_table(&self.#fident)
    }
  });

  let commit_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as #priv_mod::SchemaTable>::commit_table(txn.#fident)
    }
  });

  #[cfg(feature = "watch")]
  let watch_impl = {
    let notify_fields = fields.iter().map(|f| {
      let fident = f.ident.as_ref().expect("named field");
      let fty = &f.ty;
      quote! {
        <#fty as #priv_mod::SchemaTable>::notify_table_changes_since(&self.#fident, &old.#fident);
      }
    });
    quote! {
      #[inline]
      fn notify_changes_since(&self, old: &Self) {
        #(#notify_fields)*
      }
    }
  };
  #[cfg(not(feature = "watch"))]
  let watch_impl = quote! {};

  Ok(quote! {
    #[allow(missing_docs)]
    #vis struct #txn_ident #impl_generics #where_clause {
      #(#txn_fields,)*
    }

    impl #impl_generics #priv_mod::Schema for #ident #ty_generics #where_clause {
      type Txn = #txn_ident #ty_generics;

      #[inline]
      fn begin(&self) -> Self::Txn {
        #txn_ident {
          #(#begin_fields,)*
        }
      }

      #[inline]
      fn commit(txn: Self::Txn) -> Self {
        Self {
          #(#commit_fields,)*
        }
      }

      #watch_impl
    }
  })
}

/// Derives `radex::TableIndex<Row, Pk>` and generates a companion transaction struct (defaulting to
/// `<Name>Txn`) for a named struct of secondary indexes.
///
/// Supported struct attributes under `#[radex(...)]`:
/// - `row = RowType` (required)
/// - `pk = PrimaryKeyType` (required)
/// - `txn = CustomTxn` or `txn = "CustomTxn"`: renames the generated transaction struct.
/// - `crate = "path::to::radex"`: overrides the `radex` crate path when re-exported or renamed.
#[proc_macro_derive(TableIndex, attributes(radex))]
pub fn derive_table_index(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);
  expand_table_index(input)
    .unwrap_or_else(Error::into_compile_error)
    .into()
}

fn expand_table_index(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
  let vis = &input.vis;
  let ident = &input.ident;
  let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

  let mut row_ty: Option<Type> = None;
  let mut pk_ty: Option<Type> = None;
  let mut crate_path: Option<Path> = None;
  let mut txn_ident: Option<Ident> = None;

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
        let val = meta.value()?;
        txn_ident = Some(parse_ident(val)?);
        Ok(())
      } else if meta.path.is_ident("crate") {
        let val = meta.value()?;
        crate_path = Some(parse_crate_path(val)?);
        Ok(())
      } else {
        Err(meta.error(
          "expected `row = ...`, `pk = ...`, `txn = CustomTxn`, or `crate = \"path::to::radex\"`",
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
  let crate_path = crate_path.unwrap_or_else(default_crate_path);
  let txn_ident = txn_ident.unwrap_or_else(|| format_ident!("{ident}Txn"));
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

  let txn_fields = fields.iter().map(|f| {
    let fvis = &f.vis;
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fvis #fident: <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::Txn
    }
  });

  let begin_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::begin(&self.#fident)
    }
  });

  let validate_insert_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_insert(&txn.#fident, pk, row)?;
    }
  });

  let validate_update_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::validate_update(&txn.#fident, pk, old, new)?;
    }
  });

  let apply_insert_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::apply_insert(&mut txn.#fident, pk, row);
    }
  });

  let apply_update_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::apply_update(&mut txn.#fident, pk, old, new);
    }
  });

  let remove_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::remove(&mut txn.#fident, pk, old);
    }
  });

  let commit_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::commit(txn.#fident)
    }
  });

  #[cfg(feature = "watch")]
  let watch_impl = {
    let notify_stmts = fields.iter().map(|f| {
      let fident = f.ident.as_ref().expect("named field");
      let fty = &f.ty;
      quote! {
        <#fty as #priv_mod::TableIndex<#row_ty, #pk_ty>>::notify_changes_since(
          &self.#fident,
          &old.#fident,
        );
      }
    });
    quote! {
      #[inline]
      fn notify_changes_since(&self, old: &Self) {
        #(#notify_stmts)*
      }
    }
  };
  #[cfg(not(feature = "watch"))]
  let watch_impl = quote! {};

  Ok(quote! {
    #[allow(missing_docs)]
    #vis struct #txn_ident #impl_generics #where_clause {
      #(#txn_fields,)*
    }

    impl #impl_generics #priv_mod::TableIndex<#row_ty, #pk_ty> for #ident #ty_generics #where_clause {
      type Txn = #txn_ident #ty_generics;

      #[inline]
      fn begin(&self) -> Self::Txn {
        #txn_ident {
          #(#begin_fields,)*
        }
      }

      #[inline]
      fn validate_insert(
        txn: &Self::Txn,
        pk: &<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key,
        row: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_insert_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      fn validate_update(
        txn: &Self::Txn,
        pk: &<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
        new: &#row_ty,
      ) -> #priv_mod::core::result::Result<(), #priv_mod::Error> {
        #(#validate_update_stmts)*
        #priv_mod::core::result::Result::Ok(())
      }

      #[inline]
      fn apply_insert(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key,
        row: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#apply_insert_stmts)*
      }

      #[inline]
      fn apply_update(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
        new: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#apply_update_stmts)*
      }

      #[inline]
      fn remove(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as #priv_mod::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
      )
      where
        #row_ty: #priv_mod::CheapClone,
      {
        #(#remove_stmts)*
      }

      #[inline]
      fn commit(txn: Self::Txn) -> Self {
        Self {
          #(#commit_fields,)*
        }
      }

      #watch_impl
    }
  })
}
