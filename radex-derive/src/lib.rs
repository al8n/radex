//! Derive macros for [`radex`](https://docs.rs/radex): `#[derive(Schema)]` and
//! `#[derive(TableIndex)]`.

#![deny(missing_docs)]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Error, Fields, Type, parse_macro_input};

/// Derives `radex::Schema` and generates a companion `<Name>Txn` struct for a named struct of
/// `radex::Table` (or `radex::SchemaTable`) fields.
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
  let txn_ident = format_ident!("{ident}Txn");
  let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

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
      #fvis #fident: <#fty as ::radex::SchemaTable>::Txn
    }
  });

  let begin_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as ::radex::SchemaTable>::begin_table(&self.#fident)
    }
  });

  let commit_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as ::radex::SchemaTable>::commit_table(txn.#fident)
    }
  });

  #[cfg(feature = "watch")]
  let watch_impl = {
    let notify_fields = fields.iter().map(|f| {
      let fident = f.ident.as_ref().expect("named field");
      let fty = &f.ty;
      quote! {
        <#fty as ::radex::SchemaTable>::notify_table_changes_since(&self.#fident, &old.#fident);
      }
    });
    quote! {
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

    impl #impl_generics ::radex::Schema for #ident #ty_generics #where_clause {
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

/// Derives `radex::TableIndex<Row, Pk>` and generates a companion `<Name>Txn` struct for a named
/// struct of secondary indexes.
///
/// Requires `#[radex(row = RowType, pk = PrimaryKeyType)]` on the struct.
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
  let txn_ident = format_ident!("{ident}Txn");
  let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

  let mut row_ty: Option<Type> = None;
  let mut pk_ty: Option<Type> = None;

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
      } else {
        Err(meta.error("expected `row = ...` or `pk = ...`"))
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
      #fvis #fident: <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::Txn
    }
  });

  let begin_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::begin(&self.#fident)
    }
  });

  let validate_insert_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::validate_insert(&txn.#fident, pk, row)?;
    }
  });

  let validate_update_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::validate_update(&txn.#fident, pk, old, new)?;
    }
  });

  let apply_insert_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::apply_insert(&mut txn.#fident, pk, row);
    }
  });

  let apply_update_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::apply_update(&mut txn.#fident, pk, old, new);
    }
  });

  let remove_stmts = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::remove(&mut txn.#fident, pk, old);
    }
  });

  let commit_fields = fields.iter().map(|f| {
    let fident = f.ident.as_ref().expect("named field");
    let fty = &f.ty;
    quote! {
      #fident: <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::commit(txn.#fident)
    }
  });

  #[cfg(feature = "watch")]
  let watch_impl = {
    let notify_stmts = fields.iter().map(|f| {
      let fident = f.ident.as_ref().expect("named field");
      let fty = &f.ty;
      quote! {
        <#fty as ::radex::TableIndex<#row_ty, #pk_ty>>::notify_changes_since(
          &self.#fident,
          &old.#fident,
        );
      }
    });
    quote! {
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

    impl #impl_generics ::radex::TableIndex<#row_ty, #pk_ty> for #ident #ty_generics #where_clause {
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
        pk: &<#pk_ty as ::radex::PrimaryKey<#row_ty>>::Key,
        row: &#row_ty,
      ) -> ::core::result::Result<(), ::radex::Error> {
        #(#validate_insert_stmts)*
        ::core::result::Result::Ok(())
      }

      #[inline]
      fn validate_update(
        txn: &Self::Txn,
        pk: &<#pk_ty as ::radex::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
        new: &#row_ty,
      ) -> ::core::result::Result<(), ::radex::Error> {
        #(#validate_update_stmts)*
        ::core::result::Result::Ok(())
      }

      #[inline]
      fn apply_insert(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as ::radex::PrimaryKey<#row_ty>>::Key,
        row: &#row_ty,
      )
      where
        #row_ty: ::radex::CheapClone,
      {
        #(#apply_insert_stmts)*
      }

      #[inline]
      fn apply_update(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as ::radex::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
        new: &#row_ty,
      )
      where
        #row_ty: ::radex::CheapClone,
      {
        #(#apply_update_stmts)*
      }

      #[inline]
      fn remove(
        txn: &mut Self::Txn,
        pk: &<#pk_ty as ::radex::PrimaryKey<#row_ty>>::Key,
        old: &#row_ty,
      )
      where
        #row_ty: ::radex::CheapClone,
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
