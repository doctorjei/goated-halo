# HT4 weight type

Additive: `GgmlType::kHT4` (65) in `src/formats/gguf/cpp/gguf_reader.hpp`
names a 4-bit trellis-coded weight type in the 128-point rotated basis, laid
out as the public hgn-spec v1.1.0 describes (`src/runtime/quant/ht4_store.hpp`),
and `ToString` covers it. Its encoded size depends on the row length, not only
on the element count:

- `IsRowSized(type)` is true for such types (today only `kHT4`).
- `RowSizedEncodedBytes(type, elements, cols)` returns their encoded bytes for
  a tensor whose rows are `cols` long (GGUF `ne0`), or zero for other types and
  for shapes the type refuses (`kHT4`: whole 128 x 128 tiles, half a byte per
  value).
- The GGUF reader sizes a tensor of a row-sized type with
  `RowSizedEncodedBytes` and its first dimension.

A `switch` over `GgmlType` without a `default` sees one more value.

Migration: none.
