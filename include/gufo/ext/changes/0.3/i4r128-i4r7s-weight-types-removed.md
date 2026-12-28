# I4R128 and I4R7S weight types removed

The I4R128 and I4R7S expert formats are no longer part of Gufo; Goat replaced
them. No extension uses these declarations, so they are removed within this
series.

Removed from `GgmlType` (`src/formats/gguf/cpp/gguf_reader.hpp`): `kI4R128`
(64) and `kI4R7S` (128). `ToString`, `QuantizedBlockElements`,
`QuantizedRowBytes` and `EncodedSizeBytes` no longer cover them, so files that
use either type are refused. A `switch` over `GgmlType` without a `default`
sees two fewer values.

Removed from `src/runtime/quant/ggml_dequant.hpp`: `block_i4r128`,
`DequantizeI4R128`, `DotProductI4R128`, `I4r7sShape`, `I4r7sSlabBytes`,
`DequantizeI4R7S` and `DotProductI4R7S`. Removed from
`src/runtime/quant/format_ids.hpp`: `kI4r7s`.

Migration: files with these types need the Goated releases that wrote them
(`goated-0.1.20261211` for I4R128, `goated-0.2.20261220` for I4R7S).
