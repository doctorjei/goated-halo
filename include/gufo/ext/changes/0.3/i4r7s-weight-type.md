# I4R7S weight type

Additive: `GgmlType::kI4R7S` (128) in `src/formats/gguf/cpp/gguf_reader.hpp`
names I4R128's rotated 4-bit values laid out in per-expert slabs, and
`ToString`, `QuantizedBlockElements`, `QuantizedRowBytes` and
`EncodedSizeBytes` cover it with I4R128's sizes (128 values per 66 bytes).
`src/runtime/quant/ggml_dequant.hpp` adds `I4r7sShape`, `I4r7sSlabBytes`,
`DequantizeI4R7S` and `DotProductI4R7S`, which read one row of one expert and
return the stored rotated values, not the weight
(`docs/internal/models/qwen3.8-flash-next/I4R7S.md`). `DequantizeRow` refuses
the type, since its rows need the tensor's shape. A `switch` over `GgmlType`
without a `default` sees one more value.

Migration: none.
