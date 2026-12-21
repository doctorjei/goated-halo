# I4R7S Experts

**I4R7S** is the GGUF weight type that replaces [I4R128](I4R128.md) for
Flash-Next's routed experts. It stores the same values in **per-expert slabs**,
so a routed expert can be read from disk in one aligned read per tensor. Only
the byte order differs: codes, scales, nibble order and rotation are I4R128's.

The name reads: **I4** 4-bit integer codes, **R** rotated (by the `rotation.*`
metadata, not ggml's "R rows interleaved"), **7** one f16 scale per 2^7 = 128
values, **S** streaming layout.

## Values

| Property | Value |
| --- | --- |
| GGUF type ID | 128 (`GgmlType::kI4R7S`) |
| Size | 128 values per 66 bytes, as I4R128: generic GGUF tools size it correctly |
| Value | `(code - 8) * d` for a 4-bit code and the f16 scale `d` of its 128 values |
| Nibble order | in each 64 code bytes: LO -- value `b`; HI -- value `64 + b` |

## Slabs

A tensor of shape `[E, R, K]` (E experts, R rows of K values; a 2-D tensor has
`E = 1`) is E slabs back to back. Slab `e` starts at `e * S`, with
`S = R * K * 33 / 64`, and holds:

| Part | Offset in slab | Bytes |
| --- | --- | --- |
| Codes, row `r` at `r * K / 2` | 0 | `R * K / 2` |
| Scales, scale `g` of row `r` at `R * K / 2 + 2 * (r * K / 128 + g)` | `R * K / 2` | `R * K / 64` |

There is no padding. Files set `general.alignment = 4096`, so every tensor
starts 4 KiB aligned; an expert's O_DIRECT read covers the aligned range around
its slab. For Flash-Next (gate and up `[512, 640, 2560]`, down
`[512, 2560, 640]`), `S` = 844,800 bytes.

The CPU reference is `DequantizeI4R7S` and `DotProductI4R7S`
(`src/runtime/quant/ggml_dequant.hpp`). Like I4R128, they return the rotated
values, not the weight. `DequantizeRow` refuses the type, since its rows need
the tensor's shape.

## Rotation

The rotation is I4R128's, described by `rotation.*` metadata instead of
`qwen4exp.experts.rotation`: one record per rotated tensor, both sides, block
128, the sign tensors named in [I4R128's table](I4R128.md#tensors). An HT4
tensor `X.weight` gets a record with `X_rot.su` and `X_rot.sv`, replacing
`qwen4exp.dense.rotation`.

## Converting

`tools/i4r128/to_i4r7s.py` rewrites an I4R128 file, or one shard of a split
set, as I4R7S. It moves bytes only, so values stay bit-identical, and copies
every other tensor raw. It verifies its output by re-reading it.

The engine runs I4R7S experts resident, or streamed when the model does not
fit or `--stream-experts` asks; it also repacks I4R128 experts into the same
slabs at upload.
