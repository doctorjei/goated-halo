# I4R128 quantizer

Writes an I4R128 model (the rotated 4-bit expert format in
`src/runtime/quant/i4r_rotation.hpp`): every tensor of a base GGUF, with each
trunk layer's routed experts (`ffn_gate_exps`, `ffn_up_exps`,
`ffn_down_exps`) replaced by I4R128 quantized from a BF16, F16 or F32 source
GGUF, plus the layer's rotation sign vectors (`ffn_experts_rot.su`,
`ffn_gate_exps_rot.sv`, `ffn_up_exps_rot.sv`, `ffn_down_exps_rot.su`,
`ffn_down_exps_rot.sv`).

```sh
python3 tools/i4r128/quantize.py \
  --base Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --source Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  --out Qwen4-35B-A3B-I4R128.gguf --layers 0-39
```

- Split sets are found from any one shard; the output is one file.
- Signs are random per layer from `--seed`; each 128-value block gets the f16
  scale with the least squared error.
- `--resume` continues an interrupted run from its last complete tensor.
- `--layers` limits the conversion (Gufo runs I4R128 only on trunk layers, so
  leave an MTP layer out); `--jobs` sets the worker processes.
- Needs Python 3 and numpy. Checks: `test_i4r128.py` (format, rotation,
  scale search) and `test_quantize.py` (a synthetic GGUF end to end).

## Converting to I4R7S

`to_i4r7s.py` rewrites an I4R128 file, or one shard of a split set, as I4R7S
(`docs/internal/models/qwen3.8-flash-next/I4R7S.md`): the same values in
per-expert slabs, `general.alignment` 4096, and `rotation.*` metadata in place
of `qwen4exp.experts.rotation` and `qwen4exp.dense.rotation`. It writes
`OUT.partial`, verifies it by re-reading and renames it. Needs Python 3 only;
checks: `tests/tools/i4r7s_convert_test.py`.

```sh
python3 tools/i4r128/to_i4r7s.py model-i4r128.gguf model-i4r7s.gguf
```
