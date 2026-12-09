# GGUF converter

`convert.py` writes a GGUF model from one or more input GGUFs as a recipe
says: each tensor is copied, dropped, or encoded by the `gguf_encode` worker.
It plans the whole output first, writes it in place into preallocated files,
and resumes where it stopped when you run the same command again.

```sh
python3 tools/convert/convert.py --recipe my.recipe \
  --input src=Model-BF16-00001-of-00008.gguf --input base=Model-Q4_K_M.gguf \
  --out Model-new.gguf --split-size 48G --encoder build/release/gguf_encode --jobs 4
```

- `--input NAME=PATH` names an input; any shard of a split set opens the
  whole set. The first input is the **primary**: its metadata and its tensor
  list, in order, define the output. Input split keys are dropped.
- `--out` is one file, or with `--split-size SIZE` (K/M/G/T are powers of
  1024) a split set `OUT-0000N-of-0000M.gguf` with at most SIZE of tensor
  data per file. A tensor never spans two files.
- `--plan` writes nothing. It prints one line per tensor (rule line, action,
  input, types, shape, bytes, shard, estimated memory, state), the size of
  each output file and the free disk space the run needs.
- `--encoder` is needed when the recipe encodes tensors. Build it with
  `cmake --build --preset release --target gguf_encode`.
- `--jobs N` converts N tensors at once (default 1); `--threads T` is each
  worker's thread count (default: CPUs / jobs).
- `--check` decodes each encoded tensor and compares it with its source;
  the error goes to `report.tsv`, and a format's limit stops the run.

## Recipes

Each line is `REGEX ACTION [KEY=VALUE ...]`; a word starting with `#` starts
a comment.

```text
blk\.\d+\.ffn_up\.weight   f32               # decode to F32
token_embd\.weight         copy  from=base   # this tensor from another input
output\.weight             drop
.*                         copy
```

- The regex must match the whole tensor name, and the first matching line
  wins. Every tensor of the primary input must match a line, and every line
  must be the first match of some tensor; either mistake is an error.
- `copy` writes the tensor's bytes unchanged, with `copy_file_range` where
  the file systems allow it. `drop` leaves the tensor out. Any other action
  is a format from `formats/`.
- `from=NAME` takes the same-named tensor from another `--input`. Unknown
  actions and keys are errors; path options are relative to the recipe file.

Built-in formats:

- `f32`: the source decoded to F32, no options.
- `fp8g`: FP8G (`src/runtime/quant/fp8g_store`), in two passes over the
  source (the largest |v|, then the codes); a stopped run resumes within the
  second pass. `file=GROUP` writes the tensor to the side file
  `OUT-GROUP.gguf` (its only metadata is `general.architecture`) and sets
  `{arch}.ple.table_file` in the output to that file's name; tensors with
  the same GROUP share the file. Gufo's qwen4exp loader on `main` does not
  read that key yet; without `file=` the table stays in the output, which
  it does load.
- `i4r128`: Gufo's rotated 4-bit expert format
  (`src/runtime/quant/i4r128_store.hpp`), for
  `blk.N.ffn_{gate,up,down}_exps.weight` only; option `seed` (default 128).
  A layer's three expert tensors must all use it, with one seed. After the
  layer's last expert tensor come its five F16 sign tensors
  (`ffn_experts_rot.su`, `ffn_gate_exps_rot.sv`, `ffn_up_exps_rot.sv`,
  `ffn_down_exps_rot.su`, `ffn_down_exps_rot.sv`), drawn from numpy's
  `default_rng([seed, layer])` as `tools/i4r128/quantize.py` drew them, and
  the output gets `<arch>.experts.rotation = hadamard128`. The bytes equal
  `quantize.py`'s for the same inputs, seed and layers.
- `q6_k`: GGML Q6_K (`src/runtime/quant/ggml_quantize.hpp`), ggml's
  reference quantizer `quantize_row_q6_K_ref` without an importance matrix,
  no options. A row (ne0) must be a multiple of 256 values; other tensors are
  refused. The relative RMS error is about 0.018
  on Gaussian weights, and `--check` fails above 0.05. For example a Q6_K head
  from a BF16 source onto a base:
  `output\.weight  q6_k  from=src` before `.* copy`.

- `q8_0`: GGML Q8_0 with the qwen4exp loader's upload arithmetic
  (amax / 127, f16 scale, `lround`), so a BF16 tensor the loader would
  re-encode at upload (the HC mixers) gets the same bytes; no options. A row
  (ne0) must be a multiple of 32. `--check` fails above 0.02.

- `ht4patch`: a tensor already encoded as HT4
  (`src/runtime/quant/ht4_store.hpp`), taken from a patch input such as
  `tools/ht4/quantize.py` writes; needs `from=PATCH` and no worker. The
  primary input's tensor of the same name must have the same shape; the HT4
  bytes are copied unchanged, and after each tensor `X.weight` come its F16
  rotation vectors `X_rot.su` (cols) and `X_rot.sv` (rows) from the patch.
  The patch must carry a `*.dense.rotation = hadamard128` key, and the output
  gets `<arch>.dense.rotation = hadamard128`, which Gufo's qwen4exp loader
  needs for HT4 tensors.

`recipes/` holds ready recipes, e.g. `qwen4-35b-a3b-i4r128.recipe` (I4R128
experts in Qwen4-35B-A3B's trunk layers, from a BF16 source onto a base) and
`qwen4-35b-a3b-ht4.recipe` (an HT4 patch's dense projections of the trunk
layers and its head onto a base).

## Resuming and stopping

The work directory (`--work`, default `OUT.work`) holds `plan.json`, a
`done/` marker per finished tensor, `state/` files of workers that resume
part way, `report.tsv` and a copy of the recipe. Output is written to
`OUT.gguf.part` (and any side files' `.part`) at the planned offsets; a
tensor counts as done once its bytes are synced and its marker is written.
The `.part` files are renamed only when every tensor is done.

- Rerunning the same command resumes; a tensor that was cut off is written
  again at its offset. A finished output reports `already complete`. If a
  `.part` file is missing or damaged before any tensor is done, the `.part`
  files are made again and `state/` is cleared.
- A run whose plan differs from `plan.json` (recipe actions or options,
  inputs, input files' size or modification time, split size, encoder build)
  is refused with the differences listed. `--jobs` and `--threads` may change.
  To start over, remove the work directory and the `.part` files.
- `--only REGEX` converts only the matching tensors, for a pilot; the output
  stays `.part`. `--redo REGEX` converts the matching tensors again.
- SIGINT or SIGTERM stops scheduling and lets running tensors finish (exit
  status 128 + signal); a second signal kills the workers at once. If
  `$JOB_DRAIN` names a file that exists, the run finishes its running
  tensors, removes the file and exits with status 0. A failed tensor stops
  scheduling the same way and exits with status 1.

## Encoded-tensor cache

`--cache DIR` keeps every encoded tensor in DIR, shared between runs. A
later run, for example of a recipe variant, copies a stored tensor instead
of encoding it again when all of these match: tensor name; source file path,
size and modification time; the tensor's type, shape and offset; a hash of
its first, middle and last 64 KiB; format; options (a path option also by its
file's size and modification time); and the SHA-256 of the `gguf_encode`
binary. `--plan` shows such tensors as `cached`. `--redo` ignores the cache.
Nothing is evicted; remove files from DIR to free space.

## The worker

`gguf_encode` encodes one tensor per run:

```text
gguf_encode formats
gguf_encode size FMT NE0 [NE1 ...]
gguf_encode encode FMT NE0 [NE1 ...] --in FILE:OFFSET:TYPE --out FILE:OFFSET
    [--threads N] [--chunk-rows N] [--state FILE] [--check] [KEY=VALUE ...]
```

`--chunk-rows` sets the rows per piece (default: about 64 MiB of f32),
rounded down to whole row groups of formats that couple rows (i4r128: 128).
`--state` names a file where a format that resumes part way keeps its
progress; `convert.py` passes `WORK/state/<tensor>`.

It reads the source rows in pieces with positional reads through
`src/runtime/quant/ggml_dequant` (any GGML type it decodes), drops them from
the page cache, writes the encoded bytes at the given offset and syncs them.
A format is one `encode_<name>.cpp` that registers a `Format`
(`encode_format.hpp`), listed in `GUFO_CONVERT_FORMATS` in `CMakeLists.txt`,
plus `formats/<name>.py` declaring its recipe options, the worker options it
passes per tensor and any side tensors. `i4r128` takes its signs as worker
options `su=HEX sv=HEX`: bit i (byte i / 8, bit i % 8) is set where sign i is
-1.

## Checks

```sh
python3 tools/convert/test_gguf.py
python3 tools/convert/test_recipe.py
GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_convert.py
GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_i4r128.py
GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_encoders.py
GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_q6_k.py
python3 tools/convert/test_ht4patch.py
```

`test_encoders.py` needs the real worker: it checks the fp8g bytes, the
side file, and a run resumed within its second pass.
`test_q6_k.py` needs it too: the q6_k bytes equal a Python port of ggml's
reference quantizer, and the decode error is checked.

`test_convert.py` runs on synthetic GGUFs with a stand-in worker; with
`GUFO_CONVERT_ENCODER` set it also checks that the real worker writes the
same bytes. `test_i4r128.py` checks the sign draw and the plan, and with numpy
that the output equals `tools/i4r128/quantize.py`'s, through a numpy stand-in
worker and, with `GUFO_CONVERT_ENCODER`, the real one. `test_ht4patch.py`
merges a synthetic HT4 patch onto a Q8_0 base and checks the output's
tensors, bytes, vectors and key, and the refusals. The converter itself uses
only the Python 3 standard library.
