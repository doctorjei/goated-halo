# HT4 encoder

HT4 is defined by its decoder (public hgn-spec 1.1.0, `src/runtime/quant/ht4_store.hpp`): a circular trellis
bitstream per 16 x 16 tile, a fixed codebook of 16-bit states, and the 128-point rotation with its f16 vectors `su`
(columns) and `sv` (rows). Gufo reads HT4 tensors from any writer. This tool writes them: `EncodeHt4`, beside the
decoder, is a least-squares trellis search (Viterbi over the 65,536 states, a second pass closing the circle) with
random column and row signs and least-squares row scales. `EncodeHt4Ldlq` runs the same search column block by
column block, feeding each block's error into the targets of the later blocks (block LDLQ), to minimize the error in
the layer's outputs for given input second moments H = E[x x^T] instead of the weight error. Encoders may differ in
search, weighting and seeds; every one of them decodes the same way.

```sh
cmake --build build --target ht4_encode
python3 tools/ht4/quantize.py --source dense.gguf --out ht4-patch.gguf \
  --encoder build/ht4_encode [--names names.txt] [--hessians hessians.bin] [--jobs 3]
```

- The source holds the matrices to encode as Q8_0, BF16, F16 or F32; `--names` limits the run to listed tensors.
- The output is a patch GGUF: each `X.weight` as HT4 (type 65) with `X_rot.su` and `X_rot.sv`, and
  `qwen4exp.dense.rotation = hadamard128`. Swap its tensors into a model file to use them.
- `--stats` takes per-column input mean squares by tensor name (calibration); listed matrices are encoded for the
  activation-weighted error. The column weights go into `su`, so the file still decodes to the matrix.
- `--hessians` takes the upper triangle of E[x x^T] per projection input (calibration; one record may name several
  tensors that read the same input); listed matrices are LDLQ-encoded. `--damp` (default 0.01) adds that fraction of
  the mean diagonal before factoring, `--no-refit` keeps the plain row scales. `errors.tsv` then also reports the
  output error tr(E H E^T) / tr(W H W^T).
- `--jobs N` runs N encoders at once. LDLQ searches one 16-column block at a time, which leaves a GPU search mostly
  idle; separate tensors fill the gaps. The results do not depend on N.
- Each tensor's result is kept in the work folder, so a rerun continues after the last finished tensor; per-tensor
  errors go to `errors.tsv`.
- `--search-lib` loads a shared library exporting `int Ht4SearchTiles(const float*, unsigned short*, long)` that
  replaces the CPU search with one giving the same states (for example a GPU build); `ht4_encode` checks nothing
  about it beyond the call succeeding, so test a new library against the CPU search first.
- Needs Python 3. Check: `test_quantize.py` (a synthetic GGUF end to end: plain, with statistics, with Hessians, and
  with --jobs).
