# Routing traces

`GUFO_ROUTE_TRACE=<file>` makes the qwen4exp engine append the routed-expert
choice of every MoE routing call to `<file>`; `GUFO_ROUTE_TRACE_LAYERS=a,b,..`
keeps only those layers (the MTP draft block is layer `num_layers`). The
trace is measurement only: outputs do not change, and with the variable unset
the engine pays one static load per pass. Traced runs are slower: decode and
draft passes run eagerly instead of replaying graphs, and every traced layer
waits for its routing.

Each record names its path (`prefill`, `decode`, `verify`, `draft`), layer,
row count, k, the absolute cache position of its first row, a pass counter
and a session tag, followed by the ids and the renormalized top-k weights.
Format version 2 adds each chosen expert's output size: the L2 norm of
`y_e = W_down(SiLU(W_gate x) * (W_up x))` for that row, as the MoE epilogue
reads it and before the router weight, so `w * |y_e|` is the expert's
contribution norm. Records also carry the shared expert's output norm
(before its gate) and its gate logit (the epilogue adds
`sigmoid(logit) * y_shared`). The norms are read from the per-slot expert
output rows every route already writes before the weighted sum (F32, or F16
on the WMMA and I4R128 prompt routes, where the I4R128 rows are taken through
the same `sv_down * H` rotation the combine applies), by kernels that only
read those rows and write trace-only memory. Rows whose routed experts did
not run (`last_only` catch-up) read NaN. Each request (`Session::Sync`) also
writes a marker with its prompt length and the first position it computes.
The layout is documented in
`src/families/qwen/qwen4exp_engine/route_trace.hpp`; `read_trace.py` reads
versions 1 and 2.

| Script | Purpose |
| --- | --- |
| `read_trace.py` | Parser, per-path summary, and `--npz` export of ids/w/ynorm `[T, L, k]` (moe-expert-sets' routing layout) and shared_norm/shared_logit `[T, L]` per cache position and request segment (latest record wins) |
| `analyze.py` | Union per pass and layer against `k * rows`, token-to-token and step-to-step carry-over, and LRU/static cache replay at budgets (hit and share-mass hit rates), by path; `--measure contribution --cover P` counts only each row's fewest experts carrying P of its contribution |

`python3 tools/route_trace/analyze.py --self-test` checks both scripts on a
synthetic trace and, with a C++ compiler, the engine's writer
(`route_trace_selftest.cpp`). It needs no GPU or numpy.
