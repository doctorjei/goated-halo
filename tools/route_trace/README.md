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
Format version 3 (what the engine writes now; a superset of version 2)
adds one `pass` record per traced pass and run (session): steady-clock
nanoseconds at the pass's start and at its end (after its stream drained),
and for a verify pass the sources of its drafted tokens (`mtp`, `lookup`,
`grammar`, `dflash`) with their counts, so draft-to-verify lead times are
measured. `GUFO_ROUTE_TRACE_TOPK=K` (K > k) also records, per row, the
router's softmax probabilities before renormalization (the order the
selection uses) for the k chosen experts and for ranks k+1..K, those ranks'
expert ids, and the logits' log-sum-exp; they are recomputed on the host
from the router logits the selection read, and routing does not change.
Output norms of ranks past k are not recorded: they would need those
experts computed: K / k times the routed expert work and weight reads per
row (3.2 times for K = 32, k = 10), which the trace does not run.
The layout is documented in
`src/families/qwen/qwen4exp_engine/route_trace.hpp`; `read_trace.py` reads
versions 1 to 3.

`GUFO_MOE_SKIP_CONTRIB=f` (0 < f < 1) is a research switch, not a trace:
after the routed experts of a row ran, it zeroes the router weight of the
row's lowest-contribution experts (renormalized weight x output norm) while
their cumulative share of the row's contribution stays below f, and leaves
the other weights as they are. It simulates skipped expert reads for
quality measurements (perplexity, agreement) on every MoE layer, MTP block
included, and runs passes eagerly. Combined with a trace, skipped experts
show weight 0. Unset, nothing changes.

| Script | Purpose |
| --- | --- |
| `read_trace.py` | Parser, per-path summary, and `--npz` export of ids/w/ynorm `[T, L, k]` (moe-expert-sets' routing layout), shared_norm/shared_logit `[T, L]` and, with top-K, extra_ids `[T, L, K-k]` and probs `[T, L, K]`, per cache position and request segment (latest record wins) |
| `analyze.py` | Union per pass and layer against `k * rows`, token-to-token and step-to-step carry-over, and LRU/static cache replay at budgets (hit and share-mass hit rates), by path; `--measure contribution --cover P` counts only each row's fewest experts carrying P of its contribution; with pass records, ms per pass by path, verify passes by draft source, and the gap from a draft pass's end to the next verify pass's start |

`python3 tools/route_trace/analyze.py --self-test` checks both scripts on a
synthetic trace and, with a C++ compiler, the engine's writer
(`route_trace_selftest.cpp`). It needs no GPU or numpy.
