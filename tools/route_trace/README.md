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
Each request (`Session::Sync`) also writes a marker with its prompt length
and the first position it computes. The layout is documented in
`src/families/qwen/qwen4exp_engine/route_trace.hpp`.

| Script | Purpose |
| --- | --- |
| `read_trace.py` | Parser, per-path summary, and `--npz` export of ids/w `[T, L, k]` per cache position and request segment (latest record wins) |
| `analyze.py` | Union per pass and layer against `k * rows`, token-to-token and step-to-step carry-over, and LRU/static cache replay at budgets, by path |

`python3 tools/route_trace/analyze.py --self-test` checks both scripts on a
synthetic trace and, with a C++ compiler, the engine's writer
(`route_trace_selftest.cpp`). It needs no GPU or numpy.
