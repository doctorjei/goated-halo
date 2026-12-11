#!/usr/bin/env python3
"""Routing-trace analyses for concentrated routing (GUFO_ROUTE_TRACE).

All by path (prefill, decode, verify, draft), per layer and averaged:

  union    distinct experts per pass per layer (a verify step's union over
           its rows) against k * rows, the count without any sharing;
  carry    token to token: the share of a position's k experts that the
           previous position of the same session also chose; step to step:
           the share of a pass's union already in the previous pass's union;
  replay   expert cache replay at budgets (default 64/128/192/256 of 512):
           each pass loads its union; LRU keeps the most recently used
           experts, static pins the trace's most frequent ones (an in-sample
           oracle). Hit rate = union experts already resident / union size.

    python3 analyze.py TRACE [--layers 0,1,2] [--budgets 64,128] [--per-layer]
    python3 analyze.py --self-test
"""

import argparse
import os
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_trace  # noqa: E402

ROUTED = ("prefill", "decode", "verify", "draft")


def steps(records, path, layers=None):
    """{(session, layer): [(pass, union set, rows, k)]} in file order.

    A pass's records of one layer (one per session run) are one step; a
    padded first row is a copy and is left out, and a last_only record
    counts only its last row (the only one whose experts ran)."""
    out = defaultdict(OrderedDict)
    for r in records:
        if r.path != path or (layers is not None and r.layer not in layers):
            continue
        key = (r.session, r.layer)
        start = r.n - 1 if r.has("last_only") else 1 if r.has("pad_first") else 0
        step = out[key].setdefault(r.pass_id, [set(), 0, r.k])
        for i in range(start, r.n):
            step[0].update(r.row(i))
        step[1] += r.n - start
    return {key: [(p, s[0], s[1], s[2]) for p, s in v.items()] for key, v in out.items()}


def union_stats(st):
    """{layer: {rows: [sum union, sum k*rows, steps]}}."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for (_, layer), seq in st.items():
        for _, u, rows, k in seq:
            if rows == 0:
                continue
            acc = out[layer][rows]
            acc[0] += len(u)
            acc[1] += k * rows
            acc[2] += 1
    return out


def carry_tokens(records, path, layers=None):
    """{layer: [shared, total]}: picks shared with the previous position."""
    table = read_trace.positions(records, {path}, layers=layers)
    out = defaultdict(lambda: [0, 0])
    for per_layer in table.values():
        for layer, rows in per_layer.items():
            for p in sorted(rows):
                prev = rows.get(p - 1)
                if prev is None:
                    continue
                cur = rows[p][0]
                out[layer][0] += len(set(cur) & set(prev[0]))
                out[layer][1] += len(cur)
    return out


def carry_steps(st):
    """{layer: [union experts also in the previous step's union, union sum]}."""
    out = defaultdict(lambda: [0, 0])
    for (_, layer), seq in st.items():
        for (_, prev, _, _), (_, cur, _, _) in zip(seq, seq[1:]):
            out[layer][0] += len(cur & prev)
            out[layer][1] += len(cur)
    return out


def replay_lru(seq, budget):
    """(hits, demand) of an LRU cache of `budget` experts over union steps."""
    cache = OrderedDict()
    hits = demand = 0
    for _, u, _, _ in seq:
        demand += len(u)
        for e in sorted(u):
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                cache[e] = True
        while len(cache) > budget:
            cache.popitem(last=False)
    return hits, demand


def replay_static(seq, budget):
    """(hits, demand) with the `budget` most frequent experts pinned."""
    freq = Counter(e for _, u, _, _ in seq for e in u)
    pinned = {e for e, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:budget]}
    demand = sum(len(u) for _, u, _, _ in seq)
    hits = sum(len(u & pinned) for _, u, _, _ in seq)
    return hits, demand


def replay(st, budgets):
    """{policy: {budget: {layer: [hits, demand]}}}."""
    out = {"lru": {}, "static": {}}
    for b in budgets:
        for name, fn in (("lru", replay_lru), ("static", replay_static)):
            per = defaultdict(lambda: [0, 0])
            for (_, layer), seq in st.items():
                h, d = fn(seq, b)
                per[layer][0] += h
                per[layer][1] += d
            out[name][b] = per
    return out


def ratio(a, b):
    return a / b if b else float("nan")


def total(per_layer):
    return (sum(v[0] for v in per_layer.values()), sum(v[1] for v in per_layer.values()))


def analyze(records, budgets, layers=None):
    """Every analysis of every routed path present, as a dict."""
    res = {}
    for path in ROUTED:
        if not any(r.path == path for r in records):
            continue
        st = steps(records, path, layers)
        res[path] = {
            "union": union_stats(st),
            "carry_tokens": carry_tokens(records, path, layers),
            "carry_steps": carry_steps(st),
            "replay": replay(st, budgets),
        }
    return res


def report(res, budgets, per_layer=False):
    lines = []
    for path, r in res.items():
        lines.append(f"== {path}")
        by_rows = defaultdict(lambda: [0, 0, 0])
        for rows_map in r["union"].values():
            for rows, (u, kr, n) in rows_map.items():
                acc = by_rows[rows]
                acc[0] += u
                acc[1] += kr
                acc[2] += n
        lines.append("union per step per layer (mean distinct experts / k*rows, by rows):")
        for rows in sorted(by_rows):
            u, kr, n = by_rows[rows]
            lines.append(f"  rows {rows:>5}: union {u / n:8.2f}  k*rows {kr / n:8.1f}  "
                         f"ratio {ratio(u, kr):.4f}  layer-steps {n}")
        a, b = total(r["carry_tokens"])
        lines.append(f"carry token->token: {ratio(a, b):.4f} of picks ({b} picks)")
        a, b = total(r["carry_steps"])
        lines.append(f"carry step->step:   {ratio(a, b):.4f} of union experts ({b} experts)")
        for policy in ("lru", "static"):
            cells = []
            for bud in budgets:
                h, d = total(r["replay"][policy][bud])
                cells.append(f"{bud}: {ratio(h, d):.4f}")
            lines.append(f"replay {policy:>6} hit rate  " + "  ".join(cells))
        if per_layer:
            lines.append("per layer: union ratio, carry token, carry step, "
                         + ", ".join(f"lru@{b}" for b in budgets))
            for layer in sorted(r["union"]):
                u = sum(v[0] for v in r["union"][layer].values())
                kr = sum(v[1] for v in r["union"][layer].values())
                ct = r["carry_tokens"].get(layer, [0, 0])
                cs = r["carry_steps"].get(layer, [0, 0])
                lru = [ratio(*r["replay"]["lru"][b][layer]) for b in budgets]
                lines.append(f"  L{layer:>3}: {ratio(u, kr):.4f} {ratio(*ct):.4f} "
                             f"{ratio(*cs):.4f} " + " ".join(f"{x:.4f}" for x in lru))
    return "\n".join(lines)


def self_test():
    """Synthetic trace with hand-computed answers; also reads a trace the C++
    writer produced when a compiler is available (route_trace_selftest.cpp)."""
    R = read_trace.Record
    k = 2
    recs = [
        R("request", 0, -1, 5, 0, 0, 0, 7),
        # Prefill pass 1: positions 0-2, layers 0 and 1.
        R("prefill", 0, 0, 3, k, 0, 1, 7, [1, 2, 1, 3, 4, 5], [.5] * 6),
        R("prefill", 0, 1, 3, k, 0, 1, 7, [9, 8, 9, 8, 9, 8], [.5] * 6),
        # Decode pass 2 at position 3.
        R("decode", 0, 0, 1, k, 3, 2, 7, [1, 2], [.6, .4]),
        R("decode", 0, 1, 1, k, 3, 2, 7, [9, 7], [.6, .4]),
        # Verify pass 3 at 4-6 (rows {1,2},{2,3},{3,4}: union 4 of 6).
        R("verify", 0, 0, 3, k, 4, 3, 7, [1, 2, 2, 3, 3, 4], [.5] * 6),
        R("verify", 0, 1, 3, k, 4, 3, 7, [9, 8, 9, 8, 9, 8], [.5] * 6),
        # Verify pass 4 re-verifies 5-6 after a rollback (latest wins).
        R("verify", 0, 0, 2, k, 5, 4, 7, [5, 6, 5, 7], [.5] * 4),
        R("verify", 0, 1, 2, k, 5, 4, 7, [1, 2, 1, 2], [.5] * 4),
        # Draft pass 5 (MTP layer 2), padded first row.
        R("draft", read_trace.FLAGS["pad_first"], 2, 2, k, 6, 5, 7, [0, 0, 3, 4], [.5] * 4),
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.bin")
        read_trace.write(path, recs)
        back = read_trace.read(path)
    assert [(r.path, r.layer, r.n, r.pos, r.pass_id) for r in back] == \
        [(r.path, r.layer, r.n, r.pos, r.pass_id) for r in recs]
    assert back[5].row(2) == (3, 4) and abs(back[3].weights(0)[0] - .6) < 1e-6

    # Export: decode+verify rows 3..6, latest record wins at 5 and 6.
    ids, w, pos, path_codes, layers, session, seg = read_trace.export(back, {"decode", "verify"})
    assert pos == [3, 4, 5, 6] and layers == [0, 1] and session == 7 and seg == [0] * 4
    assert ids[0] == [(1, 2), (9, 7)] and ids[2] == [(5, 6), (1, 2)] and ids[3][0] == (5, 7)
    assert path_codes == [1, 2, 2, 2]

    res = analyze(back, [2, 4])
    u = res["verify"]["union"][0]
    assert u[3] == [4, 6, 1] and u[2] == [3, 4, 1], u   # {1,2,3,4}; {5,6,7}
    # Layer 0 verify, positions 4-6 after latest-wins: {1,2},{5,6},{5,7}.
    assert res["verify"]["carry_tokens"][0] == [1, 4]
    # Step carry, layer 0: pass 4 union {5,6,7} shares nothing with {1,2,3,4}.
    assert res["verify"]["carry_steps"][0] == [0, 3]
    # LRU at 2, layer 0: step1 {1,2,3,4} 0 hits, keeps {3,4}; step2 {5,6,7}: 0.
    assert res["verify"]["replay"]["lru"][2][0] == [0, 7]
    # Static at 4, layer 0: top four of {1,2,3,4,5,6,7} by frequency (ties by id)
    # pins {1,2,3,4}: hits 4 of 7.
    assert res["verify"]["replay"]["static"][4][0] == [4, 7]
    # Prefill layer 0 carry: {1,2}->{1,3} shares 1, {1,3}->{4,5} shares 0.
    assert res["prefill"]["carry_tokens"][0] == [1, 4]
    # Draft: padding row skipped, so one row {3,4}.
    assert res["draft"]["union"][2][1] == [2, 2, 1]
    report(res, [2, 4], per_layer=True)

    # A second request that resets the session starts a new segment: its
    # rows neither overwrite nor interleave with the first request's.
    F = read_trace.FLAGS
    more = back + [
        R("request", F["reset"], -1, 2, 0, 0, 0, 7),
        R("decode", 0, 0, 1, k, 2, 6, 7, [8, 9], [.5, .5]),
        R("decode", 0, 1, 1, k, 2, 6, 7, [3, 4], [.5, .5]),
        R("decode", 0, 0, 1, k, 3, 7, 7, [8, 1], [.5, .5]),
        R("decode", 0, 1, 1, k, 3, 7, 7, [3, 1], [.5, .5]),
    ]
    ids, _, pos, _, _, _, seg = read_trace.export(more, {"decode", "verify"})
    assert pos == [3, 4, 5, 6, 2, 3] and seg == [0, 0, 0, 0, 1, 1], (pos, seg)
    assert ids[1][0] == (1, 2) and ids[5][0] == (8, 1)
    # Layer 0 decode carry: only 2->3 of the second request ({8,9}->{8,1}).
    assert analyze(more, [2])["decode"]["carry_tokens"][0] == [1, 2]
    # last_only: only the final row's experts ran, so the union is that row.
    lo = [R("draft", F["last_only"], 2, 3, k, 0, 1, 7, [1, 2, 3, 4, 5, 6], [.5] * 6)]
    assert analyze(lo, [2])["draft"]["union"][2][1] == [2, 2, 1]

    cpp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_trace_selftest.cpp")
    cxx = os.environ.get("CXX", "c++")
    from shutil import which
    if which(cxx) is None:
        print("self-test ok (C++ writer check skipped: no compiler)")
        return
    root = os.path.abspath(os.path.join(os.path.dirname(cpp), "..", ".."))
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "writer")
        subprocess.run([cxx, "-std=c++20", "-O1", "-I", root, cpp, "-o", exe], check=True)
        trace = os.path.join(d, "cpp.bin")
        env = dict(os.environ, GUFO_ROUTE_TRACE=trace, GUFO_ROUTE_TRACE_LAYERS="3,40")
        subprocess.run([exe], check=True, env=env)
        got = read_trace.read(trace)
    assert [(r.path, r.layer, r.n, r.k, r.pos, r.pass_id, r.flags) for r in got] == [
        ("request", -1, 12, 0, 4, 0, read_trace.FLAGS["reset"]),
        ("verify", 3, 2, 3, 100, 9, read_trace.FLAGS["wide"]),
        ("draft", 40, 1, 3, 101, 10, read_trace.FLAGS["kv_only"]),
    ], got
    assert got[0].session == 0x1234
    assert got[1].row(1) == (4, 5, 6) and abs(got[1].weights(1)[2] - 0.25) < 1e-6
    print("self-test ok (Python and C++ writer)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--layers", help="comma-separated layers (default all)")
    ap.add_argument("--budgets", default="64,128,192,256")
    ap.add_argument("--per-layer", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.trace:
        ap.error("a trace file is required")
    layers = {int(x) for x in args.layers.split(",")} if args.layers else None
    budgets = [int(x) for x in args.budgets.split(",")]
    records = read_trace.read(args.trace)
    print(read_trace.summary(records))
    print(report(analyze(records, budgets, layers), budgets, args.per_layer))


if __name__ == "__main__":
    main()
