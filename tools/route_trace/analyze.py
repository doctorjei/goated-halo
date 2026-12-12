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
           oracle). Hit rate = union experts already resident / union size;
           mass hit rate = the share mass (--measure) of the pass's picks
           whose expert was already resident / all of it.

--measure sets each pick's share of its row: pick (1/k), weight (the
renormalized router weight) or contribution (router weight x expert output
norm, normalized over the row, as moe-expert-sets' census does; needs a
version 2 trace with norms). --cover P keeps of each row only its fewest
picks reaching share P (largest first), so union, carry and replay count the
experts that carry P of the row; mass hit rates still count every pick.

A version 3 trace's pass records add per pass timings: passes and mean and
median ms per pass by path, verify passes by draft source (mtp, lookup,
grammar, dflash) with their drafted tokens, and the gap from the end of the
session's latest draft pass to each verify pass's start (ms; the lead a
draft-driven prefetch would have).

    python3 analyze.py TRACE [--layers 0,1,2] [--budgets 64,128] [--per-layer]
    python3 analyze.py TRACE --measure contribution --cover 0.9
    python3 analyze.py --self-test
"""

import argparse
import bisect
import os
import statistics
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_trace  # noqa: E402

ROUTED = ("prefill", "decode", "verify", "draft")


MEASURES = ("pick", "weight", "contribution")


def row_shares(w, norms, measure):
    """Each pick's share of its row (sums to 1) under `measure`."""
    k = len(w)
    if measure == "pick":
        return [1.0 / k] * k
    if measure == "weight":
        vals = list(w)
    else:
        if any(x != x for x in norms):
            raise ValueError("--measure contribution needs expert output norms "
                             "(a version 2 trace whose rows all carry them)")
        vals = [a * b for a, b in zip(w, norms)]
    t = sum(vals)
    return [v / t for v in vals] if t > 0 else [1.0 / k] * k


def picks(ids, w, norms, measure="pick", cover=None):
    """({expert: share} of every pick, the experts kept under `cover`)."""
    sh = row_shares(w, norms, measure)
    mass = Counter()
    for e, x in zip(ids, sh):
        mass[e] += x
    if cover is None:
        return mass, set(ids)
    keep, acc = set(), 0.0
    for j in sorted(range(len(ids)), key=lambda j: (-sh[j], j)):
        if acc >= cover - 1e-9:
            break
        keep.add(ids[j])
        acc += sh[j]
    return mass, keep


def steps(records, path, layers=None, measure="pick", cover=None):
    """{(session, layer): [(pass, union set, rows, k, mass, kept)]} in file
    order: mass {expert: share mass of its picks}, kept = picks kept.

    A pass's records of one layer (one per session run) are one step; a
    padded first row is a copy and is left out, and a last_only record
    counts only its last row (the only one whose experts ran)."""
    out = defaultdict(OrderedDict)
    for r in records:
        if r.path != path or (layers is not None and r.layer not in layers):
            continue
        key = (r.session, r.layer)
        start = r.n - 1 if r.has("last_only") else 1 if r.has("pad_first") else 0
        step = out[key].setdefault(r.pass_id, [set(), 0, r.k, Counter(), 0])
        for i in range(start, r.n):
            mass, keep = picks(r.row(i), r.weights(i), r.norms(i), measure, cover)
            step[0].update(keep)
            step[3].update(mass)
            step[4] += len(keep)
        step[1] += r.n - start
    return {key: [(p, s[0], s[1], s[2], s[3], s[4]) for p, s in v.items()]
            for key, v in out.items()}


def union_stats(st):
    """{layer: {rows: [sum union, sum k*rows, steps, kept picks]}}."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for (_, layer), seq in st.items():
        for _, u, rows, k, _, kept in seq:
            if rows == 0:
                continue
            acc = out[layer][rows]
            acc[0] += len(u)
            acc[1] += k * rows
            acc[2] += 1
            acc[3] += kept
    return out


def carry_tokens(records, path, layers=None, measure="pick", cover=None):
    """{layer: [shared, total]}: kept picks shared with the previous
    position's kept picks. Under --measure contribution a row without norms
    (a last_only record's rows whose experts did not run) has no kept picks
    and is left out."""
    table = read_trace.positions(records, {path}, layers=layers)
    out = defaultdict(lambda: [0, 0])
    for per_layer in table.values():
        for layer, rows in per_layer.items():
            def kept(p):
                ids, w, _, norms = rows[p][:4]
                if measure == "contribution" and any(x != x for x in norms):
                    return None
                return picks(ids, w, norms, measure, cover)[1]
            for p in sorted(rows):
                if p - 1 not in rows:
                    continue
                cur, prev = kept(p), kept(p - 1)
                if cur is None or prev is None:
                    continue
                out[layer][0] += len(cur & prev)
                out[layer][1] += len(cur)
    return out


def carry_steps(st):
    """{layer: [union experts also in the previous step's union, union sum]}."""
    out = defaultdict(lambda: [0, 0])
    for (_, layer), seq in st.items():
        for prev, cur in zip((x[1] for x in seq), (x[1] for x in seq[1:])):
            out[layer][0] += len(cur & prev)
            out[layer][1] += len(cur)
    return out


def replay_lru(seq, budget):
    """(hits, demand, mass hit, mass) of an LRU cache of `budget` experts
    over union steps."""
    cache = OrderedDict()
    hits = demand = 0
    mass_hit = mass_all = 0.0
    for _, u, _, _, mass, _ in seq:
        demand += len(u)
        mass_hit += sum(m for e, m in mass.items() if e in cache)
        mass_all += sum(mass.values())
        for e in sorted(u):
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                cache[e] = True
        while len(cache) > budget:
            cache.popitem(last=False)
    return hits, demand, mass_hit, mass_all


def replay_static(seq, budget):
    """(hits, demand, mass hit, mass) with the `budget` most frequent
    experts (in the steps' unions) pinned."""
    freq = Counter(e for x in seq for e in x[1])
    pinned = {e for e, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:budget]}
    demand = sum(len(x[1]) for x in seq)
    hits = sum(len(x[1] & pinned) for x in seq)
    mass_hit = sum(m for x in seq for e, m in x[4].items() if e in pinned)
    mass_all = sum(sum(x[4].values()) for x in seq)
    return hits, demand, mass_hit, mass_all


def replay(st, budgets):
    """{policy: {budget: {layer: [hits, demand, mass hit, mass]}}}."""
    out = {"lru": {}, "static": {}}
    for b in budgets:
        for name, fn in (("lru", replay_lru), ("static", replay_static)):
            per = defaultdict(lambda: [0, 0, 0.0, 0.0])
            for (_, layer), seq in st.items():
                for j, v in enumerate(fn(seq, b)):
                    per[layer][j] += v
            out[name][b] = per
    return out


def ratio(a, b):
    return a / b if b else float("nan")


def total(per_layer, first=0):
    """Sums of columns `first` and `first + 1` over layers."""
    return (sum(v[first] for v in per_layer.values()),
            sum(v[first + 1] for v in per_layer.values()))


def analyze(records, budgets, layers=None, measure="pick", cover=None):
    """Every analysis of every routed path present, as a dict."""
    res = {}
    for path in ROUTED:
        if not any(r.path == path for r in records):
            continue
        st = steps(records, path, layers, measure, cover)
        res[path] = {
            "union": union_stats(st),
            "carry_tokens": carry_tokens(records, path, layers, measure, cover),
            "carry_steps": carry_steps(st),
            "replay": replay(st, budgets),
        }
    return res


def report(res, budgets, per_layer=False, measure="pick", cover=None):
    lines = [f"measure {measure}" + (f", cover {cover}" if cover is not None else "")]
    for path, r in res.items():
        lines.append(f"== {path}")
        by_rows = defaultdict(lambda: [0, 0, 0, 0])
        for rows_map in r["union"].values():
            for rows, vals in rows_map.items():
                for j, v in enumerate(vals):
                    by_rows[rows][j] += v
        lines.append("union per step per layer (mean distinct experts / k*rows, by rows; "
                     "kept = picks per row kept):")
        for rows in sorted(by_rows):
            u, kr, n, kept = by_rows[rows]
            lines.append(f"  rows {rows:>5}: union {u / n:8.2f}  k*rows {kr / n:8.1f}  "
                         f"ratio {ratio(u, kr):.4f}  kept {kept / (n * rows):6.2f}  "
                         f"layer-steps {n}")
        a, b = total(r["carry_tokens"])
        lines.append(f"carry token->token: {ratio(a, b):.4f} of picks ({b} picks)")
        a, b = total(r["carry_steps"])
        lines.append(f"carry step->step:   {ratio(a, b):.4f} of union experts ({b} experts)")
        for policy in ("lru", "static"):
            cells, mass = [], []
            for bud in budgets:
                h, d = total(r["replay"][policy][bud])
                cells.append(f"{bud}: {ratio(h, d):.4f}")
                h, d = total(r["replay"][policy][bud], 2)
                mass.append(f"{bud}: {ratio(h, d):.4f}")
            lines.append(f"replay {policy:>6} hit rate       " + "  ".join(cells))
            lines.append(f"replay {policy:>6} mass hit rate  " + "  ".join(mass))
        if per_layer:
            lines.append("per layer: union ratio, carry token, carry step, "
                         + ", ".join(f"lru@{b}" for b in budgets))
            for layer in sorted(r["union"]):
                u = sum(v[0] for v in r["union"][layer].values())
                kr = sum(v[1] for v in r["union"][layer].values())
                ct = r["carry_tokens"].get(layer, [0, 0])
                cs = r["carry_steps"].get(layer, [0, 0])
                lru = [ratio(*r["replay"]["lru"][b][layer][:2]) for b in budgets]
                lines.append(f"  L{layer:>3}: {ratio(u, kr):.4f} {ratio(*ct):.4f} "
                             f"{ratio(*cs):.4f} " + " ".join(f"{x:.4f}" for x in lru))
    return "\n".join(lines)


def pass_stats(records):
    """Pass timings from version 3 pass records (see the module doc)."""
    infos = [(r, r.pass_info()) for r in records if r.path == "pass"]
    ms = defaultdict(list)
    sources, drafted = Counter(), Counter()
    drafts = defaultdict(list)  # session: sorted draft end times
    for r, i in infos:
        ms[i["path"]].append((i["end_ns"] - i["start_ns"]) / 1e6)
        if i["path"] == "draft":
            drafts[r.session].append(i["end_ns"])
    for ends in drafts.values():
        ends.sort()
    gaps = []
    for r, i in infos:
        if i["path"] != "verify":
            continue
        sources["+".join(sorted(i["sources"])) or "none"] += 1
        for name in ("model", "lookup", "grammar"):
            drafted[name] += i[name]
        ends = drafts.get(r.session, [])
        j = bisect.bisect_right(ends, i["start_ns"])
        if j:
            gaps.append((i["start_ns"] - ends[j - 1]) / 1e6)
    return {"ms": dict(ms), "sources": sources, "drafted": drafted, "gaps": gaps}


def pass_report(st):
    lines = ["== passes (ms per pass: mean, median)"]
    for path, v in sorted(st["ms"].items()):
        lines.append(f"  {path:>7}: {len(v)} passes, {statistics.fmean(v):.3f}, "
                     f"{statistics.median(v):.3f}")
    if st["sources"]:
        lines.append("  verify by draft source: " + ", ".join(
            f"{k} {v}" for k, v in sorted(st["sources"].items())))
        lines.append("  verify drafted tokens: " + ", ".join(
            f"{k} {v}" for k, v in sorted(st["drafted"].items())))
    g = st["gaps"]
    if g:
        q = statistics.quantiles(g, n=10) if len(g) > 1 else [g[0]] * 9
        lines.append(f"  draft end -> verify start (ms): n {len(g)}, mean "
                     f"{statistics.fmean(g):.3f}, median {statistics.median(g):.3f}, "
                     f"p10 {q[0]:.3f}, p90 {q[-1]:.3f}")
    return "\n".join(lines)


def self_test():
    """Synthetic trace with hand-computed answers; also reads a trace the C++
    writer produced when a compiler is available (route_trace_selftest.cpp)."""
    R = read_trace.Record
    F = read_trace.FLAGS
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
        R("draft", F["pad_first"], 2, 2, k, 6, 5, 7, [0, 0, 3, 4], [.5] * 4),
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.bin")
        read_trace.write(path, recs, version=1)
        back = read_trace.read(path)
        # Version 2 without norms reads the same.
        path2 = os.path.join(d, "t2.bin")
        read_trace.write(path2, recs)
        back2 = read_trace.read(path2)
    key = [(r.path, r.layer, r.n, r.pos, r.pass_id) for r in recs]
    assert [(r.path, r.layer, r.n, r.pos, r.pass_id) for r in back] == key
    assert [(r.path, r.layer, r.n, r.pos, r.pass_id) for r in back2] == key
    assert back[5].row(2) == (3, 4) and abs(back[3].weights(0)[0] - .6) < 1e-6
    assert not back[3].ynorm and all(x != x for x in back[3].norms(0))

    # Export: decode+verify rows 3..6, latest record wins at 5 and 6.
    e = read_trace.export(back, {"decode", "verify"})
    assert e["pos"] == [3, 4, 5, 6] and e["layers"] == [0, 1] and e["session"] == 7
    assert e["seg"] == [0] * 4
    ids = e["ids"]
    assert ids[0] == [(1, 2), (9, 7)] and ids[2] == [(5, 6), (1, 2)] and ids[3][0] == (5, 7)
    assert e["path"] == [1, 2, 2, 2]

    res = analyze(back, [2, 4])
    u = res["verify"]["union"][0]
    assert u[3] == [4, 6, 1, 6] and u[2] == [3, 4, 1, 4], u   # {1,2,3,4}; {5,6,7}
    # Layer 0 verify, positions 4-6 after latest-wins: {1,2},{5,6},{5,7}.
    assert res["verify"]["carry_tokens"][0] == [1, 4]
    # Step carry, layer 0: pass 4 union {5,6,7} shares nothing with {1,2,3,4}.
    assert res["verify"]["carry_steps"][0] == [0, 3]
    # LRU at 2, layer 0: step1 {1,2,3,4} 0 hits, keeps {3,4}; step2 {5,6,7}: 0.
    assert res["verify"]["replay"]["lru"][2][0][:2] == [0, 7]
    # Static at 4, layer 0: top four of {1,2,3,4,5,6,7} by frequency (ties by id)
    # pins {1,2,3,4}: hits 4 of 7; pick mass: step 1 all 3 rows (3.0), step 2
    # none of 2 rows.
    assert res["verify"]["replay"]["static"][4][0] == [4, 7, 3.0, 5.0]
    # Prefill layer 0 carry: {1,2}->{1,3} shares 1, {1,3}->{4,5} shares 0.
    assert res["prefill"]["carry_tokens"][0] == [1, 4]
    # Draft: padding row skipped, so one row {3,4}.
    assert res["draft"]["union"][2][1] == [2, 2, 1, 2]
    report(res, [2, 4], per_layer=True)

    # A second request that resets the session starts a new segment: its
    # rows neither overwrite nor interleave with the first request's.
    more = back + [
        R("request", F["reset"], -1, 2, 0, 0, 0, 7),
        R("decode", 0, 0, 1, k, 2, 6, 7, [8, 9], [.5, .5]),
        R("decode", 0, 1, 1, k, 2, 6, 7, [3, 4], [.5, .5]),
        R("decode", 0, 0, 1, k, 3, 7, 7, [8, 1], [.5, .5]),
        R("decode", 0, 1, 1, k, 3, 7, 7, [3, 1], [.5, .5]),
    ]
    e = read_trace.export(more, {"decode", "verify"})
    assert e["pos"] == [3, 4, 5, 6, 2, 3] and e["seg"] == [0, 0, 0, 0, 1, 1], e
    assert e["ids"][1][0] == (1, 2) and e["ids"][5][0] == (8, 1)
    # Layer 0 decode carry: only 2->3 of the second request ({8,9}->{8,1}).
    assert analyze(more, [2])["decode"]["carry_tokens"][0] == [1, 2]
    # last_only: only the final row's experts ran, so the union is that row.
    lo = [R("draft", F["last_only"], 2, 3, k, 0, 1, 7, [1, 2, 3, 4, 5, 6], [.5] * 6)]
    assert analyze(lo, [2])["draft"]["union"][2][1] == [2, 2, 1, 2]

    # Version 2 norms. Three decode steps of one layer, k = 2: weights favor
    # the first pick, norms the second. Contribution shares (w * norm over
    # the row): row 1 {1: .2, 2: .8}, row 2 {1: .25, 3: .75}, row 3
    # {4: .1, 2: .9}.
    rows = [((1, 2), (.8, .2), (1., 16.)), ((1, 3), (.75, .25), (1., 9.)),
            ((4, 2), (.9, .1), (1., 81.))]
    v2 = [R("decode", 0, 0, 1, k, 10 + i, 20 + i, 7, list(ids), list(w), 0,
            read_trace.array("f", n), read_trace.array("f", [3.]), read_trace.array("f", [-1.]))
          for i, (ids, w, n) in enumerate(rows)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v2.bin")
        read_trace.write(path, v2)
        got = read_trace.read(path)
    assert got[0].norms(0) == (1., 16.) and got[2].shared(0) == (3., -1.)
    e = read_trace.export(got, {"decode"})
    assert e["ynorm"][1][0] == (1., 9.) and e["shared"][2][0] == (3., -1.)
    # Weight, cover .7: the first pick of each row: {1}, {1}, {4}.
    w_res = analyze(got, [1], measure="weight", cover=.7)["decode"]
    assert w_res["carry_tokens"][0] == [1, 2] and w_res["union"][0][1][3] == 3
    # Contribution, cover .7: the second pick: {2}, {3}, {2}; no row carries.
    c_res = analyze(got, [1], measure="contribution", cover=.7)["decode"]
    assert c_res["carry_tokens"][0] == [0, 2], c_res["carry_tokens"]
    # LRU at 1 over {2},{3},{2}: no hits; mass hit: step 2 has {1,3} vs
    # cache {2}: 0; step 3 {4,2} vs cache {3}: 0.
    assert c_res["replay"]["lru"][1][0][:2] == [0, 3]
    # Static at 1 pins 2 (twice): hits 2 of 3; mass on 2: .8 + .9 of 3.
    h, dm, mh, ma = c_res["replay"]["static"][1][0]
    assert (h, dm) == (2, 3) and abs(mh - 1.7) < 1e-6 and abs(ma - 3.0) < 1e-6
    report({"decode": c_res}, [1], measure="contribution", cover=.7)
    # A last_only record (k = 2, rows 0..2) carries norms only for its last
    # row: contribution analyses use that row and skip the NaN rows.
    nan = float("nan")
    lo2 = [R("draft", F["last_only"], 2, 3, k, 0, 1, 7, [1, 2, 3, 4, 5, 6], [.5] * 6, 0,
             read_trace.array("f", [nan, nan, nan, nan, 1., 2.]),
             read_trace.array("f", [nan, nan, 3.]), read_trace.array("f", [0., 0., 0.]))]
    lo_res = analyze(lo2, [2], measure="contribution", cover=.5)["draft"]
    assert lo_res["union"][2][1] == [1, 2, 1, 1] and lo_res["carry_tokens"][2] == [0, 0]
    try:
        analyze(back, [1], measure="contribution")
        raise AssertionError("contribution without norms must fail")
    except ValueError:
        pass

    # Version 3: a top-K payload and pass records (timings, draft sources).
    S = read_trace.SOURCES
    v3 = [
        R("draft", 0, 2, 1, k, 7, 30, 7, [1, 2], [.5, .5], m=2,
          probs=read_trace.array("f", [.4, .3, .2, .1]),
          extra_ids=read_trace.array("i", [5, 6]), lse=read_trace.array("f", [1.5])),
        R("pass", 0, -1, 1, 0, 7, 30, 7,
          info=(read_trace.PATH_CODE["draft"], 0, 0, 0, 0, 1_000_000, 3_000_000)),
        R("pass", 0, -1, 3, 0, 8, 31, 7,
          info=(read_trace.PATH_CODE["verify"], S["mtp"] | S["lookup"], 1, 1, 0,
                4_500_000, 9_000_000)),
        R("pass", 0, -1, 2, 0, 8, 32, 7,
          info=(read_trace.PATH_CODE["verify"], S["mtp"], 1, 0, 0, 9_500_000, 10_000_000)),
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v3.bin")
        read_trace.write(path, v3)
        got = read_trace.read(path)
        try:
            read_trace.write(os.path.join(d, "v2.bin"), v3[1:2], version=2)
            raise AssertionError("pass records need version 3")
        except ValueError:
            pass
    assert got[0].m == 2 and got[0].extra(0) == (5, 6) and got[0].k == 2
    assert [round(x, 6) for x in got[0].rank_probs(0)] == [.4, .3, .2, .1]
    assert got[0].lse[0] == 1.5 and got[1].n == 1 and not got[1].ids
    info = got[2].pass_info()
    assert info["path"] == "verify" and info["sources"] == {"mtp", "lookup"}, info
    e = read_trace.export(got, {"draft"})
    assert e["ranks"][0][0] == ((5, 6), got[0].rank_probs(0))
    st = pass_stats(got)
    # Draft 2 ms; verifies 4.5 and 0.5 ms; gaps from the draft's end (3 ms):
    # 1.5 and 6.5 ms.
    assert st["ms"]["draft"] == [2.0] and st["ms"]["verify"] == [4.5, 0.5], st
    assert st["sources"] == {"lookup+mtp": 1, "mtp": 1} and st["gaps"] == [1.5, 6.5], st
    assert st["drafted"] == {"model": 2, "lookup": 1, "grammar": 0}
    pass_report(st)
    assert analyze(got, [1]).keys() == {"draft"}  # pass records are not routing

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
    assert [(r.path, r.layer, r.n, r.k, r.pos, r.pass_id, r.flags) for r in got[:3]] == [
        ("request", -1, 12, 0, 4, 0, F["reset"]),
        ("verify", 3, 2, 3, 100, 9, F["wide"]),
        ("draft", 40, 1, 3, 101, 10, F["kv_only"]),
    ], got
    assert got[0].session == 0x1234
    assert got[1].row(1) == (4, 5, 6) and abs(got[1].weights(1)[2] - 0.25) < 1e-6
    assert got[1].norms(1) == (4., 5., 6.) and got[1].shared(1) == (8., -2.)
    assert not got[2].ynorm and not got[2].shared_norm  # written without norms
    # RankRows: logits 0..7 (k = 2 chose 7 and 6), m = 3 ranks 5, 4, 3.
    import math
    z = sum(math.exp(x) for x in range(8))
    top = got[3]
    assert top.m == 3 and top.extra(0) == (5, 4, 3), top.extra(0)
    want = [math.exp(x) / z for x in (7, 6, 5, 4, 3)]
    assert all(abs(a - b) < 1e-6 for a, b in zip(top.rank_probs(0), want))
    assert abs(top.lse[0] - math.log(z)) < 1e-5
    # Row 2 chose 0 and 1, so ranks 7, 6, 5 follow.
    assert top.extra(1) == (7, 6, 5) and abs(top.rank_probs(1)[0] - 1 / z) < 1e-6
    info = got[4].pass_info()
    assert got[4].path == "pass" and info["path"] == "verify" and info["lookup"] == 2
    assert info["sources"] == {"mtp", "lookup"} and info["end_ns"] - info["start_ns"] == 5
    print("self-test ok (Python and C++ writer)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--layers", help="comma-separated layers (default all)")
    ap.add_argument("--budgets", default="64,128,192,256")
    ap.add_argument("--per-layer", action="store_true")
    ap.add_argument("--measure", choices=MEASURES, default="pick",
                    help="share of each pick in its row (default pick: 1/k)")
    ap.add_argument("--cover", type=float,
                    help="keep each row's fewest picks reaching this share (0..1)")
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
    res = analyze(records, budgets, layers, args.measure, args.cover)
    print(report(res, budgets, args.per_layer, args.measure, args.cover))
    if any(r.path == "pass" for r in records):
        print(pass_report(pass_stats(records)))


if __name__ == "__main__":
    main()
