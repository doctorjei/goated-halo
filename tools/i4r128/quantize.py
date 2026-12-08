#!/usr/bin/env python3
"""Writes an I4R128 model: every tensor of a base GGUF (one file or a split
set, e.g. Unsloth's UD-Q4_K_XL), with each layer's routed-expert tensors
(ffn_gate_exps, ffn_up_exps, ffn_down_exps) replaced by I4R128 quantized from
a BF16/F16/F32 source GGUF (one file or a split set), plus the layer's
rotation sign vectors (ffn_experts_rot.su, ffn_gate_exps_rot.sv,
ffn_up_exps_rot.sv, ffn_down_exps_rot.su, ffn_down_exps_rot.sv) as F16.
Signs are random (seeded) per layer. Output is one GGUF file.

    quantize.py --base UD-Q4_K_XL-00001-of-00004.gguf \\
                --source BF16-00001-of-00008.gguf --out model-i4r128.gguf

Sources may be given as any one shard; the rest of the set is found next to it.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "convert"))
import i4r128 as q  # noqa: E402
import gguf  # noqa: E402
from gguf import Gguf  # noqa: E402,F401  (tests read the output with it)

# GGML tensor types this tool reads as values, and block sizes for copying.
F32, F16, BF16 = 0, 1, 30
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def values(t) -> np.ndarray:
    """A F32/F16/BF16 tensor as float32 in ggml order reversed ([..., ne1, ne0])."""
    n = int(np.prod(t["ne"]))
    if t["type"] == F32:
        a = np.frombuffer(t["file"].raw(t, n * 4), dtype="<f4")
    elif t["type"] == F16:
        a = np.frombuffer(t["file"].raw(t, n * 2), dtype="<f2").astype(np.float32)
    elif t["type"] == BF16:
        u = np.frombuffer(t["file"].raw(t, n * 2), dtype="<u2").astype(np.uint32)
        a = (u << 16).view(np.float32)
    else:
        raise ValueError(f"{t['name']}: source type {t['type']} is not F32/F16/BF16")
    return a.reshape(list(reversed(t["ne"])))


_JOB = None  # (experts f32, su, sv) shared with forked workers


def _quantize_expert(e: int) -> bytes:
    w, su, sv = _JOB
    return q.quantize_matrix(w[e], su, sv).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=128)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: keep the complete tensors of an existing --out "
                         "with the same plan and write the rest")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="worker processes (one expert matrix each)")
    ap.add_argument("--layers", type=str, default="",
                    help="layers to convert, e.g. 0-39 or 1,3,5 (default: all)")
    args = ap.parse_args()

    base = gguf.GgufSet(args.base)
    src = gguf.GgufSet(args.source).by_name
    only = set()
    for part in filter(None, args.layers.split(",")):
        lo, _, hi = part.partition("-")
        only.update(range(int(lo), int(hi or lo) + 1))

    # Output tensor list: base order, experts retyped, signs after a layer's
    # last expert tensor.
    out = []
    for t in base.tensors:
        m = re.match(r"blk\.(\d+)\.(" + "|".join(EXPERTS) + r")\.weight$", t["name"])
        if not m or (only and int(m.group(1)) not in only):
            out.append(("copy", t))
            continue
        if t["name"] not in src:
            raise SystemExit(f"source has no {t['name']}")
        ne0, ne1, ne2 = t["ne"]
        if ne0 % q.BLOCK or ne1 % q.BLOCK:
            raise SystemExit(f"{t['name']}: {t['ne']} not in 128-blocks")
        if src[t["name"]]["ne"] != t["ne"]:
            raise SystemExit(f"{t['name']}: source shape {src[t['name']]['ne']} != base {t['ne']}")
        out.append(("i4r", t))
    layers = sorted({int(re.match(r"blk\.(\d+)\.", t["name"]).group(1))
                     for kind, t in out if kind == "i4r"})
    # Signs: su of the gate/up input (hidden), sv of gate and up (ff), su of
    # down's input (ff), sv of down (hidden).
    signs = {}
    for li in layers:
        gate = src[f"blk.{li}.ffn_gate_exps.weight"]
        hidden, ff = gate["ne"][0], gate["ne"][1]
        rng = np.random.default_rng([args.seed, li])
        signs[li] = {
            "ffn_experts_rot.su": q.random_signs(hidden, rng),
            "ffn_gate_exps_rot.sv": q.random_signs(ff, rng),
            "ffn_up_exps_rot.sv": q.random_signs(ff, rng),
            "ffn_down_exps_rot.su": q.random_signs(ff, rng),
            "ffn_down_exps_rot.sv": q.random_signs(hidden, rng),
        }
    # The sign vectors follow each layer's last converted expert tensor.
    last = {}
    for i, (kind, t) in enumerate(out):
        if kind == "i4r":
            last[int(re.match(r"blk\.(\d+)\.", t["name"]).group(1))] = i
    for li in layers:
        have = {t["name"] for k, t in out if k == "i4r" and t["name"].startswith(f"blk.{li}.")}
        if len(have) != len(EXPERTS):
            raise SystemExit(f"layer {li}: base has {sorted(have)}, need all of {EXPERTS}")
    plan = []  # (name, ne, type, nbytes, producer)
    for i, (kind, t) in enumerate(out):
        ne = t["ne"]
        if kind == "copy":
            plan.append((t["name"], ne, t["type"], t["span"], ("copy", t)))
            continue
        nblocks = ne[0] * ne[1] * ne[2] // q.BLOCK
        plan.append((t["name"], ne, q.TYPE_ID, nblocks * q.BLOCK_BYTES, ("i4r", t)))
        li = int(re.match(r"blk\.(\d+)\.", t["name"]).group(1))
        if last[li] == i:
            for sname, sv in signs[li].items():
                plan.append((f"blk.{li}.{sname}", [len(sv)], F16, 2 * len(sv), ("sign", sv)))

    # The engine loads I4R128 experts only from files carrying
    # <arch>.experts.rotation = hadamard128.
    arch = gguf.kv_value(dict(base.kv)["general.architecture"])[2]
    marker = f"{arch}.experts.rotation"
    kv = [raw for k, raw in base.kv if not k.startswith("split.") and k != marker]
    if layers:
        kv.append(gguf.kv_record(marker, gguf.STRING, "hadamard128"))
    align = base.alignment
    head, offsets = gguf.header(kv, [p[:4] for p in plan], align)

    t0 = time.time()
    start = len(head)
    first = 0
    if args.resume and args.out.exists():
        size = args.out.stat().st_size
        with args.out.open("rb") as old:
            same = old.read(start) == head
        if not same:
            raise SystemExit(f"{args.out}: header differs from this run's plan; not resuming")
        # Tensors are written in plan order at fixed offsets: those that end
        # within the file are complete.
        while first < len(plan):
            nb = plan[first][3]
            if start + offsets[first] + gguf.align_up(nb, align) > size:
                break
            first += 1
        print(f"resuming: {first} of {len(plan)} tensors already written", flush=True)
    mode = "r+b" if first > 0 else "wb"
    with args.out.open(mode) as f:
        if first == 0:
            f.write(head)
        else:
            f.seek(start + offsets[first])
            f.truncate()
        for (name, ne, ttype, nbytes, (kind, obj)), off in list(zip(plan, offsets))[first:]:
            assert f.tell() - start == off
            if kind == "copy":
                obj["file"].copy(obj, f)
                written = obj["span"]
            elif kind == "sign":
                f.write(obj.astype("<f2").tobytes())
                written = nbytes
            else:
                li = int(re.match(r"blk\.(\d+)\.", name).group(1))
                which = name.split(".")[2]
                su = signs[li]["ffn_down_exps_rot.su" if which == "ffn_down_exps" else "ffn_experts_rot.su"]
                sv = signs[li][{"ffn_gate_exps": "ffn_gate_exps_rot.sv",
                                "ffn_up_exps": "ffn_up_exps_rot.sv",
                                "ffn_down_exps": "ffn_down_exps_rot.sv"}[which]]
                global _JOB
                w = values(src[name])  # [experts, rows, cols]
                _JOB = (w, su, sv)
                with mp.get_context("fork").Pool(args.jobs) as pool:
                    for blocks in pool.imap(_quantize_expert, range(w.shape[0]), chunksize=4):
                        f.write(blocks)
                written = nbytes
                print(f"{name}: {w.shape[0]} experts of {w.shape[1]}x{w.shape[2]} "
                      f"({time.time() - t0:.0f} s)", flush=True)
            f.write(gguf.padding(written, align))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e9:.2f} GB, "
          f"{len(layers)} layers converted, {time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
