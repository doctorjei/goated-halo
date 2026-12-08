"""Checks of the q6_k format through convert.py and the real gguf_encode
worker, on a synthetic GGUF with BF16, F16, F32 and Q8_0 sources:

- the bytes equal an independent Python port of ggml's quantize_row_q6_K_ref
  (f32 arithmetic, no importance matrix) and the worker over the whole
  tensor at once, with pieces of 2 rows in the output;
- --check decodes every tensor with the engine's DequantizeQ6_K and reports
  its error, which a Python Q6_K decoder confirms;
- an all-zero tensor is all zero bytes;
- a row that is not a multiple of 256 values is refused.

Run: GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_q6_k.py
"""
from __future__ import annotations

import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf as G  # noqa: E402
import test_convert as T  # noqa: E402
import test_encoders as E  # noqa: E402

F32, F16, Q8_0, BF16 = T.F32, T.F16, T.Q8_0, T.BF16
Q6_K = 14

SOURCE = [("token_embd.weight", [128, 4], F32),
          ("blk.0.a.weight", [512, 6], BF16),
          ("blk.0.b.weight", [256, 5], F32),
          ("blk.0.c.weight", [256, 3], F16),
          ("blk.0.d.weight", [256, 4], Q8_0),
          ("blk.0.zero.weight", [256, 2], F32),
          ("output.weight", [512, 3], BF16)]
ENCODED = ["blk.0.a.weight", "blk.0.b.weight", "blk.0.c.weight", "blk.0.d.weight", "blk.0.zero.weight",
           "output.weight"]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def nearest_int(v: float) -> int:
    return round(v)  # ggml's nearest_int: half to even, as round() does


def make_qx_quants(x: list[float], nmax: int) -> tuple[float, list[int]]:
    """make_qx_quants(n, nmax, x, L, rmse_type=1, qw=NULL) in f32 steps."""
    amax, mx = 0.0, 0.0
    for v in x:
        if abs(v) > amax:
            amax, mx = abs(v), v
    if amax < f32(1e-15):
        return 0.0, [0] * len(x)

    def codes(iscale):
        return [max(-nmax, min(nmax - 1, nearest_int(f32(iscale * v)))) for v in x]

    def sums(ls):
        sumlx = suml2 = 0.0
        for v, l in zip(x, ls):
            w = f32(v * v)
            sumlx = f32(sumlx + f32(f32(w * v) * l))
            suml2 = f32(suml2 + f32(f32(w * l) * l))
        return sumlx, suml2

    ls = codes(f32(-nmax / mx))
    sumlx, suml2 = sums(ls)
    L = [l + nmax for l in ls]
    scale = f32(sumlx / suml2) if suml2 else 0.0
    best = f32(scale * sumlx)
    for step in range(-9, 10):
        if step == 0:
            continue
        iscale = f32(-f32(nmax + f32(f32(0.1) * step)) / mx)
        ls = codes(iscale)
        sumlx, suml2 = sums(ls)
        if suml2 > 0 and f32(sumlx * sumlx) > f32(best * suml2):
            L = [l + nmax for l in ls]
            scale = f32(sumlx / suml2)
            best = f32(scale * sumlx)
    return scale, L


def half(x: float) -> tuple[bytes, float]:
    raw = struct.pack("<e", x)
    return raw, struct.unpack("<e", raw)[0]


def q6_k_block(x: list[float]) -> bytes:
    """quantize_row_q6_K_ref for one block of 256 values."""
    L, scales = [], []
    for ib in range(16):
        s, l = make_qx_quants(x[16 * ib:16 * ib + 16], 32)
        scales.append(s)
        L += l
    max_scale = max_abs = 0.0
    for s in scales:
        if abs(s) > max_abs:
            max_abs, max_scale = abs(s), s
    if max_abs < f32(1e-15):
        return bytes(210)
    iscale = f32(-128 / max_scale)
    d_raw, d = half(f32(1 / iscale))
    sc = [min(127, nearest_int(f32(iscale * s))) for s in scales]
    for j in range(16):
        dj = f32(d * sc[j])
        if dj == 0:
            continue
        for i in range(16 * j, 16 * j + 16):
            L[i] = max(-32, min(31, nearest_int(f32(x[i] / dj)))) + 32
    ql, qh = bytearray(128), bytearray(64)
    for h in range(2):
        q = L[128 * h:128 * h + 128]
        for l in range(32):
            ql[64 * h + l] = (q[l] & 15) | (q[l + 64] & 15) << 4
            ql[64 * h + l + 32] = (q[l + 32] & 15) | (q[l + 96] & 15) << 4
            qh[32 * h + l] = q[l] >> 4 | (q[l + 32] >> 4) << 2 | (q[l + 64] >> 4) << 4 | (q[l + 96] >> 4) << 6
    return bytes(ql) + bytes(qh) + struct.pack("<16b", *sc) + d_raw


def q6_k_reference(values: list[float]) -> bytes:
    return b"".join(q6_k_block(values[i:i + 256]) for i in range(0, len(values), 256))


def q6_k_decode(raw: bytes) -> list[float]:
    """The Q6_K block layout of ggml's dequantize_row_q6_K."""
    out = []
    for b in range(0, len(raw), 210):
        ql, qh = raw[b:b + 128], raw[b + 128:b + 192]
        sc = struct.unpack_from("<16b", raw, b + 192)
        (d,) = struct.unpack_from("<e", raw, b + 208)
        block = [0.0] * 256
        for h in range(2):
            for l in range(32):
                lo0, lo1 = ql[64 * h + l], ql[64 * h + l + 32]
                hb = qh[32 * h + l]
                codes = [(lo0 & 15) | (hb & 3) << 4, (lo1 & 15) | (hb >> 2 & 3) << 4,
                         (lo0 >> 4) | (hb >> 4 & 3) << 4, (lo1 >> 4) | (hb >> 6 & 3) << 4]
                for k, c in enumerate(codes):
                    i = 128 * h + 32 * k + l
                    block[i] = d * sc[i // 16] * (c - 32)
        out += block
    return out


def write_source(path: Path) -> Path:
    rng = random.Random(14)
    tensors = []
    for name, ne, t in SOURCE:
        raw = T.values(rng, t, ne)
        if "zero" in name:
            raw = bytes(len(raw))
        tensors.append((name, ne, t, raw))
    (head, _), = G.shard_headers(T.KV, [[(n, ne, t, len(r)) for n, ne, t, r in tensors]])
    with path.open("wb") as f:
        f.write(head)
        for *_, raw in tensors:
            f.write(raw + G.padding(len(raw), 32))
    return path


def main() -> int:
    encoder = os.environ.get("GUFO_CONVERT_ENCODER")
    if not encoder:
        print("skip: set GUFO_CONVERT_ENCODER to a gguf_encode built with q6_k")
        return 0
    encoder = str(Path(encoder).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = write_source(tmp / "src.gguf")
        out = tmp / "q" / "m.gguf"
        out.parent.mkdir()
        recipe = tmp / "q.recipe"
        recipe.write_text("blk\\.0\\..*\\.weight q6_k\noutput\\.weight q6_k\n.* copy\n")
        E.run(["--recipe", recipe, "--input", f"src={src}", "--out", out, "--encoder", E.wrapper(tmp, encoder, 2),
               "--check"])
        got = G.GgufSet(out)
        assert [t["name"] for t in got.tensors] == [n for n, _, _ in SOURCE]
        assert E.tensor(out, "token_embd.weight") == E.tensor(src, "token_embd.weight")
        errors = {}
        for name in ENCODED:
            t = got.by_name[name]
            assert t["type"] == Q6_K and t["ne"] == G.GgufSet(src).by_name[name]["ne"], t
            want = E.source_values(src, name)
            raw = E.tensor(out, name)
            assert raw == q6_k_reference(want) == E.direct(encoder, src, name, "q6_k", tmp), name
            dec = q6_k_decode(raw)
            ref = sum(v * v for v in want)
            err = sum((a - b) ** 2 for a, b in zip(dec, want))
            errors[name] = math.sqrt(err / ref) if ref else math.sqrt(err)
        assert E.tensor(out, "blk.0.zero.weight") == bytes(2 * 210)
        assert errors["blk.0.zero.weight"] == 0.0
        for name, e in errors.items():
            assert e < 0.03, (name, e)
        report = (Path(str(out) + ".work") / "report.tsv").read_text()
        assert report.count("rel_rmse=") == len(ENCODED), report
        for line in report.splitlines():
            if "rel_rmse=" in line:
                name = next(n for n in ENCODED if n in line)
                worker = float(line.split("rel_rmse=")[1].split()[0])
                assert abs(worker - errors[name]) <= 1e-4 + 1e-3 * errors[name], (line, errors[name])

        # A row that is not a multiple of 256 values.
        bad = tmp / "bad.recipe"
        bad.write_text("token_embd\\.weight q6_k\n.* copy\n")
        r = E.run(["--recipe", bad, "--input", f"src={src}", "--out", tmp / "bad" / "m.gguf", "--encoder", encoder,
                   "--plan"], want=2)
        assert "multiple of 256" in r.stderr, r.stderr
        r = subprocess.run([encoder, "size", "q6_k", "128", "4"], capture_output=True, text=True)
        assert r.returncode == 1 and "refuses this shape" in r.stderr, r
    summary = " ".join(f"{n.split('.')[-2]}={e:.4f}" for n, e in errors.items())
    print(f"rel_rmse: {summary}")
    print("PASS: q6_k (bytes equal a Python ggml reference and one whole-tensor piece, engine and Python"
          " decode error, all-zero tensor, row length refused)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
