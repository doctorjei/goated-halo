"""Checks of the `i4r128` format of convert.py: the sign draw against numpy's
default_rng, the plan (sign tensors after each layer's last expert tensor,
the rotation marker, refusals), and output byte-identical to
tools/i4r128/quantize.py on a synthetic split model with several layers and
experts, all layers and a --layers subset.

The sign checks and plan checks use only the standard library. The output
checks need numpy and run through a stand-in worker (this file with
--fake-worker, encoding with tools/i4r128/i4r128.py); with
GUFO_CONVERT_ENCODER=path/to/gguf_encode the real worker must write the same
bytes, also with --check, --jobs 2 and the encoded-tensor cache.

Run: python3 tools/convert/test_i4r128.py
"""
from __future__ import annotations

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
from formats import i4r128 as I  # noqa: E402

CONVERT = HERE / "convert.py"
QUANTIZE = HERE.parent / "i4r128" / "quantize.py"
F32, F16, Q8_0, BF16, I4R128 = 0, 1, 8, 30, 64
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


# --- the stand-in worker ---------------------------------------------------------

def signs_from_hex(np, text: str, n: int):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(text), np.uint8), bitorder="little")[:n]
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


def fake_worker(argv: list[str]) -> int:
    if argv == ["formats"]:
        print(f"source {F32},{F16},{BF16}\nformat i4r128 {I4R128} su,sv")
        return 0
    cmd, dims, i = argv[0], [], 2
    while i < len(argv) and argv[i].isdigit():
        dims.append(int(argv[i]))
        i += 1
    if cmd == "size":
        n = dims[0] * dims[1] * (dims[2] if len(dims) > 2 else 1)
        print(n // 128 * 66)
        return 0
    np = numpy()
    sys.path.insert(0, str(QUANTIZE.parent))
    import i4r128 as q
    rest = iter(a for a in argv[i:] if a != "--check")
    opts = {}
    for a in rest:
        key, _, value = a.partition("=")
        opts[a] = next(rest) if a.startswith("--") else None
        if not a.startswith("--"):
            opts[key] = value
    path, off, ttype = opts["--in"].rsplit(":", 2)
    out, out_off = opts["--out"].rsplit(":", 1)
    cols, rows, experts = dims[0], dims[1], dims[2] if len(dims) > 2 else 1
    n = cols * rows * experts
    raw = Path(path).open("rb")
    data = os.pread(raw.fileno(), n * (4 if int(ttype) == F32 else 2), int(off))
    if int(ttype) == F32:
        w = np.frombuffer(data, "<f4")
    elif int(ttype) == F16:
        w = np.frombuffer(data, "<f2").astype(np.float32)
    else:
        w = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
    w = w.reshape(experts, rows, cols)
    su, sv = signs_from_hex(np, opts["su"], cols), signs_from_hex(np, opts["sv"], rows)
    blocks = b"".join(q.quantize_matrix(w[e], su, sv).tobytes() for e in range(experts))
    fd = os.open(out, os.O_RDWR)
    os.pwrite(fd, blocks, int(out_off))
    os.fsync(fd)
    print(f"ok bytes={len(blocks)} seconds=0.0" + (" rel_rmse=0.1 max_abs=0" if "--check" in argv else ""))
    return 0


# --- fixtures ----------------------------------------------------------------------

KV = [G.kv_record("general.architecture", G.STRING, "toy"), G.kv_record("toy.block_count", G.UINT32, 3),
      G.kv_record("toy.experts.rotation", G.STRING, "none")]
HIDDEN, FF, N_EXP, LAYERS = 256, 128, 3, 3


def expert_shape(name: str):
    return [FF, HIDDEN, N_EXP] if name == "ffn_down_exps" else [HIDDEN, FF, N_EXP]


def raw_values(rng, ttype: int, ne) -> bytes:
    n = 1
    for d in ne:
        n *= d
    if ttype == F32:
        # Gaussian with rare outliers and an all-zero first row.
        v = [rng.gauss(0, 0.02) * (40 if rng.random() < 0.002 else 1) for _ in range(n)]
        v[:ne[0]] = [0.0] * ne[0]
        return struct.pack(f"<{n}f", *v)
    if ttype == F16:
        return struct.pack(f"<{n}e", *(rng.gauss(0, 0.02) for _ in range(n)))
    if ttype == BF16:
        return b"".join(struct.pack("<f", rng.gauss(0, 0.02))[2:] for _ in range(n))
    if ttype == Q8_0:
        return b"".join(struct.pack("<e", rng.uniform(0.001, 0.01)) + bytes(rng.randrange(256) for _ in range(32))
                        for _ in range(n // 32))
    raise ValueError(ttype)


def write_set(path: Path, specs, shards: int, seed: int) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(name, ne, t, raw_values(rng, t, ne)) for name, ne, t in specs]
    per = (len(tensors) + shards - 1) // shards
    groups = [tensors[i:i + per] for i in range(0, len(tensors), per)]
    kv = KV + ([G.kv_record("split.count", G.UINT16, len(groups))] if len(groups) > 1 else [])
    heads = G.shard_headers(kv, [[(n, ne, t, len(r)) for n, ne, t, r in g] for g in groups])
    for p, g, (head, _) in zip(G.shard_paths(path, len(groups)), groups, heads):
        with p.open("wb") as f:
            f.write(head)
            for *_, raw in g:
                f.write(raw + G.padding(len(raw), 32))
    return G.shard_paths(path, len(groups))[0]


def models(tmp: Path) -> tuple[Path, Path]:
    """A two-shard Q8_0/F32 base and a three-shard F32/F16/BF16 source."""
    base, source = [("token_embd.weight", [HIDDEN, 4], Q8_0)], []
    types = [F32, F16, BF16]
    for li in range(LAYERS):
        base.append((f"blk.{li}.attn_norm.weight", [HIDDEN], F32))
        for k, e in enumerate(EXPERTS):
            base.append((f"blk.{li}.{e}.weight", expert_shape(e), Q8_0))
            source.append((f"blk.{li}.{e}.weight", expert_shape(e), types[(li + k) % 3]))
        base.append((f"blk.{li}.ffn_gate_inp.weight", [HIDDEN, N_EXP], F32))
    base.append(("output_norm.weight", [HIDDEN], F32))
    return write_set(tmp / "base" / "base.gguf", base, 2, 1), write_set(tmp / "src" / "src.gguf", source, 3, 2)


def convert(base, src, recipe: Path, out: Path, encoder: Path, *extra, want=0):
    r = subprocess.run([sys.executable, str(CONVERT), "--recipe", str(recipe), "--input", f"base={base}",
                        "--input", f"src={src}", "--out", str(out), "--encoder", str(encoder), *map(str, extra)],
                       capture_output=True, text=True)
    assert r.returncode == want, (r.returncode, r.stdout, r.stderr)
    return r


def recipe(tmp: Path, name: str, text: str) -> Path:
    p = tmp / name
    p.write_text(text)
    return p


# --- checks ----------------------------------------------------------------------

def check_signs():
    # default_rng([128, 3]).random(128) < 0.5, as hex bits (numpy 2.x).
    want = {"ffn_experts_rot.su": "fd844fb9bac5c1bc51dba07e7f9afc38",
            "ffn_gate_exps_rot.sv": "956c97b118fb2059687b4a5e5a4ca86e",
            "ffn_up_exps_rot.sv": "8750c8235427e769b1cf7800c0db3376",
            "ffn_down_exps_rot.su": "9d7ac47ddf324853140dbbb4a949e6c9",
            "ffn_down_exps_rot.sv": "325ee942be6746897ce549ac0b5f8a53"}
    got = I.layer_signs(128, 3, 128, 128)
    assert {k: I.hex_bits(v) for k, v in got.items()} == want
    assert I.f16_bytes([True, False]) == struct.pack("<2e", -1.0, 1.0)
    np = numpy()
    if np is None:
        print("note: numpy missing; the sign draw was checked against fixed values only")
        return
    for seed in (0, 1, 128, 2**32 - 1):
        for layer in (0, 7, 39, 1000):
            rng = np.random.default_rng([seed, layer])
            mine = I.Pcg64([seed, layer])
            for n in (128, 384, 2048):
                ref = np.where(rng.random(n) < 0.5, -1.0, 1.0)
                assert [v < 0 for v in ref] == mine.signs(n), (seed, layer, n)


def check_plan(tmp: Path, base: Path, src: Path, fake: Path):
    r = recipe(tmp, "plan.recipe", "blk\\.[02]\\.ffn_(gate|up|down)_exps\\.weight i4r128 from=src seed=7\n.* copy\n")
    out = tmp / "plan" / "m.gguf"
    out.parent.mkdir()
    import convert as C
    args = C.argparse.Namespace(recipe=str(r), input=[f"base={base}", f"src={src}"], out=str(out), split_size=None,
                                encoder=str(fake))
    plan = C.Plan(args)
    names = [o["name"] for e in plan.entries for o in e["outs"]]
    for li in (0, 2):
        down = names.index(f"blk.{li}.ffn_down_exps.weight")
        assert names[down + 1:down + 6] == [f"blk.{li}.{s}" for s, _ in I.SIGNS], names
    assert not any(n.startswith("blk.1.") and "_rot." in n for n in names)
    sides = [o for e in plan.entries for o in e["outs"] if o["name"] == "blk.0.ffn_gate_exps_rot.sv"]
    assert sides[0]["ne"] == [FF] and sides[0]["type"] == F16 and sides[0]["nbytes"] == 2 * FF
    head = plan.headers[0]
    assert b"toy.experts.rotation" in head and head.count(b"hadamard128") == 1 and b"none" not in head
    # Refusals.
    for text, message in [
        ("blk\\.0\\.ffn_(gate|up)_exps\\.weight i4r128 from=src\n.* copy\n", "needs ffn_gate_exps"),
        ("blk\\.0\\.ffn_(gate|up)_exps\\.weight i4r128 from=src seed=1\n"
         "blk\\.0\\.ffn_down_exps\\.weight i4r128 from=src seed=2\n.* copy\n", "different seeds"),
        ("blk\\.0\\.attn_norm\\.weight i4r128\n.* copy\n", "encodes only blk.N"),
        ("blk\\.0\\.ffn_gate_exps\\.weight i4r128 seed=-1\n.* copy\n", "seed must be"),
    ]:
        res = convert(base, src, recipe(tmp, "bad.recipe", text), out, fake, "--plan", want=2)
        assert message in res.stderr, (message, res.stderr)


def check_against_quantize(tmp: Path, base: Path, src: Path, encoder: Path, tag: str, real: bool):
    cache = tmp / f"cache-{tag}"
    for layers, seed in (("", None), ("0,2", 7)):
        ref = tmp / f"quantize-{layers or 'all'}.gguf"
        if not ref.exists():
            cmd = [sys.executable, str(QUANTIZE), "--base", str(base), "--source", str(src), "--out", str(ref),
                   "--jobs", "2"]
            cmd += ["--layers", layers] if layers else []
            cmd += ["--seed", str(seed)] if seed is not None else []
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0, r.stdout + r.stderr
        which = "\\d+" if not layers else "[" + layers.replace(",", "") + "]"
        text = (f"blk\\.{which}\\.ffn_(gate|up|down)_exps\\.weight i4r128 from=src"
                + (f" seed={seed}" if seed is not None else "") + "\n.* copy\n")
        r = recipe(tmp, f"{tag}-{layers or 'all'}.recipe", text)
        runs = [("plain", [])]
        if real:
            runs += [("check-jobs-cache", ["--check", "--jobs", 2, "--cache", cache]),
                     ("from-cache", ["--cache", cache])]
        for name, extra in runs:
            out = tmp / f"{tag}-{name}-{layers or 'all'}" / "m.gguf"
            out.parent.mkdir()
            convert(base, src, r, out, encoder, *extra)
            assert out.read_bytes() == ref.read_bytes(), (tag, name, layers)
            report = (Path(str(out) + ".work") / "report.tsv").read_text()
            if name == "check-jobs-cache":
                assert "rel_rmse=" in report, report
            if name == "from-cache":
                assert "\tencoded\t" not in report and "\tcached\t" in report, report


def main() -> int:
    if sys.argv[1:2] == ["--fake-worker"]:
        return fake_worker(sys.argv[2:])
    check_signs()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base, src = models(tmp)
        fake = tmp / "fake_encode"
        fake.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).resolve()} --fake-worker \"$@\"\n")
        fake.chmod(0o755)
        check_plan(tmp, base, src, fake)
        compared = numpy() is not None
        if not compared:
            print("note: numpy missing; output was not compared with tools/i4r128/quantize.py")
        else:
            check_against_quantize(tmp, base, src, fake, "fake", False)
            encoder = os.environ.get("GUFO_CONVERT_ENCODER")
            if encoder:
                check_against_quantize(tmp, base, src, Path(encoder), "real", True)
                print(f"real worker {encoder}: same bytes as quantize.py")
            else:
                print("note: GUFO_CONVERT_ENCODER unset; the real worker was not compared")
    print("PASS: i4r128 in convert.py (sign draw, plan, refusals"
          + (", bytes equal to quantize.py)" if compared else "; quantize.py comparison skipped)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
