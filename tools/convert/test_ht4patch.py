"""Checks of the `ht4patch` action of convert.py on synthetic GGUFs: a Q8_0
base and an HT4 patch laid out as tools/ht4/quantize.py writes it (X.weight as
HT4, X_rot.su and X_rot.sv as F16, `qwen4exp.dense.rotation = hadamard128`),
here split in two shards. The output must hold, in the base's order, each
patched tensor's HT4 bytes followed by its su and sv, the other tensors
unchanged, and the dense rotation key; a stopped run, --jobs and a split
output must give the same tensors. Refusals: a shape or type mismatch, a
tensor or vector missing from the patch, a vector of the wrong length, no
from=, and a patch without the rotation key.

Needs only the Python 3 standard library; no worker.

Run: python3 tools/convert/test_ht4patch.py
"""
from __future__ import annotations

import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf as G  # noqa: E402

CONVERT = HERE / "convert.py"
F32, F16, Q8_0, HT4 = 0, 1, 8, 65
ARCH = G.kv_record("general.architecture", G.STRING, "qwen4exp")
MARKER = G.kv_record("qwen4exp.dense.rotation", G.STRING, "hadamard128")
# A fused [qkv | gate] tensor, a linear-layer output, a tensor left as in the
# base, and the head.
PATCHED = {"blk.0.attn_qkv_gate.weight": [256, 384], "blk.0.ssm_out.weight": [128, 256],
           "output.weight": [256, 512]}
BASE = [("token_embd.weight", [256, 512], Q8_0), ("blk.0.attn_norm.weight", [256], F32),
        ("blk.0.attn_qkv_gate.weight", PATCHED["blk.0.attn_qkv_gate.weight"], Q8_0),
        ("blk.0.ssm_out.weight", PATCHED["blk.0.ssm_out.weight"], Q8_0),
        ("blk.0.ffn_up_shexp.weight", [256, 128], Q8_0), ("output_norm.weight", [256], F32),
        ("output.weight", PATCHED["output.weight"], Q8_0)]
RECIPE = ("blk\\.0\\.(attn_qkv_gate|ssm_out)\\.weight ht4patch from=patch\n"
          "output\\.weight ht4patch from=patch\n.* copy\n")


def raw_values(rng, ttype: int, ne) -> bytes:
    n = 1
    for d in ne:
        n *= d
    if ttype == F32:
        return struct.pack(f"<{n}f", *(rng.gauss(0, 1) for _ in range(n)))
    if ttype == F16:
        # Signs scaled by column weights, as quantize.py --stats writes them.
        return struct.pack(f"<{n}e", *(rng.choice((-1, 1)) * rng.uniform(0.5, 2) for _ in range(n)))
    if ttype == Q8_0:
        return b"".join(struct.pack("<e", rng.uniform(0.001, 0.01)) + rng.randbytes(32) for _ in range(n // 32))
    if ttype == HT4:
        return rng.randbytes(n // 2)
    raise ValueError(ttype)


def write_set(path: Path, kv, specs, shards: int, seed: int) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(name, ne, t, raw_values(rng, t, ne)) for name, ne, t in specs]
    per = (len(tensors) + shards - 1) // shards
    groups = [tensors[i:i + per] for i in range(0, len(tensors), per)]
    heads = G.shard_headers(kv, [[(n, ne, t, len(r)) for n, ne, t, r in g] for g in groups])
    for p, g, (head, _) in zip(G.shard_paths(path, len(groups)), groups, heads):
        with p.open("wb") as f:
            f.write(head)
            for *_, raw in g:
                f.write(raw + G.padding(len(raw), 32))
    return G.shard_paths(path, len(groups))[0]


def patch_specs(shapes: dict, types: dict | None = None, drop=(), sizes: dict | None = None):
    """quantize.py's patch tensors: X.weight, X_rot.su, X_rot.sv per matrix."""
    specs = []
    for name, (cols, rows) in shapes.items():
        base = name.removesuffix(".weight")
        specs += [(name, [cols, rows], (types or {}).get(name, HT4)),
                  (base + "_rot.su", [(sizes or {}).get(base + "_rot.su", cols)], F16),
                  (base + "_rot.sv", [(sizes or {}).get(base + "_rot.sv", rows)], F16)]
    return [s for s in specs if s[0] not in drop]


class Env:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.base = write_set(tmp / "base" / "base.gguf", [ARCH, G.kv_record("qwen4exp.block_count", G.UINT32, 1)],
                              BASE, 1, 1)
        # One more matrix than the recipe takes; the patch has no architecture.
        shapes = {**PATCHED, "blk.1.ssm_out.weight": [128, 256]}
        self.patch = write_set(tmp / "patch" / "patch.gguf", [MARKER], patch_specs(shapes), 2, 2)
        self.n = 0

    def run(self, out: Path, *extra, recipe: str = RECIPE, base: Path | None = None, patch: Path | None = None,
            want: int = 0):
        self.n += 1
        r = self.tmp / f"r{self.n}.recipe"
        r.write_text(recipe)
        res = subprocess.run([sys.executable, str(CONVERT), "--recipe", str(r), "--input", f"base={base or self.base}",
                              "--input", f"patch={patch or self.patch}", "--out", str(out), *map(str, extra)],
                             capture_output=True, text=True)
        assert res.returncode == want, (res.returncode, want, res.stdout, res.stderr)
        return res


def tensors(path: Path) -> list[tuple[str, list, int, bytes]]:
    s = G.GgufSet(path)
    out = []
    for t in s.tensors:
        n = G.tensor_nbytes(t["ne"], t["type"])
        out.append((t["name"], t["ne"], t["type"], bytes(t["file"].raw(t, n))))
    return out


def check_output(env: Env, out: Path):
    base = {n: (ne, ty, raw) for n, ne, ty, raw in tensors(env.base)}
    patch = {n: (ne, ty, raw) for n, ne, ty, raw in tensors(env.patch)}
    got = tensors(out)
    want_names = []
    for name, _, _ in BASE:
        want_names.append(name)
        if name in PATCHED:
            b = name.removesuffix(".weight")
            want_names += [b + "_rot.su", b + "_rot.sv"]
    assert [g[0] for g in got] == want_names, [g[0] for g in got]
    for name, ne, ty, raw in got:
        from_patch = name in PATCHED or name.endswith(("_rot.su", "_rot.sv"))
        assert (ne, ty, raw) == (patch if from_patch else base)[name], name
        if name in PATCHED:
            assert ty == HT4 and ne == PATCHED[name], name
    # The loader's view: X_rot.su F16 [cols], X_rot.sv F16 [rows].
    by = {g[0]: g for g in got}
    for name, (cols, rows) in PATCHED.items():
        b = name.removesuffix(".weight")
        assert by[b + "_rot.su"][1:3] == ([cols], F16) and by[b + "_rot.sv"][1:3] == ([rows], F16), name
    kv = dict((G.kv_value(r)[0], G.kv_value(r)[2]) for _, r in G.GgufSet(out).kv)
    assert kv["qwen4exp.dense.rotation"] == "hadamard128", kv
    assert kv["general.architecture"] == "qwen4exp" and kv["qwen4exp.block_count"] == 1, kv


def check_plan(env: Env):
    out = env.tmp / "plan" / "m.gguf"
    out.parent.mkdir()
    r = env.run(out, "--plan")
    assert "+ blk.0.attn_qkv_gate_rot.su" in r.stdout and "+ output_rot.sv" in r.stdout, r.stdout
    assert not out.exists() and not Path(str(out) + ".part").exists()


def check_runs(env: Env):
    ref = env.tmp / "ref" / "m.gguf"
    ref.parent.mkdir()
    env.run(ref)
    check_output(env, ref)
    # A pilot, then the rest: the sides of the pilot's tensors are kept.
    out = env.tmp / "resume" / "m.gguf"
    out.parent.mkdir()
    env.run(out, "--only", "blk\\.0\\.ssm_out\\.weight")
    assert not out.exists()
    env.run(out)
    assert out.read_bytes() == ref.read_bytes()
    out = env.tmp / "jobs" / "m.gguf"
    out.parent.mkdir()
    env.run(out, "--jobs", "3")
    assert out.read_bytes() == ref.read_bytes()
    # A split output keeps each tensor's vectors in its shard.
    out = env.tmp / "split" / "m.gguf"
    out.parent.mkdir()
    env.run(out, "--split-size", "64K")
    first = G.shard_paths(out, len(list(out.parent.glob("m-*-of-*.gguf"))))[0]
    assert tensors(first) == tensors(ref)
    for shard in G.GgufSet(first).shards:
        names = [t["name"] for t in shard.tensors]
        for i, n in enumerate(names):
            if n in PATCHED:
                b = n.removesuffix(".weight")
                assert names[i + 1:i + 3] == [b + "_rot.su", b + "_rot.sv"], names


def check_refusals(env: Env):
    out = env.tmp / "bad" / "m.gguf"
    out.parent.mkdir()
    gate = "blk.0.attn_qkv_gate.weight"
    cases = [
        ("shape", patch_specs({**PATCHED, gate: [256, 256]}), [MARKER],
         "shape [256, 384] in the primary input, [256, 256] in patch"),
        ("type", patch_specs(PATCHED, types={gate: Q8_0}), [MARKER], f"{gate} (", "not HT4"),
        ("tensor", patch_specs({k: v for k, v in PATCHED.items() if k != gate}), [MARKER],
         f"{gate} (", "not in input patch"),
        ("sv", patch_specs(PATCHED, drop={"blk.0.ssm_out_rot.sv"}), [MARKER],
         "needs F16 blk.0.ssm_out_rot.sv [256], missing"),
        ("su-length", patch_specs(PATCHED, sizes={"output_rot.su": 128}), [MARKER],
         "needs F16 output_rot.su [256], type 1 shape [128]"),
        ("marker", patch_specs(PATCHED), [], "no *.dense.rotation = hadamard128"),
    ]
    for tag, specs, kv, *messages in cases:
        p = write_set(env.tmp / f"patch-{tag}" / "patch.gguf", kv, specs, 1, 3)
        r = env.run(out, "--plan", patch=p, want=2)
        assert all(m in r.stderr for m in messages), (tag, messages, r.stderr)
    # Without from=, the tensor comes from the primary: a Q8_0 one is refused
    # as not HT4, and an HT4 one because no patch is named.
    r = env.run(out, "--plan", recipe="output\\.weight ht4patch\n.* copy\n", want=2)
    assert "not HT4" in r.stderr, r.stderr
    hbase = write_set(env.tmp / "hbase" / "base.gguf", [ARCH, MARKER], patch_specs({"output.weight": [256, 512]}),
                      1, 4)
    r = env.run(out, "--plan", recipe="output\\.weight ht4patch\n.* drop\n", base=hbase, want=2)
    assert "needs from=PATCH" in r.stderr, r.stderr


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        check_plan(env)
        check_runs(env)
        check_refusals(env)
    print("PASS: ht4patch in convert.py (order, bytes, vectors, rotation key, resume, jobs, split, refusals)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
