"""End-to-end check of quantize.py on tiny synthetic GGUF files: a base whose
expert tensors get replaced, a split F32/BF16 source, and the output read
back (tensor list, alignment, I4R128 experts against the source, signs).

Run: python3 tools/i4r128/test_quantize.py
"""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import i4r128 as q  # noqa: E402
from quantize import Gguf  # noqa: E402


def write_gguf(path: Path, kv: list[tuple[str, int, bytes]], tensors: list[tuple[str, list[int], int, bytes]]):
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, tag, raw in kv:
        head += s(key) + struct.pack("<I", tag) + raw
    off = 0
    infos = b""
    for name, ne, ttype, raw in tensors:
        infos += s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", ttype, off)
        off += (len(raw) + 31) // 32 * 32
    head += infos
    with path.open("wb") as f:
        f.write(head + b"\0" * ((-len(head)) % 32))
        for _, _, _, raw in tensors:
            f.write(raw + b"\0" * ((-len(raw)) % 32))


def main() -> int:
    rng = np.random.default_rng(7)
    hidden, ff, n_exp = 256, 128, 3
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        kv = [("general.architecture", 8, struct.pack("<Q", 4) + b"test"),
              ("test.block_count", 4, struct.pack("<I", 1)),
              ("split.count", 2, struct.pack("<H", 1))]
        norm = rng.standard_normal(hidden).astype("<f4")
        w = {e: (rng.standard_normal((n_exp, ff if e != "ffn_down_exps" else hidden,
                                      hidden if e != "ffn_down_exps" else ff)) * 0.02).astype(np.float32)
             for e in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")}
        def ne_of(a):
            return [a.shape[2], a.shape[1], a.shape[0]]
        # Base: a norm, then the experts in some other type (F16 here).
        base = [("blk.0.attn_norm.weight", [hidden], 0, norm.tobytes())]
        base += [(f"blk.0.{e}.weight", ne_of(a), 1, a.astype("<f2").tobytes()) for e, a in w.items()]
        base.append(("output_norm.weight", [hidden], 0, norm.tobytes()))
        write_gguf(tmp / "base.gguf", kv, base)
        # Source, split in two: gate/up in F32, down in BF16.
        src1 = [(f"blk.0.{e}.weight", ne_of(w[e]), 0, w[e].astype("<f4").tobytes())
                for e in ("ffn_gate_exps", "ffn_up_exps")]
        bf = (w["ffn_down_exps"].view(np.uint32) >> 16).astype("<u2")
        src2 = [("blk.0.ffn_down_exps.weight", ne_of(w["ffn_down_exps"]), 30, bf.tobytes())]
        write_gguf(tmp / "src-00001-of-00002.gguf", kv, src1)
        write_gguf(tmp / "src-00002-of-00002.gguf", kv, src2)

        r = subprocess.run([sys.executable, str(HERE / "quantize.py"), "--base", str(tmp / "base.gguf"),
                            "--source", str(tmp / "src-00001-of-00002.gguf"), "--out", str(tmp / "out.gguf")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        g = Gguf(tmp / "out.gguf")
        names = [t["name"] for t in g.tensors]
        assert names == ["blk.0.attn_norm.weight", "blk.0.ffn_gate_exps.weight",
                         "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
                         "blk.0.ffn_experts_rot.su", "blk.0.ffn_gate_exps_rot.sv",
                         "blk.0.ffn_up_exps_rot.sv", "blk.0.ffn_down_exps_rot.su",
                         "blk.0.ffn_down_exps_rot.sv", "output_norm.weight"], names
        assert all(t["offset"] % 32 == 0 for t in g.tensors)
        assert not any(k.startswith("split.") for k, _ in g.kv)
        assert dict(g.kv)["test.experts.rotation"].endswith(b"\x08\0\0\0" + struct.pack("<Q", 11) + b"hadamard128")
        t = {t["name"]: t for t in g.tensors}
        sig = {n.split(".", 2)[2]: np.frombuffer(g.raw(t[n], 2 * t[n]["ne"][0]), "<f2").astype(np.float32)
               for n in names if "_rot." in n}
        assert all(set(np.unique(v)) <= {-1.0, 1.0} for v in sig.values())
        assert np.array_equal(np.frombuffer(g.raw(t["output_norm.weight"], 4 * hidden), "<f4"), norm)
        worst = 0.0
        for e, (su, sv) in {"ffn_gate_exps": ("ffn_experts_rot.su", "ffn_gate_exps_rot.sv"),
                            "ffn_up_exps": ("ffn_experts_rot.su", "ffn_up_exps_rot.sv"),
                            "ffn_down_exps": ("ffn_down_exps_rot.su", "ffn_down_exps_rot.sv")}.items():
            tt = t[f"blk.0.{e}.weight"]
            assert tt["type"] == q.TYPE_ID
            rows, cols = tt["ne"][1], tt["ne"][0]
            n = n_exp * rows * cols // 128
            blocks = np.frombuffer(g.raw(tt, n * 66), np.uint8).reshape(n_exp, -1, 66)
            for x in range(n_exp):
                back = q.dequantize_matrix(blocks[x], rows, cols, sig[su], sig[sv])
                ref = w[e][x]
                worst = max(worst, float(np.linalg.norm(back - ref) / np.linalg.norm(ref)))
        assert worst < 0.13, worst
        # Resume: cut the output inside the down tensor, rerun with --resume,
        # and the result must match the uninterrupted file byte for byte.
        full = (tmp / "out.gguf").read_bytes()
        cut = t["blk.0.ffn_down_exps.weight"]["offset"] + g.data_offset + 100
        (tmp / "out.gguf").write_bytes(full[:cut])
        r = subprocess.run([sys.executable, str(HERE / "quantize.py"), "--base", str(tmp / "base.gguf"),
                            "--source", str(tmp / "src-00001-of-00002.gguf"), "--out", str(tmp / "out.gguf"),
                            "--resume"], capture_output=True, text=True)
        assert r.returncode == 0 and "resuming: 3 of" in r.stdout, r.stdout + r.stderr
        assert (tmp / "out.gguf").read_bytes() == full
        print(f"PASS: quantize.py end to end (worst expert rms {worst:.4f}; resume reproduces the file)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
