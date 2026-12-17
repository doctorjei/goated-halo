#!/usr/bin/env python3
"""tools/i4r128/to_i4r7s.py on tiny synthetic GGUF files: I4R128 experts become
I4R7S slabs, other tensors (HT4 included) keep their bytes, the data is 4 KiB
aligned with block-geometry offsets, and rotation.* replaces the old keys."""
from __future__ import annotations

import importlib.util
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/i4r128/to_i4r7s.py"
SPEC = importlib.util.spec_from_file_location("to_i4r7s", TOOL)
CONV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONV)

F32, F16, I4R128, HT4, I4R7S = 0, 1, 64, 65, 128
HIDDEN, FF, EXPERTS = 256, 128, 3


def s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_str(key, val):
    return (key, s(key) + struct.pack("<I", 8) + s(val))


def kv_u32(key, val):
    return (key, s(key) + struct.pack("<II", 4, val))


def write_gguf(path: Path, kv, tensors, align=32):
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(r for _, r in kv)
    off = 0
    for name, ne, ttype, raw in tensors:
        head += s(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ttype, off)
        off += (len(raw) + align - 1) // align * align
    with path.open("wb") as f:
        f.write(head + b"\0" * ((-len(head)) % align))
        for _, _, _, raw in tensors:
            f.write(raw + b"\0" * ((-len(raw)) % align))


def signs(n, rng):
    return struct.pack(f"<{n}H", *(rng.choice((0x3C00, 0xBC00)) for _ in range(n)))


def i4r128(rng, experts, rows, cols):
    """Random codes and power-of-two scales: (I4R128 bytes, codes[e][r][i],
    scale bits[e][r][g])."""
    codes = [[[rng.randrange(16) for _ in range(cols)] for _ in range(rows)] for _ in range(experts)]
    scales = [[[0x3000 + 0x400 * rng.randrange(8) for _ in range(cols // 128)] for _ in range(rows)]
              for _ in range(experts)]
    out = bytearray()
    for e in range(experts):
        for r in range(rows):
            for g in range(cols // 128):
                c = codes[e][r][128 * g:128 * g + 128]
                out += bytes(c[b] | (c[64 + b] << 4) for b in range(64))
                out += struct.pack("<H", scales[e][r][g])
    return bytes(out), codes, scales


def i4r7s_expected(codes, scales, experts, rows, cols):
    """The spec's slab layout, written out value by value."""
    slab = rows * cols * 33 // 64
    out = bytearray(experts * slab)
    for e in range(experts):
        for r in range(rows):
            for g in range(cols // 128):
                for b in range(64):
                    i = 128 * g + b
                    out[e * slab + r * cols // 2 + 64 * g + b] = codes[e][r][i] | (codes[e][r][i + 64] << 4)
                at = e * slab + rows * cols // 2 + 2 * (r * cols // 128 + g)
                out[at:at + 2] = struct.pack("<H", scales[e][r][g])
    return bytes(out)


def ne_of(experts, rows, cols):
    return [cols, rows, experts]


class ConvertTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = random.Random(7)
        self.rng = rng
        self.experts = {}
        tensors = [("blk.0.attn_norm.weight", [HIDDEN], F32, bytes(rng.randrange(256) for _ in range(4 * HIDDEN)))]
        for which, rows, cols in (("ffn_gate_exps", FF, HIDDEN), ("ffn_up_exps", FF, HIDDEN),
                                  ("ffn_down_exps", HIDDEN, FF)):
            raw, codes, scales = i4r128(rng, EXPERTS, rows, cols)
            name = f"blk.0.{which}.weight"
            self.experts[name] = i4r7s_expected(codes, scales, EXPERTS, rows, cols)
            tensors.append((name, ne_of(EXPERTS, rows, cols), I4R128, raw))
        for name, n in (("blk.0.ffn_experts_rot.su", HIDDEN), ("blk.0.ffn_gate_exps_rot.sv", FF),
                        ("blk.0.ffn_up_exps_rot.sv", FF), ("blk.0.ffn_down_exps_rot.su", FF),
                        ("blk.0.ffn_down_exps_rot.sv", HIDDEN)):
            tensors.append((name, [n], F16, signs(n, rng)))
        # HT4: opaque bytes the tool must copy, never decode.
        tensors.append(("blk.0.attn_q.weight", [HIDDEN, 128], HT4, bytes(rng.randrange(256) for _ in range(HIDDEN * 64))))
        tensors.append(("blk.0.attn_q_rot.su", [HIDDEN], F16, signs(HIDDEN, rng)))
        tensors.append(("blk.0.attn_q_rot.sv", [128], F16, signs(128, rng)))
        tensors.append(("output_norm.weight", [HIDDEN], F32, bytes(rng.randrange(256) for _ in range(4 * HIDDEN))))
        self.tensors = tensors
        self.kv = [kv_str("general.architecture", "qwen4exp"), kv_u32("general.alignment", 32),
                   kv_str("qwen4exp.experts.rotation", "hadamard128"), kv_u32("qwen4exp.block_count", 1),
                   kv_str("qwen4exp.dense.rotation", "hadamard128")]

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, src, out):
        return subprocess.run([sys.executable, str(TOOL), str(src), str(out)], capture_output=True, text=True)

    def check_layout(self, path, kinds):
        """Returns the parsed output after checking the data layout: 4 KiB
        alignment, offsets the running sum of padded block-geometry sizes."""
        g = CONV.Gguf(path)
        self.assertEqual(g.value("general.alignment"), 4096)
        self.assertEqual(g.data_offset % 4096, 0)
        offset = 0
        for t in g.tensors:
            self.assertEqual(t["offset"], offset, t["name"])
            n = 1
            for x in t["ne"]:
                n *= x
            size = n // 2 if t["type"] == HT4 else n * kinds[t["type"]]
            offset += (int(size) + 4095) // 4096 * 4096
        self.assertEqual(path.stat().st_size, g.data_offset + offset)
        return g

    def tensor(self, g, name, size):
        t = next(t for t in g.tensors if t["name"] == name)
        with g.path.open("rb") as f:
            f.seek(g.data_offset + t["offset"])
            return t, f.read(size)

    def test_round_trip(self):
        write_gguf(self.dir / "in.gguf", self.kv, self.tensors)
        r = self.run_tool(self.dir / "in.gguf", self.dir / "out.gguf")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((self.dir / "out.gguf.partial").exists())
        g = self.check_layout(self.dir / "out.gguf", {F32: 4, F16: 2, I4R7S: 66 / 128})
        self.assertEqual([t["name"] for t in g.tensors], [t[0] for t in self.tensors])
        self.assertEqual([k for k, _, _ in g.kv],
                         ["general.architecture", "general.alignment", "rotation.version", "rotation.tensors",
                          "rotation.transform", "rotation.input_block", "rotation.output_block",
                          "rotation.input_signs", "rotation.output_signs", "qwen4exp.block_count"])
        for name, ne, ttype, raw in self.tensors:
            t, got = self.tensor(g, name, len(raw))
            self.assertEqual(t["ne"], ne)
            if ttype == I4R128:
                self.assertEqual(t["type"], I4R7S)
                self.assertEqual(got, self.experts[name], name)
                # Values through the reference equal the I4R128 values.
                for e in range(EXPERTS):
                    rows, cols = ne[1], ne[0]
                    slab = rows * cols * 33 // 64
                    self.assertEqual(CONV.i4r7s_row(got, (EXPERTS, rows, cols), e, rows - 1),
                                     CONV.i4r128_row(raw[e * slab:(e + 1) * slab], cols, rows - 1))
            else:
                self.assertEqual((t["type"], got), (ttype, raw), name)
        names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
                 "blk.0.attn_q.weight"]
        self.assertEqual(g.value("rotation.version"), 1)
        self.assertEqual(g.value("rotation.tensors"), names)
        self.assertEqual(g.value("rotation.transform"), ["normalized-sylvester-walsh-hadamard"] * 4)
        self.assertEqual(g.value("rotation.input_block"), [128] * 4)
        self.assertEqual(g.value("rotation.output_block"), [128] * 4)
        self.assertEqual(g.value("rotation.input_signs"),
                         ["blk.0.ffn_experts_rot.su", "blk.0.ffn_experts_rot.su", "blk.0.ffn_down_exps_rot.su",
                          "blk.0.attn_q_rot.su"])
        self.assertEqual(g.value("rotation.output_signs"),
                         ["blk.0.ffn_gate_exps_rot.sv", "blk.0.ffn_up_exps_rot.sv", "blk.0.ffn_down_exps_rot.sv",
                          "blk.0.attn_q_rot.sv"])
        # A converted file is refused as input.
        r = self.run_tool(self.dir / "out.gguf", self.dir / "again.gguf")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already carries rotation", r.stderr)

    def test_row_chunks(self):
        # Converting and copying a few rows at a time gives the same file.
        write_gguf(self.dir / "in.gguf", self.kv, self.tensors)
        CONV.convert(self.dir / "in.gguf", self.dir / "whole.gguf", log=lambda _: None)
        chunk = CONV.CHUNK
        CONV.CHUNK = 300  # two 132-byte rows of 256 values; 300-byte copies
        try:
            CONV.convert(self.dir / "in.gguf", self.dir / "rows.gguf", log=lambda _: None)
            CONV.verify(self.dir / "in.gguf", self.dir / "rows.gguf")
        finally:
            CONV.CHUNK = chunk
        self.assertEqual((self.dir / "rows.gguf").read_bytes(), (self.dir / "whole.gguf").read_bytes())

    def test_split_set(self):
        # Shard 1 carries the metadata and the experts; shard 2 the HT4 tensor.
        cut = next(i for i, t in enumerate(self.tensors) if t[0] == "blk.0.attn_q.weight")
        split = [kv_u32("split.count", 2)]
        write_gguf(self.dir / "m-00001-of-00002.gguf", self.kv + split, self.tensors[:cut])
        write_gguf(self.dir / "m-00002-of-00002.gguf", split, self.tensors[cut:])
        r = self.run_tool(self.dir / "m-00002-of-00002.gguf", self.dir / "o-00002-of-00002.gguf")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        g2 = CONV.Gguf(self.dir / "o-00002-of-00002.gguf")
        self.assertIsNone(g2.value("rotation.version"))
        self.assertEqual(g2.value("general.alignment"), 4096)
        r = self.run_tool(self.dir / "m-00001-of-00002.gguf", self.dir / "o-00001-of-00002.gguf")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        g1 = CONV.Gguf(self.dir / "o-00001-of-00002.gguf")
        self.assertEqual(g1.value("rotation.tensors")[-1], "blk.0.attn_q.weight")
        self.assertEqual((g1.value("split.count"), g2.value("split.count")), (2, 2))

    def refused(self, kv, tensors, why):
        write_gguf(self.dir / "bad.gguf", kv, tensors)
        r = self.run_tool(self.dir / "bad.gguf", self.dir / "bad-out.gguf")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(why, r.stderr)
        self.assertFalse((self.dir / "bad-out.gguf").exists())

    def test_refusals(self):
        self.refused(self.kv, self.tensors + [("mystery", [32], 99, b"\0" * 32)], "no known size")
        self.refused([k for k in self.kv if k[0] != "qwen4exp.experts.rotation"], self.tensors,
                     "no qwen4exp.experts.rotation")
        self.refused(self.kv, [t for t in self.tensors if t[0] != "blk.0.attn_q_rot.sv"],
                     "blk.0.attn_q_rot.sv is missing")
        bad = [t if t[0] != "blk.0.ffn_up_exps_rot.sv" else (t[0], t[1], F16, struct.pack("<H", 0x7E00) + t[3][2:])
               for t in self.tensors]
        self.refused(self.kv, bad, "non-finite values")

    def test_slab_moves_are_inverse(self):
        raw, codes, scales = i4r128(self.rng, 2, 3, 256)
        c, sc = CONV.blocks_to_slab(raw[:len(raw) // 2])
        self.assertEqual(bytes(c + sc), i4r7s_expected(codes, scales, 2, 3, 256)[:3 * 256 * 33 // 64])
        self.assertEqual(CONV.slab_to_blocks(c, sc), raw[:len(raw) // 2])


if __name__ == "__main__":
    unittest.main()
