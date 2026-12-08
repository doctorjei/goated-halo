#!/usr/bin/env python3
"""End-to-end check of quantize.py on a synthetic Q8_0 GGUF: tensor names, types, shapes, the rotation marker,
resumption and column statistics. Usage: test_quantize.py PATH_TO_ht4_encode"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quantize  # noqa: E402


def gstr(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_source(path, tensors):
    rng = random.Random(3)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + gstr("general.alignment") + struct.pack("<II", 4, 32)
    blobs, off = [], 0
    for name, cols, rows in tensors:
        d = bytearray()
        for _ in range(cols * rows // 32):
            d += struct.pack("<e", rng.uniform(0.001, 0.01)) + bytes(rng.getrandbits(8) for _ in range(32))
        head += gstr(name) + struct.pack("<I2QIQ", 2, cols, rows, 8, off)
        off += (len(d) + 31) // 32 * 32
        blobs.append(bytes(d))
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b + b"\0" * ((-len(b)) % 32))


def main():
    encoder = sys.argv[1]
    failures = 0

    def check(ok, what):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + what)
        failures += 0 if ok else 1

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        write_source(t / "src.gguf", [("a.weight", 256, 128), ("b.weight", 128, 256)])
        cols = 256
        stats = struct.pack("<I", 8) + b"a.weight" + struct.pack("<IQ", cols, 100)
        stats += struct.pack(f"<{cols}f", *[(4.0 if c % 5 == 0 else 0.25) for c in range(cols)])
        (t / "stats.bin").write_bytes(stats)
        run = [sys.executable, str(HERE / "quantize.py"), "--source", str(t / "src.gguf"), "--out", str(t / "p.gguf"),
               "--encoder", encoder, "--work", str(t / "w"), "--threads", "2", "--stats", str(t / "stats.bin")]
        r = subprocess.run(run, capture_output=True, text=True)
        check(r.returncode == 0, "quantize.py runs")
        idx = quantize.read_index(t / "p.gguf")
        check(sorted(idx) == ["a.weight", "a_rot.su", "a_rot.sv", "b.weight", "b_rot.su", "b_rot.sv"], "patch names")
        check(idx["a.weight"][1] == 65 and tuple(idx["a.weight"][0]) == (256, 128), "a.weight is HT4 256 x 128")
        check(idx["a_rot.su"][1] == 1 and tuple(idx["a_rot.su"][0]) == (256,), "su is f16 [cols]")
        check(idx["b_rot.sv"][1] == 1 and tuple(idx["b_rot.sv"][0]) == (256,), "sv is f16 [rows]")
        check(b"qwen4exp.dense.rotation" in (t / "p.gguf").read_bytes()[:4096], "rotation marker written")
        errs = [l.split("\t") for l in (t / "w" / "errors.tsv").read_text().splitlines()]
        check([e[5] for e in errs] == ["weighted", "plain"], "statistics apply to the listed tensor only")
        check(all(float(e[4]) < 0.01 for e in errs), "weighted errors below 0.01")
        before = (t / "p.gguf").read_bytes()
        r = subprocess.run(run, capture_output=True, text=True)
        check(r.returncode == 0 and "rel_mse" not in r.stdout and (t / "p.gguf").read_bytes() == before,
              "a rerun reuses finished tensors and writes the same patch")
    print("ALL PASS" if failures == 0 else "FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
