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
        # A Hessian for a.weight: identity plus a rank-one term (positive
        # definite), stored as the upper triangle.
        rng = random.Random(9)
        v = [rng.uniform(-1, 1) * (3.0 if c % 7 == 0 else 1.0) for c in range(cols)]
        tri = [(1.0 if i == j else 0.0) + v[i] * v[j] for i in range(cols) for j in range(i, cols)]
        rec = struct.pack("<I", 1) + struct.pack("<I", 8) + b"a.weight" + struct.pack("<IQ", cols, 100)
        (t / "h.bin").write_bytes(rec + struct.pack(f"<{len(tri)}f", *tri))
        run_h = [sys.executable, str(HERE / "quantize.py"), "--source", str(t / "src.gguf"), "--out", str(t / "h.gguf"),
                 "--encoder", encoder, "--work", str(t / "wh"), "--threads", "2", "--hessians", str(t / "h.bin"),
                 "--damp", "0.01", "--chunk-rows", "128"]
        r = subprocess.run(run_h, capture_output=True, text=True)
        check(r.returncode == 0, "quantize.py runs with --hessians")
        errs = {l.split("\t")[0]: l.split("\t") for l in (t / "wh" / "errors.tsv").read_text().splitlines()}
        check(errs["a.weight"][5] == "ldlq" and 0 <= float(errs["a.weight"][6]) < 0.01,
              "the listed tensor is LDLQ-encoded with a small output error")
        check(errs["b.weight"][5] == "plain", "other tensors stay plain")
        check(not list((t / "wh").glob("*.hessian")), "temporary Hessian files are removed")
        run_j = [x if x != str(t / "wh") else str(t / "wj") for x in run_h]
        run_j = [x if x != str(t / "h.gguf") else str(t / "j.gguf") for x in run_j] + ["--jobs", "2"]
        r = subprocess.run(run_j, capture_output=True, text=True)
        check(r.returncode == 0 and (t / "j.gguf").read_bytes() == (t / "h.gguf").read_bytes(),
              "--jobs 2 writes the same patch")
        # --reference-*: against the same tensor the errors are unchanged;
        # against a scaled copy they are larger.
        idx = quantize.read_index(t / "src.gguf")
        (rc, rr), ty, off = idx["a.weight"]
        base = [encoder, "--file", str(t / "src.gguf"), "--offset", str(off), "--type", quantize.TYPES[ty],
                "--cols", str(rc), "--rows", str(rr), "--seed", "3", "--out", str(t / "r"), "--threads", "2"]
        ref = ["--reference-file", str(t / "src.gguf"), "--reference-offset", str(off),
               "--reference-type", quantize.TYPES[ty]]
        plain = subprocess.run(base, capture_output=True, text=True).stdout
        same = subprocess.run(base + ref, capture_output=True, text=True).stdout
        check(plain != "" and plain == same, "--reference with the same tensor gives the same errors")
        _, ty_b, off_b = idx["b.weight"]  # same element count, other values
        other = subprocess.run(base + ["--reference-file", str(t / "src.gguf"), "--reference-offset", str(off_b),
                                      "--reference-type", quantize.TYPES[ty_b]], capture_output=True, text=True).stdout
        err = lambda out: float(dict(zip(out.split()[0::2], out.split()[1::2]))["rel_mse"])
        check(other != "" and err(other) > 10 * err(plain), "--reference with another tensor reports its larger error")
    print("ALL PASS" if failures == 0 else "FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
