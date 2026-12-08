#!/usr/bin/env python3
"""Encodes the dense matrices of a GGUF file as HT4 (src/runtime/quant/ht4_store.hpp) into a patch GGUF.

The patch holds, for each matrix X.weight, X.weight as HT4 (GGUF type 65) with its f16 rotation vectors X_rot.su
(cols) and X_rot.sv (rows), plus the metadata qwen4exp.dense.rotation = hadamard128. Swap its tensors into a model
file to use them.

    quantize.py --source dense.gguf --out ht4-patch.gguf --encoder build/ht4_encode \\
                [--names names.txt] [--search-lib libht4search.so] [--seed 1] [--work DIR] [--jobs N] \\
                [--stats activations.bin [--weight-exponent A] [--clamp LO,HI]]
                [--hessians hessians.bin [--damp D] [--chunk-rows R] [--no-refit]]

The source holds the matrices as Q8_0, BF16, F16 or F32 (one file). --names limits the conversion to listed
tensors. Each tensor's result is kept in --work, so a rerun continues after the last finished tensor; per-tensor
relative squared errors go to WORK/errors.tsv. --jobs runs N encoders at once (matrices are independent;
the results do not depend on it). --stats gives per-column input mean squares by tensor name
(records of [u32 name length][name][u32 cols][u64 rows][cols f32]); listed tensors are encoded for the
activation-weighted error (ht4_encode --col-weights). --hessians gives input second moments E[x x^T] by
tensor (records of [u32 name count]{[u32 length][name]}[u32 cols][u64 rows][upper triangle f32, row-major]);
listed tensors are encoded for the output error (block LDLQ, ht4_encode --hessian). The remaining options pass
through to ht4_encode. Needs only Python 3.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

TYPES = {0: "f32", 1: "f16", 30: "bf16", 8: "q8_0"}
HT4, F16 = 65, 1
ALIGN = 32


def read_index(path: Path):
    """Tensor infos of a GGUF file: name -> (dims, type, absolute data offset)."""
    with path.open("rb") as f:
        d = f.read(64 << 20)
    assert d[:4] == b"GGUF", f"{path}: not a GGUF file"
    nt, nk = struct.unpack_from("<QQ", d, 8)
    p = 24
    align = 32

    def s():
        nonlocal p
        n = struct.unpack_from("<Q", d, p)[0]
        p += 8
        v = d[p:p + n].decode()
        p += n
        return v

    def val(t):
        nonlocal p
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == 8:
            return s()
        if t == 9:
            at = struct.unpack_from("<I", d, p)[0]
            n = struct.unpack_from("<Q", d, p + 4)[0]
            p += 12
            for _ in range(n):
                val(at)
            return None
        v = d[p:p + sz[t]]
        p += sz[t]
        return v

    for _ in range(nk):
        k = s()
        t = struct.unpack_from("<I", d, p)[0]
        p += 4
        v = val(t)
        if k == "general.alignment":
            align = struct.unpack("<I", v)[0]
    infos = []
    for _ in range(nt):
        n = s()
        nd = struct.unpack_from("<I", d, p)[0]
        p += 4
        dims = struct.unpack_from(f"<{nd}Q", d, p)
        p += 8 * nd
        ty, off = struct.unpack_from("<IQ", d, p)
        p += 12
        infos.append((n, dims, ty, off))
    base = (p + align - 1) // align * align
    return {n: (dims, ty, base + off) for n, dims, ty, off in infos}


def read_stats(path: Path) -> dict:
    """Per-column input mean squares by tensor name, as raw f32 bytes."""
    d = path.read_bytes()
    p, out = 0, {}
    while p < len(d):
        n = struct.unpack_from("<I", d, p)[0]
        p += 4
        name = d[p:p + n].decode()
        p += n
        cols, _rows = struct.unpack_from("<IQ", d, p)
        p += 12
        out[name] = d[p:p + 4 * cols]
        p += 4 * cols
    return out


def read_hessians(path: Path) -> dict:
    """Tensor name -> (cols, file offset of its upper triangle) of a calibration file."""
    out = {}
    with path.open("rb") as f:
        while True:
            head = f.read(4)
            if not head:
                break
            names = []
            for _ in range(struct.unpack("<I", head)[0]):
                n = struct.unpack("<I", f.read(4))[0]
                names.append(f.read(n).decode())
            cols, _rows = struct.unpack("<IQ", f.read(12))
            off = f.tell()
            for name in names:
                out[name] = (cols, off)
            f.seek(4 * cols * (cols + 1) // 2, 1)
    return out


def write_upper_hessian(src: Path, cols: int, off: int, dst: Path) -> None:
    """Copies a tensor's upper triangle out of a calibration file (ht4_encode --hessian-upper)."""
    with src.open("rb") as f:
        f.seek(off)
        dst.write_bytes(f.read(4 * cols * (cols + 1) // 2))


def gstr(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--names", type=Path)
    ap.add_argument("--search-lib")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--weight-exponent")
    ap.add_argument("--clamp")
    ap.add_argument("--hessians", type=Path)
    ap.add_argument("--damp")
    ap.add_argument("--chunk-rows")
    ap.add_argument("--no-refit", action="store_true")
    a = ap.parse_args()
    idx = read_index(a.source)
    if a.names:
        names = [l.split()[0] for l in a.names.read_text().splitlines() if l.strip()]
    else:
        names = [n for n, (dims, ty, _) in idx.items() if len(dims) == 2 and ty in TYPES]
    for n in names:
        dims, ty, _ = idx[n]
        if len(dims) != 2 or dims[0] % 128 or dims[1] % 128 or ty not in TYPES:
            sys.exit(f"{n}: HT4 needs a 2-D Q8_0/BF16/F16/F32 matrix of 128 x 128 tiles, got {dims} type {ty}")
    work = a.work or a.out.with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    stats = read_stats(a.stats) if a.stats else {}
    hessians = read_hessians(a.hessians) if a.hessians else {}
    errors = work / "errors.tsv"

    def encode(n: str) -> str:
        """Runs the encoder on one matrix; returns its progress line."""
        stem = work / n
        dims, ty, off = idx[n]
        cols, rows = dims
        seed = (a.seed * 0x9E3779B1 ^ zlib.crc32(n.encode())) & 0xFFFFFFFFFFFF
        cmd = [str(a.encoder), "--file", str(a.source), "--offset", str(off), "--type", TYPES[ty],
               "--cols", str(cols), "--rows", str(rows), "--seed", str(seed), "--out", str(stem),
               "--threads", str(a.threads)]
        if a.search_lib:
            cmd += ["--search-lib", a.search_lib]
        hfile = None
        if n in hessians:
            hc, hoff = hessians[n]
            if hc != cols:
                raise RuntimeError(f"{n}: Hessian of {hc} columns, matrix has {cols}")
            hfile = work / (n + ".hessian")
            write_upper_hessian(a.hessians, hc, hoff, hfile)
            cmd += ["--hessian-upper", str(hfile)]
            for flag, val in (("--damp", a.damp), ("--chunk-rows", a.chunk_rows)):
                if val:
                    cmd += [flag, val]
            if a.no_refit:
                cmd += ["--no-refit"]
        elif n in stats:
            if len(stats[n]) != 4 * cols:
                raise RuntimeError(f"{n}: statistics for {len(stats[n]) // 4} columns, matrix has {cols}")
            colw = work / (n + ".colw")
            colw.write_bytes(stats[n])
            cmd += ["--col-weights", str(colw)]
            for flag, val in (("--weight-exponent", a.weight_exponent), ("--clamp", a.clamp)):
                if val:
                    cmd += [flag, val]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if hfile is not None:
            hfile.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"{n}: encoder failed: {r.stderr.strip()}")
        words = r.stdout.split()
        vals = dict(zip(words[0::2], words[1::2]))
        err, weighted, hrel = vals["rel_mse"], vals["weighted_rel_mse"], vals.get("hessian_rel", "-1")
        tag = "ldlq" if n in hessians else "weighted" if n in stats else "plain"
        with lock:
            with errors.open("a") as f:
                f.write(f"{n}\t{cols}\t{rows}\t{err}\t{weighted}\t{tag}\t{hrel}\n")
            (work / (n + ".done")).touch()
        return f"{n} {cols}x{rows} rel_mse {err} weighted {weighted} hessian_rel {hrel} ({tag})"

    # Matrices are independent, so --jobs runs several encoders at once (same results, in any order).
    lock = threading.Lock()
    todo = [n for n in names if not (work / (n + ".done")).exists()]
    done = len(names) - len(todo)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        futures = [pool.submit(encode, n) for n in todo]
        try:
            for fut in concurrent.futures.as_completed(futures):
                done += 1
                print(f"[{done}/{len(names)}] {fut.result()}", flush=True)
        except RuntimeError as e:
            for f in futures:
                f.cancel()
            sys.exit(str(e))
    # The patch: HT4 payloads and their f16 vectors, in name order.
    entries = []
    for n in names:
        cols, rows = idx[n][0]
        base = n[:-len(".weight")] if n.endswith(".weight") else n
        entries += [(n, (cols, rows), HT4, work / (n + ".payload")),
                    (base + "_rot.su", (cols,), F16, work / (n + ".su")),
                    (base + "_rot.sv", (rows,), F16, work / (n + ".sv"))]
    kv = [gstr("general.alignment") + struct.pack("<II", 4, ALIGN),
          gstr("qwen4exp.dense.rotation") + struct.pack("<I", 8) + gstr("hadamard128")]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kv)) + b"".join(kv)
    off = 0
    for name, dims, ty, path in entries:
        head += gstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        head += struct.pack("<IQ", ty, off)
        off += (path.stat().st_size + ALIGN - 1) // ALIGN * ALIGN
    head += b"\0" * ((-len(head)) % ALIGN)
    tmp = a.out.with_name(a.out.name + ".part")
    with tmp.open("wb") as f:
        f.write(head)
        for _, _, _, path in entries:
            data = path.read_bytes()
            f.write(data + b"\0" * ((-len(data)) % ALIGN))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(names)} HT4 matrices")
    return 0


if __name__ == "__main__":
    sys.exit(main())
