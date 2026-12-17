#!/usr/bin/env python3
"""Rewrites a GGUF file (or one shard of a split set) with every I4R128 tensor
as I4R7S: the same codes and scales moved into per-expert slabs, so values are
bit-identical (docs/internal/models/qwen3.8-flash-next/I4R7S.md).

    to_i4r7s.py model-i4r128.gguf model-i4r7s.gguf

- Sets general.alignment = 4096 and lays every tensor out 4 KiB aligned.
- Copies every other tensor's bytes raw; a type without a known size rule is
  refused, never guessed.
- Replaces <arch>.experts.rotation and <arch>.dense.rotation with rotation.*
  records (one per I4R128/I4R7S expert tensor and HT4 tensor of the whole
  set), in the shard that carries them.
- Writes OUT.partial, verifies it by re-reading (tensor table, offsets,
  converted tensors block for block and sampled rows as values, the raw bytes
  of the rest), then renames it to OUT.

Needs Python 3 only.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import time
from pathlib import Path

I4R128, HT4, I4R7S = 64, 65, 128
BLOCK, BLOCK_BYTES = 128, 66
ALIGNMENT = 4096
TRANSFORM = "normalized-sylvester-walsh-hadamard"
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
CHUNK = 64 << 20  # bytes per copy or conversion step

# (values per block, bytes per block) of every type this tool can size: the
# GGML types and Gufo's I4R128/I4R7S. HT4 is row-sized (see tensor_bytes).
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54),
    35: (256, 66), 39: (32, 17),
    I4R128: (BLOCK, BLOCK_BYTES), I4R7S: (BLOCK, BLOCK_BYTES),
}
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY, U32 = 8, 9, 4


class ConvertError(Exception):
    pass


def tensor_bytes(ttype: int, ne: list[int], name: str) -> int:
    n = 1
    for x in ne:
        n *= x
    if ttype == HT4:  # whole 128 x 128 tiles, half a byte per value
        k = ne[0]
        if k % 128 or (n // k) % 128:
            raise ConvertError(f"{name}: HT4 shape {ne} is not in 128 x 128 tiles")
        return n // 2
    if ttype not in BLOCKS:
        raise ConvertError(f"{name}: type {ttype} has no known size; refusing to guess")
    qk, size = BLOCKS[ttype]
    if ne[0] % qk:
        raise ConvertError(f"{name}: row of {ne[0]} values is not in blocks of {qk}")
    return n // qk * size


def pad(n: int, align: int) -> int:
    return (n + align - 1) // align * align


class Gguf:
    """A GGUF file's header: raw metadata records and the tensor table."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"GGUF":
                raise ConvertError(f"{path}: not a GGUF file")
            self.version, n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
            if self.version != 3:
                raise ConvertError(f"{path}: GGUF version {self.version}, expected 3")
            self.size = path.stat().st_size
            # Headers are small next to the data; read until they parse.
            want = min(1 << 20, self.size)
            while True:
                f.seek(0)
                self.buf = f.read(want)
                try:
                    self._parse(n_tensors, n_kv)
                    break
                except (struct.error, IndexError):
                    if want >= self.size:
                        raise ConvertError(f"{path}: truncated header")
                    want = min(4 * want, self.size)
        del self.buf

    def _parse(self, n_tensors: int, n_kv: int):
        self.pos = 24
        self.kv = []  # (key, value type, raw bytes of the whole record)
        for _ in range(n_kv):
            start = self.pos
            key = self._string()
            tag = self._u32()
            self._skip(tag)
            self.kv.append((key, tag, bytes(self.buf[start:self.pos])))
        self.tensors = []
        for _ in range(n_tensors):
            name = self._string()
            n_dims = self._u32()
            ne = list(struct.unpack_from(f"<{n_dims}Q", self.buf, self.pos))
            self.pos += 8 * n_dims
            ttype, offset = struct.unpack_from("<IQ", self.buf, self.pos)
            self.pos += 12
            self.tensors.append({"name": name, "ne": ne, "type": ttype, "offset": offset})
        if self.pos > len(self.buf):
            raise IndexError
        align = self.value("general.alignment")
        self.alignment = 32 if align is None else align
        self.data_offset = pad(self.pos, self.alignment)

    def _u32(self):
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def _string(self):
        n = struct.unpack_from("<Q", self.buf, self.pos)[0]
        s = bytes(self.buf[self.pos + 8:self.pos + 8 + n])
        if len(s) != n:
            raise IndexError
        self.pos += 8 + n
        return s.decode("utf-8")

    def _skip(self, tag):
        if tag in _FIXED:
            self.pos += _FIXED[tag]
        elif tag == STRING:
            self._string()
        elif tag == ARRAY:
            sub = self._u32()
            n = struct.unpack_from("<Q", self.buf, self.pos)[0]
            self.pos += 8
            if sub in _FIXED:
                self.pos += _FIXED[sub] * n
            else:
                for _ in range(n):
                    self._skip(sub)
        else:
            raise ConvertError(f"{self.path}: unknown GGUF value type {tag}")

    def value(self, key: str):
        """A u32 or string scalar, or a string array; None when absent."""
        for k, tag, raw in self.kv:
            if k != key:
                continue
            body = raw[8 + len(k.encode()) + 4:]
            if tag == U32:
                return struct.unpack_from("<I", body)[0]
            if tag == STRING:
                return body[8:].decode()
            if tag == ARRAY and struct.unpack_from("<I", body)[0] == STRING:
                out, pos = [], 12
                for _ in range(struct.unpack_from("<Q", body, 4)[0]):
                    n = struct.unpack_from("<Q", body, pos)[0]
                    out.append(body[pos + 8:pos + 8 + n].decode())
                    pos += 8 + n
                return out
            if tag == ARRAY and struct.unpack_from("<I", body)[0] == U32:
                n = struct.unpack_from("<Q", body, 4)[0]
                return list(struct.unpack_from(f"<{n}I", body, 12))
            raise ConvertError(f"{self.path}: {key} has an unexpected type {tag}")
        return None


def shard_set(path: Path) -> list[Path]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    n = int(m.group(3))
    return [path.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


# GGUF metadata records.

def gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(key: str, v: int) -> bytes:
    return gguf_string(key) + struct.pack("<II", U32, v)


def kv_strings(key: str, vs: list[str]) -> bytes:
    return gguf_string(key) + struct.pack("<IIQ", ARRAY, STRING, len(vs)) + b"".join(map(gguf_string, vs))


def kv_u32s(key: str, vs: list[int]) -> bytes:
    return gguf_string(key) + struct.pack(f"<IIQ{len(vs)}I", ARRAY, U32, len(vs), *vs)


def signs_of(name: str, ttype: int) -> tuple[str, str]:
    """(input, output) sign tensor names of a rotated tensor."""
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    if ttype == HT4:
        return base + "_rot.su", base + "_rot.sv"
    m = re.match(r"(blk\.\d+)\.(" + "|".join(EXPERTS) + r")\.weight$", name)
    if not m:
        raise ConvertError(f"{name}: an I4R128 tensor that is not a routed-expert tensor; no known signs")
    layer, which = m.groups()
    su = "ffn_down_exps_rot.su" if which == "ffn_down_exps" else "ffn_experts_rot.su"
    return f"{layer}.{su}", f"{layer}.{which}_rot.sv"


def rotation_records(shards: list[Gguf], kinds: set[int]) -> list[bytes]:
    """rotation.* records for every tensor of the set whose type is in
    `kinds`, after checking its sign tensors (f16, +-1, the right lengths)."""
    where = {t["name"]: (g, t) for g in shards for t in g.tensors}
    names, ins, outs = [], [], []
    for g in shards:
        for t in g.tensors:
            if t["type"] not in kinds:
                continue
            su, sv = signs_of(t["name"], t["type"])
            k = t["ne"][0]
            rows = t["ne"][1] if len(t["ne"]) > 1 else 1
            if k % BLOCK or rows % BLOCK:
                raise ConvertError(f"{t['name']}: {t['ne']} not in 128-value rotation blocks")
            for sname, length in ((su, k), (sv, rows)):
                if sname not in where:
                    raise ConvertError(f"{t['name']}: sign tensor {sname} is missing")
                sg, st = where[sname]
                if st["type"] != 1 or st["ne"] != [length]:
                    raise ConvertError(f"{sname}: needs f16 [{length}], has type {st['type']} {st['ne']}")
                with sg.path.open("rb") as f:
                    f.seek(sg.data_offset + st["offset"])
                    raw = f.read(2 * length)
                # A side's vector is a diagonal: signs (experts, HT4 inputs) or signs with a
                # per-row scale folded in (HT4 outputs). Only non-finite values are refused.
                if len(raw) != 2 * length or any((v & 0x7C00) == 0x7C00
                                                  for v in struct.unpack(f"<{length}H", raw)):
                    raise ConvertError(f"{sname}: non-finite values")
            names.append(t["name"])
            ins.append(su)
            outs.append(sv)
    if len(set(names)) != len(names):
        raise ConvertError("a rotated tensor name appears twice in the set")
    n = len(names)
    return [kv_u32("rotation.version", 1),
            kv_strings("rotation.tensors", names),
            kv_strings("rotation.transform", [TRANSFORM] * n),
            kv_u32s("rotation.input_block", [BLOCK] * n),
            kv_u32s("rotation.output_block", [BLOCK] * n),
            kv_strings("rotation.input_signs", ins),
            kv_strings("rotation.output_signs", outs)]


# I4R128 blocks <-> I4R7S slab parts. Blocks are row-major (row r, group g),
# so block i's 64 code bytes go to i * 64 of the code area and its scale to
# 2 * i of the scale area.

def blocks_to_slab(src: bytes) -> tuple[bytearray, bytearray]:
    n = len(src) // BLOCK_BYTES
    codes, scales = bytearray(64 * n), bytearray(2 * n)
    for j in range(64):
        codes[j::64] = src[j::BLOCK_BYTES]
    scales[0::2] = src[64::BLOCK_BYTES]
    scales[1::2] = src[65::BLOCK_BYTES]
    return codes, scales


def slab_to_blocks(codes: bytes, scales: bytes) -> bytearray:
    n = len(scales) // 2
    out = bytearray(BLOCK_BYTES * n)
    for j in range(64):
        out[j::BLOCK_BYTES] = codes[j::64]
    out[64::BLOCK_BYTES] = scales[0::2]
    out[65::BLOCK_BYTES] = scales[1::2]
    return out


def geometry(ne: list[int]) -> tuple[int, int, int]:
    """(experts, rows, cols) of a tensor whose GGUF dims are ne."""
    cols = ne[0]
    rows = ne[1] if len(ne) > 1 else 1
    experts = 1
    for x in ne[2:]:
        experts *= x
    return experts, rows, cols


def i4r7s_row(tensor: bytes, shape: tuple[int, int, int], e: int, r: int) -> list[float]:
    """Reference: row r of expert e of an I4R7S tensor as stored values,
    as DequantizeI4R7S (src/runtime/quant/ggml_dequant.hpp)."""
    _, rows, k = shape
    slab = e * rows * k * 33 // 64
    codes = tensor[slab + r * k // 2:slab + (r + 1) * k // 2]
    out = []
    for g in range(k // BLOCK):
        at = slab + rows * k // 2 + 2 * (r * k // BLOCK + g)
        d = struct.unpack("<e", tensor[at:at + 2])[0]
        c = codes[64 * g:64 * (g + 1)]
        out += [((b & 0x0F) - 8) * d for b in c] + [((b >> 4) - 8) * d for b in c]
    return out


def i4r128_row(tensor: bytes, k: int, row: int) -> list[float]:
    """Row `row` (counting across experts) of an I4R128 tensor as stored values."""
    out = []
    for g in range(k // BLOCK):
        at = (row * k // BLOCK + g) * BLOCK_BYTES
        d = struct.unpack("<e", tensor[at + 64:at + 66])[0]
        c = tensor[at:at + 64]
        out += [((b & 0x0F) - 8) * d for b in c] + [((b >> 4) - 8) * d for b in c]
    return out


# Conversion.

def plan(path: Path) -> tuple[Gguf, bytes, list[dict], int]:
    """The input, the output's metadata records and tensor table, and its
    data offset."""
    g = Gguf(path)
    names = [t["name"] for t in g.tensors]
    if len(set(names)) != len(names):
        raise ConvertError(f"{path}: duplicate tensor names")
    if g.value("rotation.version") is not None:
        raise ConvertError(f"{path}: already carries rotation.* metadata")
    # Input layout: each tensor's bytes lie inside the file and do not overlap.
    spans = sorted((t["offset"], tensor_bytes(t["type"], t["ne"], t["name"]), t["name"]) for t in g.tensors)
    for i, (off, size, name) in enumerate(spans):
        end = spans[i + 1][0] if i + 1 < len(spans) else g.size - g.data_offset
        if off % g.alignment or off + size > end:
            raise ConvertError(f"{name}: offset {off} + {size} B overlaps or is misaligned")

    paths = shard_set(path)
    shards = [g if p == path else Gguf(p) for p in paths] if len(paths) > 1 else [g]
    arch = shards[0].value("general.architecture")
    markers = {}
    for kind, types in (("experts", {I4R128, I4R7S}), ("dense", {HT4})):
        key = f"{arch}.{kind}.rotation"
        holders = [s for s in shards if s.value(key) is not None]
        present = any(t["type"] in types for s in shards for t in s.tensors)
        if present and not holders and not any(s.value("rotation.version") is not None for s in shards):
            raise ConvertError(f"the set has {kind} rotated tensors but no {key}")
        for s in holders:
            if s.value(key) != "hadamard128":
                raise ConvertError(f"{s.path}: {key} = {s.value(key)!r}, expected 'hadamard128'")
        if g.value(key) is not None:
            markers[key] = types
    kinds = set().union(*markers.values()) if markers else set()
    records = rotation_records(shards, kinds) if markers else []

    kv, placed = [], False
    for key, tag, raw in g.kv:
        if key in markers:
            if not placed:
                kv += records
                placed = True
        elif key == "general.alignment":
            kv.append(kv_u32(key, ALIGNMENT))
        else:
            kv.append(raw)
    if g.value("general.alignment") is None:
        kv.append(kv_u32("general.alignment", ALIGNMENT))

    out, offset = [], 0
    for t in g.tensors:
        ttype = I4R7S if t["type"] == I4R128 else t["type"]
        size = tensor_bytes(ttype, t["ne"], t["name"])
        out.append({"name": t["name"], "ne": t["ne"], "type": ttype, "offset": offset,
                    "size": size, "src": t})
        offset += pad(size, ALIGNMENT)
    infos = b"".join(gguf_string(t["name"]) + struct.pack(f"<I{len(t['ne'])}QIQ", len(t["ne"]), *t["ne"],
                                                          t["type"], t["offset"]) for t in out)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(out), len(kv)) + b"".join(kv) + infos
    return g, head, out, pad(len(head), ALIGNMENT)


def convert(src_path: Path, out_path: Path, log=print) -> None:
    g, head, tensors, data = plan(src_path)
    t0 = time.time()
    total = data + sum(pad(t["size"], ALIGNMENT) for t in tensors)
    with src_path.open("rb") as src, out_path.open("wb") as f:
        f.write(head)
        f.truncate(total)  # zero padding everywhere it is not overwritten
        fd = f.fileno()
        for t in tensors:
            base = g.data_offset + t["src"]["offset"]
            dst = data + t["offset"]
            if t["src"]["type"] != I4R128:
                for at in range(0, t["size"], CHUNK):
                    src.seek(base + at)
                    os.pwrite(fd, src.read(min(CHUNK, t["size"] - at)), dst + at)
                continue
            experts, rows, k = geometry(t["ne"])
            row_bytes = k // BLOCK * BLOCK_BYTES
            step = max(1, CHUNK // row_bytes)
            slab = rows * row_bytes
            for e in range(experts):
                for r0 in range(0, rows, step):
                    n = min(step, rows - r0)
                    src.seek(base + e * slab + r0 * row_bytes)
                    codes, scales = blocks_to_slab(src.read(n * row_bytes))
                    if n == rows:
                        os.pwrite(fd, codes + scales, dst + e * slab)
                    else:
                        os.pwrite(fd, codes, dst + e * slab + r0 * k // 2)
                        os.pwrite(fd, scales, dst + e * slab + rows * k // 2 + r0 * k // 64)
            log(f"{t['name']}: I4R128 -> I4R7S, {experts} x {rows} x {k} ({time.time() - t0:.0f} s)")


def verify(src_path: Path, out_path: Path) -> None:
    """Re-reads the output and checks it against the input."""
    g, head, want, data = plan(src_path)
    o = Gguf(out_path)
    if o.value("general.alignment") != ALIGNMENT or o.data_offset != data:
        raise ConvertError("output alignment or data offset is wrong")
    with out_path.open("rb") as f:
        if f.read(len(head)) != head:
            raise ConvertError("output header differs from the plan")
    if len(o.tensors) != len(want):
        raise ConvertError("output tensor count differs")
    offset = 0
    for got, t in zip(o.tensors, want):
        if (got["name"], got["ne"], got["type"]) != (t["name"], t["ne"], t["type"]) or got["offset"] != offset:
            raise ConvertError(f"{t['name']}: output tensor table entry is wrong")
        offset += pad(tensor_bytes(got["type"], got["ne"], got["name"]), ALIGNMENT)
    if o.size != data + offset:
        raise ConvertError(f"output is {o.size} B, expected {data + offset}")
    with src_path.open("rb") as src, out_path.open("rb") as out:
        for t in want:
            base_in = g.data_offset + t["src"]["offset"]
            base_out = data + t["offset"]
            if t["src"]["type"] != I4R128:
                for at in range(0, t["size"], CHUNK):
                    n = min(CHUNK, t["size"] - at)
                    src.seek(base_in + at)
                    out.seek(base_out + at)
                    if src.read(n) != out.read(n):
                        raise ConvertError(f"{t['name']}: bytes differ from the input")
                continue
            experts, rows, k = geometry(t["ne"])
            slab = rows * k * 33 // 64
            for e in range(experts):
                src.seek(base_in + e * slab)
                a = src.read(slab)
                out.seek(base_out + e * slab)
                b = out.read(slab)
                if slab_to_blocks(b[:rows * k // 2], b[rows * k // 2:]) != a:
                    raise ConvertError(f"{t['name']}: expert {e} blocks differ from the input")
                # Values through the reference, first and last row of the
                # first and last expert.
                if e in (0, experts - 1):
                    for r in {0, rows - 1}:
                        if i4r7s_row(b, (1, rows, k), 0, r) != i4r128_row(a, k, r):
                            raise ConvertError(f"{t['name']}: expert {e} row {r} values differ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path, help="I4R128 GGUF file or shard")
    ap.add_argument("output", type=Path, help="I4R7S GGUF file or shard")
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("output must differ from input")
    partial = args.output.with_name(args.output.name + ".partial")
    try:
        convert(args.input, partial)
        verify(args.input, partial)
    except ConvertError as e:
        raise SystemExit(f"to_i4r7s: {e}")
    os.replace(partial, args.output)
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e9:.2f} GB, verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
