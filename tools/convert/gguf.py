"""GGUF reading and writing for the conversion tools.

Reading keeps every KV record as its raw bytes, so a writer can pass metadata
through untouched; `kv_value` decodes one when a tool needs the value. A split
set is opened from any one shard. Tensor data is reached through mmap, or with
`use_mmap=False` through pread, which keeps very large sources out of the
page-table and the process's resident size.

Writing builds a header from raw KV records and tensor infos, with each
tensor's data aligned; `shard_headers` adds the split keys for sharded output.

Uses only the Python 3 standard library.
"""
from __future__ import annotations

import mmap
import os
import re
import struct
from bisect import bisect_right
from pathlib import Path

# GGUF metadata value types.
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_SCALAR = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i",
           FLOAT32: "<f", BOOL: "<?", UINT64: "<Q", INT64: "<q", FLOAT64: "<d"}
DEFAULT_ALIGNMENT = 32
COPY_CHUNK = 64 << 20


class _Cursor:
    """Sequential reads of a header of any size, fetched with pread in growing pieces."""

    def __init__(self, fd: int, path: Path):
        self.fd, self.path = fd, path
        self.buf = b""
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        while len(self.buf) < end:
            more = os.pread(self.fd, max(end - len(self.buf), len(self.buf), 1 << 20), len(self.buf))
            if not more:
                raise ValueError(f"{self.path}: truncated GGUF header")
            self.buf += more
        b = self.buf[self.pos:end]
        self.pos = end
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def string(self) -> str:
        (n,) = self.unpack("<Q")
        return self.take(n).decode("utf-8")

    def skip_value(self, tag: int):
        if tag in _SCALAR:
            self.take(struct.calcsize(_SCALAR[tag]))
        elif tag == STRING:
            self.string()
        elif tag == ARRAY:
            sub, n = self.unpack("<IQ")
            if sub in _SCALAR:
                self.take(struct.calcsize(_SCALAR[sub]) * n)
            else:
                for _ in range(n):
                    self.skip_value(sub)
        else:
            raise ValueError(f"{self.path}: unknown GGUF value type {tag}")

    def value(self, tag: int):
        if tag in _SCALAR:
            return self.unpack(_SCALAR[tag])[0]
        if tag == STRING:
            return self.string()
        if tag == ARRAY:
            sub, n = self.unpack("<IQ")
            return sub, [self.value(sub) for _ in range(n)]
        raise ValueError(f"{self.path}: unknown GGUF value type {tag}")


class Gguf:
    """One GGUF file: raw KV records and tensor infos; data by mmap or pread."""

    def __init__(self, path: Path, use_mmap: bool = True):
        self.path = Path(path)
        self.file = self.path.open("rb")
        fd = self.file.fileno()
        self.size = os.fstat(fd).st_size
        self.data = mmap.mmap(fd, 0, access=mmap.ACCESS_READ) if use_mmap else None
        c = _Cursor(fd, self.path)
        if c.take(4) != b"GGUF":
            raise ValueError(f"{self.path}: not a GGUF file")
        self.version, n_tensors, n_kv = c.unpack("<IQQ")
        self.kv = []  # (key, raw bytes of the whole record)
        self.alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            start = c.pos
            key = c.string()
            (tag,) = c.unpack("<I")
            if key == "general.alignment":
                self.alignment = c.value(tag)
            else:
                c.skip_value(tag)
            self.kv.append((key, c.buf[start:c.pos]))
        self.tensors = []
        for _ in range(n_tensors):
            name = c.string()
            (n_dims,) = c.unpack("<I")
            ne = c.unpack(f"<{n_dims}Q")
            ttype, offset = c.unpack("<IQ")
            self.tensors.append({"name": name, "ne": list(ne), "type": ttype,
                                 "offset": offset, "file": self})
        self.data_offset = align_up(c.pos, self.alignment)
        # A tensor's span runs to the next tensor's data (or the end of the
        # file), so it includes the padding and copies byte for byte.
        ends = sorted({t["offset"] for t in self.tensors} | {self.size - self.data_offset})
        for t in self.tensors:
            # A truncated shard (an interrupted download) leaves a tensor
            # starting at or past the end of the file.
            if t["offset"] >= ends[-1]:
                raise ValueError(f"{self.path}: {t['name']} starts past the end of the file (truncated?)")
            t["span"] = ends[bisect_right(ends, t["offset"])] - t["offset"]

    def raw(self, t, nbytes=None, start: int = 0):
        """`nbytes` (default: the span) of tensor `t`'s data from byte `start`."""
        n = t["span"] - start if nbytes is None else nbytes
        pos = self.data_offset + t["offset"] + start
        if self.data is not None:
            return self.data[pos:pos + n]
        out = bytearray()
        while len(out) < n:
            more = os.pread(self.file.fileno(), n - len(out), pos + len(out))
            if not more:
                raise ValueError(f"{self.path}: {t['name']} runs past the end of the file")
            out += more
        return bytes(out)

    def copy(self, t, f, chunk: int = COPY_CHUNK):
        """Writes tensor `t`'s span (data and padding) to `f` in pieces."""
        for start in range(0, t["span"], chunk):
            f.write(self.raw(t, min(chunk, t["span"] - start), start))


class GgufSet:
    """A split set (or one file) read as one model: metadata from the first shard."""

    def __init__(self, path: Path, use_mmap: bool = True):
        self.shards = [Gguf(p, use_mmap) for p in shard_set(Path(path))]
        self.kv = self.shards[0].kv
        self.alignment = self.shards[0].alignment
        self.tensors = [t for g in self.shards for t in g.tensors]
        self.by_name = {}
        for t in self.tensors:
            if t["name"] in self.by_name:
                raise ValueError(f"{path}: tensor {t['name']} appears twice in the set")
            self.by_name[t["name"]] = t


def shard_set(path: Path) -> list[Path]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    n = int(m.group(3))
    return [path.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def shard_paths(out: Path, count: int) -> list[Path]:
    """Output names in the llama.cpp split convention; one shard keeps `out`."""
    if count == 1:
        return [out]
    stem = out.name[:-5] if out.name.endswith(".gguf") else out.name
    return [out.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


# GGML storage types: (elements per block, bytes per block).
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
          9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
          15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
          21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
          27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 64: (128, 66)}
HT4, Q6G64, FP8G = 65, 67, 68


def tensor_nbytes(ne, ttype: int) -> int | None:
    """Data bytes of a tensor (without padding); None for an unknown type or a
    shape its type refuses. Matches EncodedSizeBytes and RowSizedEncodedBytes."""
    n = 1
    for d in ne:
        n *= d
    cols = ne[0] if ne else 1
    rows = n // cols if cols else 0
    if ttype in BLOCKS:
        qk, size = BLOCKS[ttype]
        return None if cols % qk else n // qk * size
    if ttype == HT4:
        return n // 2 if cols % 128 == 0 and rows % 128 == 0 else None
    if ttype == Q6G64:
        return rows * ((13 * cols // 16 + 15) // 16 * 16) if cols % 64 == 0 else None
    if ttype == FP8G:
        return align_up(n, 64) + 4
    return None


def align_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def padding(nbytes: int, alignment: int) -> bytes:
    """The zeros that follow `nbytes` of data up to the next aligned offset."""
    return b"\0" * ((-nbytes) % alignment)


def string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(tag: int, value) -> bytes:
    if tag in _SCALAR:
        return struct.pack(_SCALAR[tag], value)
    if tag == STRING:
        return string(value)
    if tag == ARRAY:
        sub, items = value
        return struct.pack("<IQ", sub, len(items)) + b"".join(_value(sub, v) for v in items)
    raise ValueError(f"unknown GGUF value type {tag}")


def kv_record(key: str, tag: int, value) -> bytes:
    """One KV record; an ARRAY value is (element type, list of values)."""
    return string(key) + struct.pack("<I", tag) + _value(tag, value)


def kv_value(record: bytes):
    """(key, type, value) of a raw KV record, the inverse of `kv_record`."""
    c = _Cursor(-1, Path("<record>"))
    c.buf = bytes(record)
    key = c.string()
    (tag,) = c.unpack("<I")
    value = c.value(tag)
    if c.pos != len(c.buf):
        raise ValueError(f"{key}: {len(c.buf) - c.pos} bytes after the value")
    return key, tag, value


def _key(record: bytes) -> str:
    (n,) = struct.unpack_from("<Q", record)
    return bytes(record[8:8 + n]).decode("utf-8")


def tensor_info(name: str, ne, ttype: int, offset: int) -> bytes:
    return string(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ttype, offset)


def header(kv: list[bytes], tensors, alignment: int = DEFAULT_ALIGNMENT,
           version: int = 3) -> tuple[bytes, list[int]]:
    """The header, padded to the data start, and each tensor's data offset.

    `kv` holds raw records in output order; `tensors` holds (name, ne, type,
    nbytes). Each tensor's data starts aligned; write it followed by
    `padding(nbytes, alignment)`.
    """
    # Readers take the alignment from this key alone.
    stated = [kv_value(rec)[2] for rec in kv if _key(rec) == "general.alignment"]
    if stated != ([alignment] if stated or alignment != DEFAULT_ALIGNMENT else []):
        raise ValueError(f"general.alignment {stated} does not state the alignment {alignment}")
    infos = bytearray()
    offsets = []
    offset = 0
    for name, ne, ttype, nbytes in tensors:
        offsets.append(offset)
        infos += tensor_info(name, ne, ttype, offset)
        offset += align_up(nbytes, alignment)
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv)) + b"".join(kv) + bytes(infos)
    return head + padding(len(head), alignment), offsets


def split_kv(no: int, count: int, n_tensors: int) -> list[bytes]:
    """llama.cpp's split keys (gguf-split writes u16, u16, i32)."""
    return [kv_record("split.no", UINT16, no), kv_record("split.count", UINT16, count),
            kv_record("split.tensors.count", INT32, n_tensors)]


def shard_headers(kv: list[bytes], shards, alignment: int = DEFAULT_ALIGNMENT,
                  version: int = 3) -> list[tuple[bytes, list[int]]]:
    """Headers for output split into `shards` (lists of `header` tensors).

    Input split keys are dropped. As with llama.cpp's gguf-split, the metadata
    goes in the first shard and every shard gets the split keys; later shards
    also carry general.alignment if the metadata has it, since each shard is
    parsed on its own.
    """
    kv = [rec for rec in kv if not _key(rec).startswith("split.")]
    if len(shards) == 1:
        return [header(kv, shards[0], alignment, version)]
    total = sum(len(s) for s in shards)
    rest = [rec for rec in kv if _key(rec) == "general.alignment"]
    return [header((kv if i == 0 else rest) + split_kv(i, len(shards), total), s, alignment, version)
            for i, s in enumerate(shards)]
