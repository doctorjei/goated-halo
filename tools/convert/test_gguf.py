"""Checks of gguf.py on synthetic files: every KV value type through
read -> write -> read, alignment and offsets, mmap and pread access, a header
larger than any read piece, split sets in and out.

Run: python3 tools/convert/test_gguf.py
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf as G  # noqa: E402

VALUES = [
    ("t.u8", G.UINT8, 255), ("t.i8", G.INT8, -128), ("t.u16", G.UINT16, 65535),
    ("t.i16", G.INT16, -32768), ("t.u32", G.UINT32, 2**32 - 1), ("t.i32", G.INT32, -2**31),
    ("t.f32", G.FLOAT32, struct.unpack("<f", struct.pack("<f", 0.1))[0]), ("t.bool", G.BOOL, True),
    ("t.str", G.STRING, "café \U0001f600"), ("t.u64", G.UINT64, 2**64 - 1),
    ("t.i64", G.INT64, -2**63), ("t.f64", G.FLOAT64, -1e300),
    ("t.arr_u8", G.ARRAY, (G.UINT8, [0, 1, 255])),
    ("t.arr_f32", G.ARRAY, (G.FLOAT32, [1.5, -2.0])),
    ("t.arr_str", G.ARRAY, (G.STRING, ["a", "", "été"])),
    ("t.arr_empty", G.ARRAY, (G.INT64, [])),
    ("t.arr_bool", G.ARRAY, (G.BOOL, [False, True])),
    ("t.arr_arr", G.ARRAY, (G.ARRAY, [(G.INT16, [1, -1]), (G.STRING, ["x"])])),
]


def write(path: Path, kv: list[bytes], tensors, alignment: int = 32) -> list[int]:
    head, offsets = G.header(kv, [(n, ne, t, len(r)) for n, ne, t, r in tensors], alignment)
    with path.open("wb") as f:
        f.write(head)
        for *_, raw in tensors:
            f.write(raw + G.padding(len(raw), alignment))
    return offsets


def tensors(seed: int, count: int):
    # Odd sizes so every tensor needs padding.
    return [(f"t{seed}.{i}", [3 + i, 2], 0 if i % 2 else 8, bytes((seed + i + k) % 251 for k in range(7 + 13 * i)))
            for i in range(count)]


def check_kv_types(tmp: Path):
    # Encoding against hand-packed bytes, independent of the writer.
    assert G.kv_record("k", G.UINT32, 7) == struct.pack("<Q", 1) + b"k" + struct.pack("<II", 4, 7)
    assert G.kv_record("k", G.ARRAY, (G.STRING, ["ab"])) == (
        struct.pack("<Q", 1) + b"k" + struct.pack("<IIQ", 9, 8, 1) + struct.pack("<Q", 2) + b"ab")
    kv = [G.kv_record(k, t, v) for k, t, v in VALUES]
    for rec, want in zip(kv, VALUES):
        assert G.kv_value(rec) == want, (G.kv_value(rec), want)
    ts = tensors(1, 3)
    write(tmp / "kv.gguf", kv, ts)
    g = G.Gguf(tmp / "kv.gguf")
    assert [k for k, _ in g.kv] == [k for k, _, _ in VALUES]
    assert [raw for _, raw in g.kv] == kv
    assert [G.kv_value(raw) for _, raw in g.kv] == VALUES
    # Raw passthrough: writing what was read gives the same file.
    write(tmp / "kv2.gguf", [raw for _, raw in g.kv], [(t["name"], t["ne"], t["type"], g.raw(t, len(r)))
                                                       for t, (*_, r) in zip(g.tensors, ts)])
    assert (tmp / "kv2.gguf").read_bytes() == (tmp / "kv.gguf").read_bytes()
    try:
        G.kv_value(kv[0] + b"\0")
        raise AssertionError("trailing bytes accepted")
    except ValueError:
        pass


def check_alignment(tmp: Path):
    for alignment in (32, 64, 256):
        kv = [G.kv_record("general.architecture", G.STRING, "toy")]
        if alignment != 32:
            kv.append(G.kv_record("general.alignment", G.UINT32, alignment))
        ts = tensors(alignment, 5)
        path = tmp / f"a{alignment}.gguf"
        offsets = write(path, kv, ts, alignment)
        data = path.read_bytes()
        for use_mmap in (True, False):
            g = G.Gguf(path, use_mmap=use_mmap)
            assert g.alignment == alignment and g.data_offset % alignment == 0
            assert [t["offset"] for t in g.tensors] == offsets
            for t, (name, ne, ttype, raw) in zip(g.tensors, ts):
                assert (t["name"], t["ne"], t["type"]) == (name, ne, ttype)
                assert t["offset"] % alignment == 0
                assert t["span"] == G.align_up(len(raw), alignment)
                assert bytes(g.raw(t, len(raw))) == raw
                assert bytes(g.raw(t)) == raw + G.padding(len(raw), alignment)
                assert bytes(g.raw(t, 3, 2)) == raw[2:5]
                assert data[g.data_offset + t["offset"]:][:len(raw)] == raw
            with (tmp / "copy.bin").open("wb") as f:
                for t in g.tensors:
                    g.copy(t, f, chunk=5)
            assert (tmp / "copy.bin").read_bytes() == data[g.data_offset:]
    # A non-default alignment must be stated, and a stated one must match.
    for kv, alignment in (([], 64), ([G.kv_record("general.alignment", G.UINT32, 64)], 32)):
        try:
            G.header(kv, [], alignment)
            raise AssertionError("alignment mismatch accepted")
        except ValueError:
            pass


def check_large_header(tmp: Path):
    # Several MiB of metadata, more than the first pread piece (1 MiB), so the
    # header reader has to grow its buffer.
    tokens = [f"token-{i:07d}" for i in range(200_000)]
    kv = [G.kv_record("tokenizer.ggml.tokens", G.ARRAY, (G.STRING, tokens)),
          G.kv_record("t.after", G.UINT32, 5)]
    ts = tensors(3, 2)
    write(tmp / "big.gguf", kv, ts)
    g = G.Gguf(tmp / "big.gguf", use_mmap=False)
    assert g.data_offset > 4 << 20
    assert G.kv_value(dict(g.kv)["tokenizer.ggml.tokens"])[2] == (G.STRING, tokens)
    assert G.kv_value(dict(g.kv)["t.after"])[2] == 5
    assert [bytes(g.raw(t, len(r))) for t, (*_, r) in zip(g.tensors, ts)] == [r for *_, r in ts]


def check_sets(tmp: Path):
    assert G.shard_paths(tmp / "m.gguf", 1) == [tmp / "m.gguf"]
    assert G.shard_paths(tmp / "m.gguf", 2) == [tmp / "m-00001-of-00002.gguf", tmp / "m-00002-of-00002.gguf"]
    for alignment in (32, 64):
        kv = [G.kv_record("general.architecture", G.STRING, "toy"),
              G.kv_record("split.count", G.UINT16, 9),  # stale input split keys are dropped
              G.kv_record("toy.block_count", G.UINT32, 2)]
        if alignment != 32:
            kv.insert(1, G.kv_record("general.alignment", G.UINT32, alignment))
        parts = [tensors(10, 3), tensors(20, 1), tensors(30, 2)]
        paths = G.shard_paths(tmp / f"s{alignment}.gguf", len(parts))
        heads = G.shard_headers(kv, [[(n, ne, t, len(r)) for n, ne, t, r in p] for p in parts], alignment)
        for path, (head, _), p in zip(paths, heads, parts):
            with path.open("wb") as f:
                f.write(head)
                for *_, raw in p:
                    f.write(raw + G.padding(len(raw), alignment))
        # Opened from the last shard, read as one model in shard order.
        s = G.GgufSet(paths[-1])
        assert [sh.path for sh in s.shards] == paths
        assert [t["name"] for t in s.tensors] == [n for p in parts for n, *_ in p]
        assert s.alignment == alignment
        want_meta = [k for k in (G.kv_value(r)[0] for r in kv) if not k.startswith("split.")]
        for i, sh in enumerate(s.shards):
            keys = [k for k, _ in sh.kv]
            split = {k: G.kv_value(r)[1:] for k, r in sh.kv if k.startswith("split.")}
            assert split == {"split.no": (G.UINT16, i), "split.count": (G.UINT16, 3),
                             "split.tensors.count": (G.INT32, 6)}, split
            meta = [k for k in keys if not k.startswith("split.")]
            assert meta == (want_meta if i == 0 else ["general.alignment"] * (alignment != 32)), meta
            assert sh.alignment == alignment
        for name, ne, ttype, raw in (t for p in parts for t in p):
            t = s.by_name[name]
            assert bytes(t["file"].raw(t, len(raw))) == raw
        # One output shard: no split keys at all.
        (head, _), = G.shard_headers(kv, [[(n, ne, t, len(r)) for n, ne, t, r in parts[0]]], alignment)
        with (tmp / "one.gguf").open("wb") as f:
            f.write(head)
            for *_, raw in parts[0]:
                f.write(raw + G.padding(len(raw), alignment))
        assert not any(k.startswith("split.") for k, _ in G.Gguf(tmp / "one.gguf").kv)
    # A name repeated across shards is an error, not a silent overwrite.
    write(tmp / "d-00001-of-00002.gguf", [], tensors(1, 2))
    write(tmp / "d-00002-of-00002.gguf", [], tensors(1, 1))
    try:
        G.GgufSet(tmp / "d-00001-of-00002.gguf")
        raise AssertionError("duplicate tensor accepted")
    except ValueError:
        pass
    # A truncated shard whose last tensor starts past the end is refused.
    write(tmp / "t.gguf", [], tensors(1, 3))
    data = (tmp / "t.gguf").read_bytes()
    t = G.Gguf(tmp / "t.gguf")
    (tmp / "t.gguf").write_bytes(data[:t.data_offset + t.tensors[-1]["offset"]])
    try:
        G.Gguf(tmp / "t.gguf")
        raise AssertionError("truncated file accepted")
    except ValueError:
        pass


def check_sizes():
    # Against EncodedSizeBytes / RowSizedEncodedBytes (gguf_reader.cpp).
    assert G.tensor_nbytes([64, 3], 0) == 768 and G.tensor_nbytes([64, 3], 30) == 384
    assert G.tensor_nbytes([64, 3], 8) == 2 * 3 * 34 and G.tensor_nbytes([256, 2], 12) == 2 * 144
    assert G.tensor_nbytes([128, 2], 64) == 2 * 66 and G.tensor_nbytes([48, 2], 8) is None
    assert G.tensor_nbytes([256, 128], G.HT4) == 256 * 128 // 2 and G.tensor_nbytes([256, 64], G.HT4) is None
    assert G.tensor_nbytes([128, 3], G.Q6G64) == 3 * 112 and G.tensor_nbytes([100], G.FP8G) == 132
    assert G.tensor_nbytes([4], 99) is None


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        check_kv_types(tmp)
        check_alignment(tmp)
        check_large_header(tmp)
        check_sets(tmp)
    check_sizes()
    print("PASS: gguf.py (KV types, alignment, mmap/pread, large header, split sets, tensor sizes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
