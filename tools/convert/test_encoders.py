"""Checks of the fp8g format through convert.py and the real gguf_encode
worker, on a synthetic GGUF with BF16, F16, F32 and Q8_0 sources:

- the bytes equal the store's encoder over the whole tensor at once (the
  worker given one piece of rows) and an independent Python encoder,
  whatever the piece boundaries (pieces of 2 or 3 rows);
- an all-zero table;
- `file=` writes the side file and its link key;
- a run stopped part way through pass 2 resumes from its state and ends
  with the same bytes, also when the .part is lost before the rerun, and
  the worker skips the pieces its state counts.

Run: GUFO_CONVERT_ENCODER=build/release/gguf_encode python3 tools/convert/test_encoders.py
"""
from __future__ import annotations

import os
import random
import struct
import subprocess
import sys
import tempfile
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf as G  # noqa: E402
import test_convert as T  # noqa: E402

CONVERT = HERE / "convert.py"
F32, F16, Q8_0, BF16 = T.F32, T.F16, T.Q8_0, T.BF16
CHUNK = 3  # fp8g rows per piece in the stopped run

SOURCE = [("token_embd.weight", [64, 4], BF16),
          ("blk.0.a.weight", [128, 7], F32),
          ("blk.0.b.weight", [64, 9], F16),
          ("blk.0.c.weight", [192, 5], Q8_0),
          ("per_layer_token_embd.weight", [64, 37], BF16),
          ("blk.0.zero_table.weight", [32, 11], F32)]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp8(code: int) -> float:
    e, m = (code >> 3) & 15, code & 7
    v = m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)
    return -v if code & 0x80 else v


MIDS = [(fp8(c) + fp8(c + 1)) / 2 for c in range(127)]


def fp8g_reference(values: list[float]) -> bytes:
    """STORAGE.md's fp8g encoding, written independently of fp8g_store.cpp."""
    scale = f32((max(map(abs, values)) or 1.0) / 480)
    codes = bytearray()
    for v in values:
        c = bisect_left(MIDS, abs(v) / scale)
        codes.append(c | 0x80 if v < 0 and c else c)
    return bytes(codes) + bytes(G.align_up(len(codes), 64) - len(codes)) + struct.pack("<f", scale)


def write_source(path: Path) -> Path:
    rng = random.Random(7)
    tensors = []
    for name, ne, t in SOURCE:
        raw = T.values(rng, t, ne)
        if "zero" in name:
            raw = bytes(len(raw))
        tensors.append((name, ne, t, raw))
    (head, _), = G.shard_headers(T.KV, [[(n, ne, t, len(r)) for n, ne, t, r in tensors]])
    with path.open("wb") as f:
        f.write(head)
        for *_, raw in tensors:
            f.write(raw + G.padding(len(raw), 32))
    return path


def tensor(path: Path, name: str) -> bytes:
    g = G.GgufSet(path)
    t = g.by_name[name]
    return t["file"].raw(t, G.tensor_nbytes(t["ne"], t["type"]))


def source_values(src: Path, name: str) -> list[float]:
    t = G.GgufSet(src).by_name[name]
    raw = tensor(src, name)
    return [v for (v,) in struct.iter_unpack("<f", T.decode(raw, t["type"]))]


def direct(encoder: str, src: Path, name: str, fmt: str, tmp: Path) -> bytes:
    """The worker on the whole tensor as one piece: one store call."""
    g = G.GgufSet(src)
    t = g.by_name[name]
    size = int(subprocess.run([encoder, "size", fmt, *map(str, t["ne"])], check=True, capture_output=True,
                              text=True).stdout)
    out = tmp / f"direct-{fmt}-{name}"
    out.write_bytes(bytes(size))
    rows = 1
    for d in t["ne"][1:]:
        rows *= d
    subprocess.run([encoder, "encode", fmt, *map(str, t["ne"]), "--in",
                    f"{src}:{t['file'].data_offset + t['offset']}:{t['type']}", "--out", f"{out}:0",
                    "--chunk-rows", str(rows)], check=True, capture_output=True)
    return out.read_bytes()


def wrapper(tmp: Path, encoder: str, chunk: int) -> Path:
    """An encoder that runs the real worker with pieces of `chunk` rows (see wrap)."""
    p = tmp / f"wrap{chunk}"
    p.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).resolve()} --wrap {encoder} {chunk} \"$@\"\n")
    p.chmod(0o755)
    return p


def read_state(path: Path) -> dict:
    words = path.read_text().split()
    assert words[0] == "fp8g", words
    return {k: v for k, v in (w.split("=") for w in words[1:])}


def wrap(encoder: str, chunk: str, argv: list[str]) -> int:
    """With WRAP_STOP=FLAG, the first fp8g encode is stopped after its state
    counts 4 pieces: the pieces after them and the trailer are overwritten,
    the state set back, and the run fails as a killed worker would. With
    WRAP_SEEN=FILE, each fp8g encode first records the state it starts from."""
    if argv[:1] != ["encode"]:
        return subprocess.run([encoder, *argv]).returncode
    cmd = [encoder, *argv, "--chunk-rows", chunk]
    state = Path(argv[argv.index("--state") + 1])
    if argv[1] == "fp8g" and os.environ.get("WRAP_SEEN"):
        with open(os.environ["WRAP_SEEN"], "a") as f:
            f.write((state.read_text() if state.exists() else "none") + "\n")
    stop = os.environ.get("WRAP_STOP")
    if argv[1] != "fp8g" or not stop or Path(stop).exists():
        return subprocess.run(cmd).returncode
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode == 0, r.stderr
    s = read_state(state)
    done = 4
    assert int(s["done"]) > done, s
    out, off = argv[argv.index("--out") + 1].rsplit(":", 1)
    cols = int(argv[2])
    nbytes = int(s["elements"])
    nbytes = G.align_up(nbytes, 64) + 4
    start = done * int(chunk) * cols
    with open(out, "r+b") as f:
        f.seek(int(off) + start)
        f.write(b"\x5a" * (nbytes - start))
    state.write_text(f"fp8g elements={s['elements']} chunk_rows={s['chunk_rows']} max={s['max']} done={done}\n")
    Path(stop).touch()
    return 137


def run(args: list, want: int = 0, env=None):
    r = subprocess.run([sys.executable, str(CONVERT), *map(str, args)], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert r.returncode == want, (r.returncode, want, r.stdout, r.stderr)
    return r


def check_sources(src: Path, encoder: str, tmp: Path):
    out = tmp / "s" / "m.gguf"
    out.parent.mkdir()
    recipe = tmp / "s.recipe"
    recipe.write_text("blk\\.0\\.(a|b|c|zero_table)\\.weight fp8g\n.* copy\n")
    run(["--recipe", recipe, "--input", f"src={src}", "--out", out, "--encoder", wrapper(tmp, encoder, 2),
         "--check"])
    got = G.GgufSet(out)
    for name in ("blk.0.a.weight", "blk.0.b.weight", "blk.0.c.weight"):
        assert got.by_name[name]["type"] == G.FP8G
        want = fp8g_reference(source_values(src, name))
        assert tensor(out, name) == want == direct(encoder, src, name, "fp8g", tmp), name
    assert tensor(out, "token_embd.weight") == tensor(src, "token_embd.weight")
    report = (Path(str(out) + ".work") / "report.tsv").read_text()
    assert report.count("rel_rmse=") == 4, report
    # The all-zero table: every code 0, scale 1 / 480.
    zero = tensor(out, "blk.0.zero_table.weight")
    assert zero == bytes(len(zero) - 4) + struct.pack("<f", f32(1 / 480)), zero[-8:]


def check_fp8g(src: Path, encoder: str, tmp: Path):
    name = "per_layer_token_embd.weight"
    want = fp8g_reference(source_values(src, name))
    assert direct(encoder, src, name, "fp8g", tmp) == want
    recipe = tmp / "f.recipe"
    # In the output itself, pieces of 3 rows (37 rows: the last piece has 1).
    recipe.write_text("per_layer_token_embd\\.weight fp8g\n.* copy\n")
    ref = tmp / "f" / "m.gguf"
    ref.parent.mkdir()
    run(["--recipe", recipe, "--input", f"src={src}", "--out", ref, "--encoder", wrapper(tmp, encoder, CHUNK),
         "--check"])
    assert G.GgufSet(ref).by_name[name]["type"] == G.FP8G and tensor(ref, name) == want

    # A side file.
    recipe.write_text("per_layer_token_embd\\.weight fp8g file=ple\n.* copy\n")
    out = tmp / "side" / "m.gguf"
    out.parent.mkdir()
    run(["--recipe", recipe, "--input", f"src={src}", "--out", out, "--encoder", encoder])
    assert sorted(p.name for p in out.parent.iterdir() if p.is_file()) == ["m-ple.gguf", "m.gguf"]
    main, side = G.GgufSet(out), G.GgufSet(out.parent / "m-ple.gguf")
    assert name not in main.by_name and [t["name"] for t in side.tensors] == [name]
    kv = dict(G.kv_value(raw)[::2] for _, raw in main.kv)
    assert kv["toy.ple.table_file"] == "m-ple.gguf", kv
    assert [k for k, _ in side.kv] == ["general.architecture"]
    assert tensor(out.parent / "m-ple.gguf", name) == want
    for t in main.tensors:
        assert tensor(out, t["name"]) == tensor(src, t["name"])

    # Stopped after 4 of 13 pieces of pass 2, then resumed.
    out = tmp / "stop" / "m.gguf"
    out.parent.mkdir()
    recipe.write_text("per_layer_token_embd\\.weight fp8g\n.* copy\n")
    seen = tmp / "seen"
    env = {"WRAP_STOP": str(tmp / "stopped"), "WRAP_SEEN": str(seen)}
    args = ["--recipe", recipe, "--input", f"src={src}", "--out", out, "--encoder", wrapper(tmp, encoder, CHUNK)]
    r = run(args, want=1, env=env)
    assert "status 137" in r.stderr, r.stderr
    run(args, env=env)
    starts = seen.read_text().splitlines()
    assert starts[0] == "none" and starts[1].endswith(" done=4"), starts
    T.same_files(ref, out)

    # Stopped the same way with no tensor done yet, then the .part removed:
    # the new .part starts with no state, so no piece is left unwritten.
    alone = tmp / "alone.recipe"
    alone.write_text("per_layer_token_embd\\.weight fp8g\n.* drop\n")
    lone = tmp / "alone" / "m.gguf"
    lone.parent.mkdir()
    run(["--recipe", alone, "--input", f"src={src}", "--out", lone, "--encoder", encoder])
    assert tensor(lone, name) == want
    lost = tmp / "lost" / "m.gguf"
    lost.parent.mkdir()
    env = {"WRAP_STOP": str(tmp / "stopped-lost")}
    args = ["--recipe", alone, "--input", f"src={src}", "--out", lost, "--encoder", wrapper(tmp, encoder, CHUNK)]
    run(args, want=1, env=env)
    Path(str(lost) + ".part").unlink()
    run(args, env=env)
    T.same_files(lone, lost)

    # The worker itself: pieces its state counts are not written again.
    st = Path(str(out) + ".work") / "state" / name
    s = read_state(st)
    assert s["done"] == "13" and s["chunk_rows"] == str(CHUNK), s
    t = G.GgufSet(ref).by_name[name]
    probe = tmp / "probe"
    probe.write_bytes(b"\xee" * len(want))
    st.write_text(f"fp8g elements={s['elements']} chunk_rows={CHUNK} max={s['max']} done=5\n")
    s_t = G.GgufSet(src).by_name[name]
    subprocess.run([encoder, "encode", "fp8g", *map(str, t["ne"]), "--in",
                    f"{src}:{s_t['file'].data_offset + s_t['offset']}:{s_t['type']}", "--out", f"{probe}:0",
                    "--chunk-rows", str(CHUNK), "--state", str(st)], check=True, capture_output=True)
    skipped = 5 * CHUNK * 64
    got = probe.read_bytes()
    assert got[:skipped] == b"\xee" * skipped and got[skipped:] == want[skipped:]
    # Pieces of another size: pass 2 starts over with the recorded maximum.
    probe.write_bytes(b"\xee" * len(want))
    subprocess.run([encoder, "encode", "fp8g", *map(str, t["ne"]), "--in",
                    f"{src}:{s_t['file'].data_offset + s_t['offset']}:{s_t['type']}", "--out", f"{probe}:0",
                    "--chunk-rows", "4", "--state", str(st)], check=True, capture_output=True)
    assert probe.read_bytes() == want


def main() -> int:
    if sys.argv[1:2] == ["--wrap"]:
        return wrap(sys.argv[2], sys.argv[3], sys.argv[4:])
    encoder = os.environ.get("GUFO_CONVERT_ENCODER")
    if not encoder:
        print("skip: set GUFO_CONVERT_ENCODER to a gguf_encode built with fp8g")
        return 0
    encoder = str(Path(encoder).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = write_source(tmp / "src.gguf")
        check_sources(src, encoder, tmp)
        check_fp8g(src, encoder, tmp)
    print("PASS: fp8g (store bytes, piece boundaries, all-zero table, side file and link key,"
          " resume in pass 2, .part lost before the rerun)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
