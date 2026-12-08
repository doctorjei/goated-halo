"""Checks of convert.py on synthetic GGUFs (a two-shard BF16/F16/F32/Q8_0
source and a one-file base): plan without writes, plan offsets, copy, drop,
`from`, split output, refusals, --jobs independence, interruption by
SIGTERM, a second signal, a killed worker and $JOB_DRAIN followed by a
rerun, --only, --redo and the encoded-tensor cache. Every interrupted or
partial run must end byte-identical to an uninterrupted one.

The `f32` format runs through a stand-in worker (this file with
--fake-worker) that speaks the gguf_encode protocol. With
GUFO_CONVERT_ENCODER=path/to/gguf_encode the real worker also runs and
must write the same bytes.

Run: python3 tools/convert/test_convert.py
"""
from __future__ import annotations

import errno
import os
import random
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
import gguf as G  # noqa: E402

CONVERT = HERE / "convert.py"
F32, F16, I32, Q8_0, BF16 = 0, 1, 26, 8, 30


# --- the stand-in worker -------------------------------------------------------

def decode(raw: bytes, ttype: int) -> bytes:
    if ttype == F32:
        return raw
    if ttype == F16:
        return b"".join(struct.pack("<f", v) for (v,) in struct.iter_unpack("<e", raw))
    if ttype == BF16:
        return b"".join(b"\0\0" + raw[i:i + 2] for i in range(0, len(raw), 2))
    if ttype == Q8_0:
        out = []
        for i in range(0, len(raw), 34):
            (d,) = struct.unpack_from("<e", raw, i)
            out += [struct.pack("<f", d * q) for q in struct.unpack_from("<32b", raw, i + 2)]
        return b"".join(out)
    raise ValueError(ttype)


def fake_worker(argv: list[str]) -> int:
    if argv == ["formats"]:
        print(f"source {F32},{F16},{Q8_0},{BF16}\nformat f32 0 -")
        return 0
    cmd, fmt = argv[0], argv[1]
    dims = []
    i = 2
    while i < len(argv) and argv[i].isdigit():
        dims.append(int(argv[i]))
        i += 1
    n = 4
    for d in dims:
        n *= d
    if cmd == "size":
        print(n)
        return 0
    rest = [a for a in argv[i:] if a != "--check"]
    opts = dict(zip(rest[::2], rest[1::2]))
    path, off, ttype = opts["--in"].rsplit(":", 2)
    out, out_off = opts["--out"].rsplit(":", 1)
    # The real worker refuses an output reached through a symlinked directory.
    assert os.path.realpath(out) == out, out
    if os.environ.get("FAKE_WORKER_PIDS"):
        (Path(os.environ["FAKE_WORKER_PIDS"]) / str(os.getpid())).touch()
    drain = os.environ.get("FAKE_WORKER_DRAIN")
    if drain and not Path(drain + ".sent").exists():
        Path(drain + ".sent").touch()
        Path(drain).touch()
    time.sleep(float(os.environ.get("FAKE_WORKER_SLEEP", "0")))
    nbytes = G.tensor_nbytes(dims, int(ttype))
    with open(path, "rb") as f:
        data = decode(os.pread(f.fileno(), nbytes, int(off)), int(ttype))
    assert len(data) == n
    fd = os.open(out, os.O_RDWR)
    die = os.environ.get("FAKE_WORKER_DIE")
    if die:
        counter, when = die.rsplit(":", 1)
        count = int(Path(counter).read_text() or 0) + 1 if Path(counter).exists() else 1
        Path(counter).write_text(str(count))
        if count == int(when):
            os.pwrite(fd, b"\xee" * (n // 2), int(out_off))
            os.kill(os.getpid(), signal.SIGKILL)
    os.pwrite(fd, data, int(out_off))
    os.fsync(fd)
    print(f"ok bytes={n} seconds=0.0" + (" rel_rmse=0 max_abs=0" if "--check" in argv else ""))
    return 0


# --- fixtures ----------------------------------------------------------------------

def values(rng, ttype: int, ne) -> bytes:
    n = 1
    for d in ne:
        n *= d
    if ttype == F32:
        return struct.pack(f"<{n}f", *(rng.uniform(-2, 2) for _ in range(n)))
    if ttype == F16:
        return struct.pack(f"<{n}e", *(rng.uniform(-2, 2) for _ in range(n)))
    if ttype == BF16:
        return b"".join(struct.pack("<f", rng.uniform(-2, 2))[2:] for _ in range(n))
    if ttype == Q8_0:
        return b"".join(struct.pack("<e", rng.uniform(0.001, 0.1)) + bytes(rng.randrange(256) for _ in range(32))
                        for _ in range(n // 32))
    if ttype == I32:
        return struct.pack(f"<{n}i", *(rng.randrange(-99, 99) for _ in range(n)))
    raise ValueError(ttype)


SOURCE = [("token_embd.weight", [64, 8], BF16), ("blk.0.attn_norm.weight", [64], F32),
          ("blk.0.attn_q.weight", [64, 4], F16), ("blk.0.ffn_up.weight", [64, 6], Q8_0),
          ("blk.1.attn_norm.weight", [32], F32), ("blk.1.attn_q.weight", [32, 3], F16),
          ("blk.1.ffn_up.weight", [32, 5], Q8_0), ("output_norm.weight", [64], F32),
          ("output.weight", [64, 10], BF16)]
BASE = [("token_embd.weight", [64, 8], Q8_0), ("blk.1.attn_q.weight", [32, 3], F32),
        ("output.weight", [64, 10], Q8_0)]
KV = [G.kv_record("general.architecture", G.STRING, "toy"), G.kv_record("toy.block_count", G.UINT32, 2),
      G.kv_record("tokenizer.ggml.tokens", G.ARRAY, (G.STRING, ["a", "b", "c"]))]


def write_set(path: Path, specs, shards: int, seed: int):
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(name, ne, t, values(rng, t, ne)) for name, ne, t in specs]
    per = (len(tensors) + shards - 1) // shards
    groups = [tensors[i:i + per] for i in range(0, len(tensors), per)]
    heads = G.shard_headers(KV, [[(n, ne, t, len(r)) for n, ne, t, r in g] for g in groups])
    for p, g, (head, _) in zip(G.shard_paths(path, len(groups)), groups, heads):
        with p.open("wb") as f:
            f.write(head)
            for *_, raw in g:
                f.write(raw + G.padding(len(raw), 32))
    return G.shard_paths(path, len(groups))[0]


class Env:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.src = write_set(tmp / "in" / "src.gguf", SOURCE, 2, 1)
        self.base = write_set(tmp / "in" / "base.gguf", BASE, 1, 2)
        self.fake = tmp / "fake_encode"
        self.fake.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).resolve()} --fake-worker \"$@\"\n")
        self.fake.chmod(0o755)
        self.n = 0

    def recipe(self, text: str) -> Path:
        self.n += 1
        p = self.tmp / f"r{self.n}.recipe"
        p.write_text(text)
        return p

    def args(self, recipe: Path, out: Path, *extra, encoder=None) -> list[str]:
        return ["--recipe", str(recipe), "--input", f"src={self.src}", "--input", f"base={self.base}",
                "--out", str(out), "--encoder", str(encoder or self.fake), *map(str, extra)]

    def run(self, recipe, out, *extra, env=None, encoder=None, want=0):
        r = subprocess.run([sys.executable, str(CONVERT), *self.args(recipe, out, *extra, encoder=encoder)],
                           capture_output=True, text=True, env={**os.environ, **(env or {})})
        assert r.returncode == want, (r.returncode, want, r.stdout, r.stderr)
        return r

    def start(self, recipe, out, *extra, env=None):
        return subprocess.Popen([sys.executable, str(CONVERT), *self.args(recipe, out, *extra)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                env={**os.environ, **(env or {})})


def wait_for(predicate, what: str, timeout: float = 30.0):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.02)


def markers(out: Path) -> int:
    d = Path(str(out) + ".work") / "done"
    return len(list(d.iterdir())) if d.exists() else 0


def files(out: Path) -> list[Path]:
    return sorted(p for p in out.parent.iterdir() if p.name.startswith(out.name[:-5]) and p.is_file())


def same_files(a: Path, b: Path):
    fa, fb = files(a), files(b)
    assert [p.name.replace(a.name[:-5], "") for p in fa] == [p.name.replace(b.name[:-5], "") for p in fb], (fa, fb)
    for x, y in zip(fa, fb):
        assert x.read_bytes() == y.read_bytes(), (x, y)


# --- checks ----------------------------------------------------------------------

def check_plan_writes_nothing(env: Env):
    recipe = env.recipe("blk\\.0\\..* f32\noutput\\.weight drop\n.* copy\n")
    out = env.tmp / "plan" / "m.gguf"
    out.parent.mkdir()
    r = env.run(recipe, out, "--plan", "--split-size", "1K")
    assert list(out.parent.iterdir()) == [], list(out.parent.iterdir())
    assert "blk.0.ffn_up.weight" in r.stdout and "shard 2:" in r.stdout and "free disk needed" in r.stdout
    assert "(1 dropped)" in r.stdout


def check_plan_offsets(env: Env):
    recipe = env.recipe("blk\\.0\\..* f32\ntoken_embd\\.weight copy from=base\noutput\\.weight drop\n.* copy\n")
    out = env.tmp / "offsets" / "m.gguf"
    out.parent.mkdir()
    args = C.argparse.Namespace(**{"recipe": str(recipe), "input": [f"src={env.src}", f"base={env.base}"],
                                   "out": str(out), "split_size": 1024, "encoder": str(env.fake)})
    plan = C.Plan(args)
    env.run(recipe, out, "--split-size", "1K")
    written = G.GgufSet(plan.paths[0])
    assert len(written.shards) == len(plan.paths) > 1
    src = G.GgufSet(env.src)
    base = G.GgufSet(env.base)
    for e in plan.entries:
        for o in e["outs"]:
            t = written.by_name[o["name"]]
            g = t["file"]
            assert g.path == plan.paths[o["shard"]] and g.data_offset + t["offset"] == o["offset"]
            assert (t["ne"], t["type"]) == (o["ne"], o["type"])
            got = g.raw(t, o["nbytes"])
            s = (base if e["from"] == "base" else src).by_name[e["name"]]
            want = s["file"].raw(s, G.tensor_nbytes(s["ne"], s["type"]))
            assert got == (decode(want, s["type"]) if e["rule"].action == "f32" else want), o["name"]
    assert "output.weight" not in written.by_name
    assert [k for k, _ in written.kv if not k.startswith("split.")] == [k for k, _ in src.kv
                                                                       if not k.startswith("split.")]
    assert [raw for k, raw in written.kv if k.startswith("tokenizer")] == [raw for k, raw in src.kv
                                                                          if k.startswith("tokenizer")]


def check_copy_identity(env: Env):
    out = env.tmp / "copy" / "m.gguf"
    out.parent.mkdir()
    env.run(env.recipe(".* copy\n"), out)
    src, got = G.GgufSet(env.src), G.GgufSet(out)
    assert len(got.shards) == 1 and [t["name"] for t in got.tensors] == [t["name"] for t in src.tensors]
    for t in src.tensors:
        n = G.tensor_nbytes(t["ne"], t["type"])
        assert got.by_name[t["name"]]["file"].raw(got.by_name[t["name"]], n) == t["file"].raw(t, n)
    # The fallback copy writes the same bytes as copy_file_range.
    a, b = env.tmp / "copy" / "a", env.tmp / "copy" / "b"
    a.write_bytes(bytes(range(256)) * 1000)
    b.write_bytes(b"\0" * 300000)
    real = os.copy_file_range

    def refuse(*_):
        raise OSError(errno.EXDEV, "cross-device")
    with a.open("rb") as fa, b.open("r+b") as fb:
        C.copy_range(fa.fileno(), 7, fb.fileno(), 100, 200000)
        first = b.read_bytes()
        b.write_bytes(b"\0" * 300000)
        C.os.copy_file_range = refuse
        try:
            C.copy_range(fa.fileno(), 7, fb.fileno(), 100, 200000)
        finally:
            C.os.copy_file_range = real
    assert b.read_bytes() == first and first[100:200100] == a.read_bytes()[7:200007]


def check_refusals(env: Env):
    d = env.tmp / "refuse"
    d.mkdir()
    out = d / "m.gguf"
    for recipe, want in [
        ("blk\\..* copy\n", "match no rule"),
        (".* copy\nnever copy\n", "rule matches no tensor"),
        (".* f32 seed=1\n", "f32 has no option 'seed'"),
        (".* q9\n", "unknown action"),
        ("blk\\.0\\.attn_norm\\.weight copy from=base\n.* copy\n", "not in input base"),
    ]:
        r = env.run(env.recipe(recipe), out, "--plan", want=2)
        assert want in r.stderr, (want, r.stderr)
    # A source type the worker cannot read.
    odd = write_set(d / "odd.gguf", [("ids", [32, 2], I32)], 1, 3)
    r = subprocess.run([sys.executable, str(CONVERT), "--recipe", str(env.recipe(".* f32\n")), "--input",
                        f"src={odd}", "--out", str(out), "--encoder", str(env.fake), "--plan"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "cannot read source type 26" in r.stderr, r.stderr
    r = subprocess.run([sys.executable, str(CONVERT), "--recipe", str(env.recipe(".* f32\n")), "--input",
                        f"src={env.src}", "--out", str(out), "--plan"], capture_output=True, text=True)
    assert r.returncode == 2 and "pass --encoder" in r.stderr, r.stderr
    assert not out.exists() and not Path(str(out) + ".work").exists()


F32_RECIPE = "token_embd\\.weight copy\n.*_norm\\.weight copy\n.* f32\n"


def check_jobs(env: Env, ref: Path):
    recipe = env.recipe(F32_RECIPE)
    env.run(recipe, ref, "--split-size", "2K", "--check")
    report = (Path(str(ref) + ".work") / "report.tsv").read_text().splitlines()
    assert report[0].split("\t") == C.REPORT_COLUMNS and len(report) == 1 + len(SOURCE)
    assert any("rel_rmse=0" in line for line in report)
    for jobs in (3,):
        out = env.tmp / f"jobs{jobs}" / "m.gguf"
        out.parent.mkdir()
        env.run(recipe, out, "--split-size", "2K", "--jobs", jobs)
        same_files(ref, out)
    # Rerunning a finished conversion does nothing.
    r = env.run(recipe, ref, "--split-size", "2K")
    assert "already complete" in r.stdout


def check_sigterm_resume(env: Env, ref: Path):
    out = env.tmp / "sigterm" / "m.gguf"
    out.parent.mkdir()
    recipe = env.recipe(F32_RECIPE)
    pids = out.parent / "pids"
    pids.mkdir()
    p = env.start(recipe, out, "--split-size", "2K", env={"FAKE_WORKER_SLEEP": "0.5", "FAKE_WORKER_PIDS": str(pids)})
    wait_for(lambda: len(list(pids.iterdir())) >= 2, "a second worker")
    before = markers(out)
    p.send_signal(signal.SIGTERM)
    _, err = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM, (p.returncode, err)
    # The running worker finished; nothing new started.
    assert "stopped" in err and markers(out) == before + 1 < len(SOURCE), (before, markers(out), err)
    assert len(list(pids.iterdir())) == 2
    assert not any(p.name.endswith(".gguf") for p in out.parent.iterdir()), list(out.parent.iterdir())
    # Changing host settings is allowed on resume.
    env.run(recipe, out, "--split-size", "2K", "--jobs", 2, "--threads", 3)
    same_files(ref, out)


def check_second_signal(env: Env, ref: Path):
    out = env.tmp / "kill" / "m.gguf"
    out.parent.mkdir()
    pids = env.tmp / "kill" / "pids"
    pids.mkdir()
    recipe = env.recipe(F32_RECIPE)
    p = env.start(recipe, out, "--split-size", "2K", env={"FAKE_WORKER_SLEEP": "30", "FAKE_WORKER_PIDS": str(pids)})
    wait_for(lambda: any(pids.iterdir()), "a worker")
    t0 = time.monotonic()
    p.send_signal(signal.SIGINT)
    time.sleep(0.2)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGINT and time.monotonic() - t0 < 10, p.returncode
    for pid in pids.iterdir():
        wait_for(lambda: not Path(f"/proc/{pid.name}").exists()
                 or "Z" in Path(f"/proc/{pid.name}/stat").read_text().split()[2], f"worker {pid.name} to die")
    env.run(recipe, out, "--split-size", "2K")
    same_files(ref, out)


def check_killed_worker(env: Env, ref: Path):
    out = env.tmp / "dead" / "m.gguf"
    out.parent.mkdir()
    recipe = env.recipe(F32_RECIPE)
    r = env.run(recipe, out, "--split-size", "2K", env={"FAKE_WORKER_DIE": f"{out.parent / 'count'}:2"}, want=1)
    assert "status -9" in r.stderr, r.stderr
    assert not any(p.name.endswith(".gguf") for p in out.parent.iterdir())
    env.run(recipe, out, "--split-size", "2K")
    same_files(ref, out)


def check_drain(env: Env, ref: Path):
    out = env.tmp / "drain" / "m.gguf"
    out.parent.mkdir()
    flag = out.parent / "drain-now"
    recipe = env.recipe(F32_RECIPE)
    r = env.run(recipe, out, "--split-size", "2K",
                env={"JOB_DRAIN": str(flag), "FAKE_WORKER_DRAIN": str(flag), "FAKE_WORKER_SLEEP": "0.2"})
    assert "drained" in r.stderr and not flag.exists(), r.stderr
    assert 1 <= markers(out) < len(SOURCE)
    assert not any(p.name.endswith(".gguf") for p in out.parent.iterdir())
    env.run(recipe, out, "--split-size", "2K", env={"JOB_DRAIN": str(flag)})
    same_files(ref, out)


def check_only_redo_and_changes(env: Env, ref: Path):
    out = env.tmp / "only" / "m.gguf"
    out.parent.mkdir()
    recipe = env.recipe(F32_RECIPE)
    r = env.run(recipe, out, "--split-size", "2K", "--only", "blk\\.0\\..*")
    assert "--only done" in r.stdout and markers(out) == 3
    assert not any(p.name.endswith(".gguf") for p in out.parent.iterdir())
    env.run(recipe, out, "--only", "nothing", want=2)
    # A changed recipe, split or input is refused, with the difference shown.
    r = env.run(env.recipe(F32_RECIPE.replace(".* f32", "output\\.weight copy\n.* f32")), out, "--split-size", "2K",
                want=2)
    assert "different plan" in r.stderr and "output.weight" in r.stderr, r.stderr
    r = env.run(recipe, out, "--split-size", "1K", want=2)
    assert "different plan" in r.stderr
    st = env.base.stat()
    os.utime(env.base, ns=(1, 1))
    r = env.run(recipe, out, "--split-size", "2K", want=2)
    assert "inputs" in r.stderr, r.stderr
    os.utime(env.base, ns=(st.st_atime_ns, st.st_mtime_ns))
    work = Path(str(out) + ".work")
    # --redo converts the matching tensors again; the rest resumes.
    env.run(recipe, out, "--split-size", "2K", "--redo", "blk\\.0\\.attn_q\\.weight")
    report = (work / "report.tsv").read_text()
    assert report.count("blk.0.attn_q.weight\t") == 2 and report.count("blk.1.attn_q.weight\t") == 1
    same_files(ref, out)
    r = env.run(recipe, out, "--split-size", "2K", "--redo", ".*", want=2)
    assert "is complete" in r.stderr, r.stderr


def check_crash_states(env: Env, ref: Path):
    recipe = env.recipe(F32_RECIPE)
    # Killed after plan.json was written but before the .part files were made.
    out = env.tmp / "crash-prepare" / "m.gguf"
    out.parent.mkdir()
    env.run(recipe, out, "--split-size", "2K", "--only", "blk\\.0\\.attn_q\\.weight")
    for m in (Path(str(out) + ".work") / "done").iterdir():
        m.unlink()
    parts = sorted(out.parent.glob("*.part"))
    parts[0].unlink()
    os.truncate(parts[-1], 10)
    env.run(recipe, out, "--split-size", "2K")
    same_files(ref, out)
    # Killed between the final renames of a split output.
    last = files(out)[-1]
    last.rename(str(last) + ".part")
    r = env.run(recipe, out, "--split-size", "2K")
    assert "already complete" in r.stdout, r.stdout
    same_files(ref, out)
    # Output directory reached through a symlink.
    (env.tmp / "real-dir").mkdir()
    (env.tmp / "link-dir").symlink_to("real-dir")
    out = env.tmp / "link-dir" / "m.gguf"
    env.run(recipe, out, "--split-size", "2K")
    same_files(ref, out)


def check_cache(env: Env, ref: Path):
    cache = env.tmp / "cache"
    recipe = env.recipe(F32_RECIPE)
    a = env.tmp / "cache-a" / "m.gguf"
    a.parent.mkdir()
    env.run(recipe, a, "--split-size", "2K", "--cache", cache)
    same_files(ref, a)
    assert len(list(cache.glob("*.bin"))) == 5 and len(list(cache.glob("*.json"))) == 5
    # A recipe variant: one tensor copied instead, other tensors from the cache.
    b = env.tmp / "cache-b" / "m.gguf"
    b.parent.mkdir()
    variant = env.recipe("output\\.weight copy\n" + F32_RECIPE)
    r = env.run(variant, b, "--split-size", "2K", "--cache", cache, "--plan")
    assert r.stdout.count(" cached") == 4, r.stdout
    env.run(variant, b, "--split-size", "2K", "--cache", cache)
    report = (Path(str(b) + ".work") / "report.tsv").read_text()
    assert report.count("\tcached\t") == 4 and report.count("\tencoded\t") == 0, report
    c = env.tmp / "cache-c" / "m.gguf"
    c.parent.mkdir()
    env.run(variant, c, "--split-size", "2K")
    same_files(b, c)
    # A changed source misses; a changed encoder build misses everywhere.
    os.utime(env.src, ns=(1, 2))
    r = env.run(recipe, env.tmp / "cache-d.gguf", "--cache", cache, "--plan")
    assert r.stdout.count(" cached") == 3, r.stdout  # the tensors in the untouched second shard
    env.fake.write_text(env.fake.read_text() + "\n")
    r = env.run(recipe, env.tmp / "cache-d.gguf", "--cache", cache, "--plan")
    assert r.stdout.count(" cached") == 0, r.stdout


def check_real_worker(env: Env, ref: Path):
    encoder = os.environ.get("GUFO_CONVERT_ENCODER")
    if not encoder:
        print("note: GUFO_CONVERT_ENCODER unset; the real worker was not compared")
        return
    out = env.tmp / "real" / "m.gguf"
    out.parent.mkdir()
    r = env.run(env.recipe(F32_RECIPE), out, "--split-size", "2K", "--check", encoder=encoder)
    assert "rel_rmse=0 max_abs=0" in (Path(str(out) + ".work") / "report.tsv").read_text(), r.stdout
    same_files(ref, out)
    print(f"real worker {encoder}: same bytes as the stand-in")


def main() -> int:
    if sys.argv[1:2] == ["--fake-worker"]:
        return fake_worker(sys.argv[2:])
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(Path(tmp))
        ref = env.tmp / "ref" / "m.gguf"
        ref.parent.mkdir()
        check_plan_writes_nothing(env)
        check_plan_offsets(env)
        check_copy_identity(env)
        check_refusals(env)
        check_jobs(env, ref)
        check_real_worker(env, ref)
        check_sigterm_resume(env, ref)
        check_second_signal(env, ref)
        check_killed_worker(env, ref)
        check_drain(env, ref)
        check_only_redo_and_changes(env, ref)
        check_crash_states(env, ref)
        check_cache(env, ref)
    print("PASS: convert.py (plan, offsets, copy/drop/from, splits, refusals, jobs, signals, killed worker,"
          " JOB_DRAIN, --only, --redo, crash states, cache)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
