#!/usr/bin/env python3
"""Writes a GGUF model from one or more input GGUFs as a recipe says: each
tensor is copied, dropped, or encoded by the gguf_encode worker.

    convert.py --recipe R --input src=model-00001-of-00008.gguf [--input base=...] \\
               --out OUT.gguf [--split-size 48G] [--work DIR] [--encoder gguf_encode] \\
               [--cache DIR] [--jobs N] [--threads T] [--plan] [--only REGEX] [--redo REGEX] [--check]

The first --input is the primary: its metadata and its tensors, in order,
define the output. The output is planned in full first, preallocated as
`.part` files and written in place; a tensor counts as done once its bytes are
synced and its marker is in the work directory. Rerunning the same command
resumes. See tools/convert/README.md.

Uses only the Python 3 standard library.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formats as F  # noqa: E402
import gguf as G  # noqa: E402
import recipe as R  # noqa: E402

PLAN_VERSION = 1
COPY_BATCH = 256 << 20  # copies smaller than this share one data sync
PIECE = 64 << 20
SAMPLE = 64 << 10
REPORT_COLUMNS = ["tensor", "action", "from", "type", "bytes", "shard", "offset", "how", "seconds", "check"]


class Refused(Exception):
    pass


def parse_size(text: str) -> int:
    m = re.fullmatch(r"(\d+)([KMGT]?)", text.strip().upper())
    if not m or int(m.group(1)) == 0:
        raise argparse.ArgumentTypeError(f"bad size {text!r} (e.g. 48G; K/M/G/T are powers of 1024)")
    return int(m.group(1)) << (10 * " KMGT".index(m.group(2) or " "))


def human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def pread_all(fd: int, n: int, pos: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        more = os.pread(fd, min(n - len(out), PIECE), pos + len(out))
        if not more:
            raise OSError(errno.EIO, f"short read at {pos + len(out)}")
        out += more
    return bytes(out)


def sha256(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


def file_identity(g: G.Gguf) -> dict:
    st = os.fstat(g.file.fileno())
    return {"path": str(g.path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def copy_range(src: int, src_pos: int, dst: int, dst_pos: int, n: int):
    """Copies `n` bytes between files at fixed offsets: copy_file_range where
    the kernel and file systems allow it (it may share extents), else read and
    write. The bytes are the same either way."""
    done = 0
    try:
        while done < n:
            k = os.copy_file_range(src, dst, min(n - done, 1 << 30), src_pos + done, dst_pos + done)
            if k == 0:
                raise OSError(errno.EIO, f"source ends {n - done} bytes early")
            done += k
        return
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM):
            raise
    while done < n:
        piece = pread_all(src, min(PIECE, n - done), src_pos + done)
        view = memoryview(piece)
        while view:
            k = os.pwrite(dst, view, dst_pos + done)
            view, done = view[k:], done + k


def write_atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fsync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Plan:
    """Everything a run writes, decided from the headers alone."""

    def __init__(self, args):
        self.actions = F.actions()
        self.inputs = {}
        for spec in args.input:
            name, eq, path = spec.partition("=")
            if not eq or not name or not path:
                raise Refused(f"--input {spec!r}: expected NAME=PATH")
            if name in self.inputs:
                raise Refused(f"--input {name} given twice")
            self.inputs[name] = G.GgufSet(Path(path), use_mmap=False)
        self.primary = next(iter(self.inputs))
        primary = self.inputs[self.primary]
        recipe_path = Path(args.recipe)
        self.recipe_text = recipe_path.read_text()
        where = str(recipe_path)
        rules = R.parse(self.recipe_text, self.actions, self.inputs, recipe_path.resolve().parent, where)
        chosen = R.resolve(rules, [t["name"] for t in primary.tensors], where)
        self.encoder = None
        if any(self.actions[r.action].worker for r in chosen.values()):
            if not args.encoder:
                raise Refused("the recipe encodes tensors: pass --encoder (the gguf_encode worker)")
            self.encoder = F.Encoder(args.encoder)

        self.entries, errors = [], []
        for t in primary.tensors:
            rule = chosen[t["name"]]
            action = self.actions[rule.action]
            src_name = rule.source or self.primary
            src = self.inputs[src_name].by_name.get(t["name"])
            label = f"{t['name']} ({where}:{rule.line} {rule.action})"
            if src is None:
                errors.append(f"{label}: not in input {src_name}")
                continue
            try:
                action.check(src, rule.options, self.encoder)
                outs = action.outputs(src, rule.options, self.encoder)
            except ValueError as e:
                errors.append(f"{label}: {e}")
                continue
            self.entries.append({"name": t["name"], "rule": rule, "action": action, "from": src_name,
                                 "input": self.inputs[src_name], "src": src, "primary": t,
                                 "options": action.identity(rule.options), "outs": outs})
        if errors:
            raise Refused("\n".join(errors))
        for name, action in self.actions.items():
            mine = [e for e in self.entries if e["rule"].action == name]
            if mine:
                try:
                    action.finish_outputs(mine)
                except ValueError as e:
                    raise Refused(f"{name}: {e}") from None
        names = [o["name"] for e in self.entries for o in e["outs"]]
        if len(set(names)) != len(names):
            raise Refused("the recipe writes some tensor names twice")

        kv = [raw for _, raw in primary.kv]
        uses = {}
        for e in self.entries:
            uses.setdefault(e["rule"].action, []).append((e["src"], e["rule"].options))
        for action_name, used in uses.items():
            for rec in self.actions[action_name].kv(used, dict(primary.kv)):
                key = G.kv_value(rec)[0]
                kv = [r for r in kv if G.kv_value(r)[0] != key] + [rec]

        # An output with "file": GROUP goes to the side file OUT-GROUP.gguf
        # instead; its "link" names the key ("{arch}" filled in) that tells
        # the main output the side file's name.
        shards, size, sides = [[]], 0, {}
        for e in self.entries:
            main = [o for o in e["outs"] if "file" not in o]
            for o in e["outs"]:
                if "file" in o:
                    sides.setdefault(o["file"], []).append(o)
            if not main:
                continue
            nbytes = sum(G.align_up(o["nbytes"], primary.alignment) for o in main)
            if args.split_size and shards[-1] and size + nbytes > args.split_size:
                shards.append([])
                size = 0
            shards[-1] += main
            size += nbytes
        stem = Path(args.out).name.removesuffix(".gguf")
        side_paths = [Path(args.out).with_name(f"{stem}-{group}.gguf") for group in sides]
        arch = [G.kv_value(r)[2] for r in kv if G.kv_value(r)[0] == "general.architecture"]
        links = {}
        for path, outs in zip(side_paths, sides.values()):
            for o in outs:
                if "link" in o:
                    if not arch:
                        raise Refused(f"{o['name']}: no general.architecture to name the link key by")
                    links.setdefault(o["link"].format(arch=arch[0]), set()).add(path.name)
        for key, names in links.items():
            if len(names) > 1:
                raise Refused(f"{key} would name several side files: {', '.join(sorted(names))}")
            kv = [r for r in kv if G.kv_value(r)[0] != key] + [G.kv_record(key, G.STRING, names.pop())]
        side_kv = [r for r in kv if G.kv_value(r)[0] in ("general.architecture", "general.alignment")]
        headers = G.shard_headers(kv, [[(o["name"], o["ne"], o["type"], o["nbytes"]) for o in s]
                                       for s in shards], primary.alignment)
        headers += [G.header(side_kv, [(o["name"], o["ne"], o["type"], o["nbytes"]) for o in outs],
                             primary.alignment) for outs in sides.values()]
        shards += list(sides.values())
        self.paths = G.shard_paths(Path(args.out), len(shards) - len(sides)) + side_paths
        self.headers, self.sizes = [], []
        for i, (outs, (head, offsets)) in enumerate(zip(shards, headers)):
            for o, off in zip(outs, offsets):
                o["shard"], o["offset"] = i, len(head) + off
            self.headers.append(head)
            self.sizes.append(len(head) + sum(G.align_up(o["nbytes"], primary.alignment) for o in outs))

        file_ids = {}
        for name, gset in self.inputs.items():
            ids = []
            for g in gset.shards:
                ident = file_identity(g)
                ident["header_sha256"] = sha256(pread_all(g.file.fileno(), g.data_offset, 0))
                file_ids[id(g)] = ident
                ids.append(ident)
            file_ids[name] = ids
        for e in self.entries:
            src = e["src"]
            e["identity"] = {
                "name": e["name"], "action": e["rule"].action, "from": e["from"], "options": e["options"],
                "source": {"file": file_ids[id(src["file"])]["path"], "type": src["type"], "ne": src["ne"],
                           "offset": src["offset"]},
                "outputs": [{k: o[k] for k in ("name", "type", "ne", "nbytes", "shard", "offset")} for o in e["outs"]]}
            e["hash"] = sha256(e["identity"])
            e["file_identity"] = {k: v for k, v in file_ids[id(src["file"])].items() if k != "header_sha256"}
        self.identity = {
            "version": PLAN_VERSION, "primary": self.primary,
            "inputs": {name: file_ids[name] for name in self.inputs},
            "encoder": self.encoder.build_id if self.encoder else None,
            "outputs": [{"path": str(p.resolve()), "size": n, "header_sha256": sha256(h)}
                        for p, n, h in zip(self.paths, self.sizes, self.headers)],
            "tensors": [e["identity"] for e in self.entries]}

    def cache_key(self, e) -> str:
        """Tensor name, source identity (file, tensor header slice and a sample
        of its bytes), format, options and encoder build."""
        src = e["src"]
        g = src["file"]
        nbytes = G.tensor_nbytes(src["ne"], src["type"]) or src["span"]
        pos = g.data_offset + src["offset"]
        sample = hashlib.sha256()
        for start in sorted({0, max(0, nbytes // 2 - SAMPLE // 2), max(0, nbytes - SAMPLE)}):
            sample.update(pread_all(g.file.fileno(), min(SAMPLE, nbytes - start), pos + start))
        return sha256({"name": e["name"], "file": e["file_identity"], "type": src["type"], "ne": src["ne"],
                       "offset": src["offset"], "sample": sample.hexdigest(), "format": e["rule"].action,
                       "options": e["options"], "encoder": self.encoder.build_id})


def diff(old: dict, new: dict) -> list[str]:
    lines = []
    for key in sorted(set(old) | set(new)):
        if key == "tensors" or old.get(key) == new.get(key):
            continue
        lines.append(f"  {key}: {json.dumps(old.get(key))} -> {json.dumps(new.get(key))}")
    a = {t["name"]: t for t in old.get("tensors", [])}
    b = {t["name"]: t for t in new.get("tensors", [])}
    changed = [n for n in b if a.get(n) != b[n]] + [n for n in a if n not in b]
    if [t["name"] for t in old.get("tensors", [])] != [t["name"] for t in new.get("tensors", [])]:
        lines.append("  tensor list or order changed")
    for n in changed[:10]:
        lines.append(f"  tensor {n}: {json.dumps(a.get(n))} -> {json.dumps(b.get(n))}")
    if len(changed) > 10:
        lines.append(f"  ... {len(changed) - 10} more tensors changed")
    return lines


class Work:
    """The work directory: plan.json, done markers, report.tsv, lock."""

    def __init__(self, path: Path):
        self.path = path
        self.done = path / "done"

    def stored_plan(self):
        p = self.path / "plan.json"
        return json.loads(p.read_text()) if p.exists() else None

    def marker(self, name: str) -> Path:
        return self.done / quote(name, safe="")

    def state(self, name: str) -> Path:
        """Where a worker that resumes part way keeps its progress."""
        return self.path / "state" / quote(name, safe="")

    def is_done(self, e) -> bool:
        p = self.marker(e["name"])
        return p.exists() and p.read_text().strip() == e["hash"]


class Cache:
    """Encoded tensors by cache key: KEY.bin holds an entry's output tensors
    back to back, KEY.json what made them."""

    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def lookup(self, key: str, nbytes: int) -> Path | None:
        p = self.path / f"{key}.bin"
        return p if p.exists() and p.stat().st_size == nbytes else None

    def store(self, key: str, sources: list, about: dict):
        tmp = self.path / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            pos = 0
            for src_fd, src_pos, n in sources:
                copy_range(src_fd, src_pos, fd, pos, n)
                pos += n
            os.fsync(fd)
        finally:
            os.close(fd)
        write_atomic(self.path / f"{key}.json", json.dumps(about, indent=1, sort_keys=True).encode())
        os.replace(tmp, self.path / f"{key}.bin")


def print_plan(plan: Plan, args, work: Work):
    stored = work.stored_plan()
    resumable = stored is not None and stored == plan.identity
    cache = Cache(Path(args.cache)) if args.cache and Path(args.cache).is_dir() else None
    rows = [("tensor", "rule", "action", "from", "src type", "out type", "shape", "bytes", "shard", "est. RAM", "state")]
    for e in plan.entries:
        o = e["outs"][0] if e["outs"] else None
        state = "done" if resumable and work.is_done(e) else "todo"
        if state == "todo" and cache and e["action"].worker:
            state = "cached" if cache.lookup(plan.cache_key(e), sum(x["nbytes"] for x in e["outs"])) else state
        if not e["outs"]:
            state = "-"
        ram = e["action"].ram_bytes(e["src"], e["rule"].options)
        rows.append((e["name"], str(e["rule"].line), e["rule"].action, e["from"], str(e["src"]["type"]),
                     str(o["type"]) if o else "-", "x".join(map(str, e["src"]["ne"])),
                     str(sum(x["nbytes"] for x in e["outs"])), str(o["shard"] + 1) if o else "-",
                     human(ram) if ram else "-", state))
        for side in e["outs"][1:]:
            rows.append(("  + " + side["name"], "", "", "", "", str(side["type"]), "x".join(map(str, side["ne"])),
                         "", str(side["shard"] + 1), "", ""))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    print()
    for i, (p, n) in enumerate(zip(plan.paths, plan.sizes)):
        count = sum(1 for e in plan.entries for o in e["outs"] if o["shard"] == i)
        print(f"shard {i + 1}: {p}  {count} tensors  {human(n)}")
    dropped = sum(1 for e in plan.entries if not e["outs"])
    total = sum(plan.sizes)
    have = sum(Path(str(p) + ".part").stat().st_size for p in plan.paths
               if resumable and Path(str(p) + ".part").exists())
    free = shutil.disk_usage(Path(args.out).resolve().parent).free
    print(f"total: {len(plan.entries)} input tensors ({dropped} dropped), {human(total)} in {len(plan.paths)} file(s)")
    print(f"free disk needed: {human(total - have)}, free now: {human(free)}"
          + ("" if free >= total - have else "  NOT ENOUGH"))
    if stored is not None and not resumable:
        print(f"note: {work.path} holds a different plan; a run would be refused:")
        print("\n".join(diff(stored, plan.identity)))


class Runner:
    def __init__(self, plan: Plan, args, work: Work):
        self.plan, self.args, self.work = plan, args, work
        self.cache = Cache(Path(args.cache)) if args.cache else None
        self.lock = threading.Lock()
        self.queue = []
        self.procs = set()
        self.reason = None  # why scheduling stopped
        self.errors = []
        self.signals = 0
        self.fds = []
        self.report = None

    # --- stopping -----------------------------------------------------------

    def on_signal(self, signum, frame):
        self.signals += 1
        if self.signals == 1:
            self.reason = self.reason or f"signal {signum}"
            print(f"\n{signal.Signals(signum).name}: finishing the running tensors; signal again to kill them",
                  file=sys.stderr, flush=True)
            return
        with self.lock:
            for p in self.procs:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        print("killed; rerun to resume", file=sys.stderr, flush=True)
        os._exit(128 + signum)

    def stopping(self) -> bool:
        drain = os.environ.get("JOB_DRAIN")
        if drain and self.reason is None and os.path.exists(drain):
            self.reason = "drain"
            print("JOB_DRAIN: finishing the running tensors", file=sys.stderr, flush=True)
        return self.reason is not None

    def fail(self, message: str):
        with self.lock:
            self.errors.append(message)
            self.reason = self.reason or "error"
        print(f"error: {message}", file=sys.stderr, flush=True)

    # --- bookkeeping ----------------------------------------------------------

    def finish(self, entries, how: str, seconds: float, check: str = ""):
        for e in entries:
            write_atomic(self.work.marker(e["name"]), (e["hash"] + "\n").encode())
        fsync_dir(self.work.done)
        with self.lock:
            for e in entries:
                for o in e["outs"]:
                    self.report.write("\t".join(map(str, [
                        o["name"], e["rule"].action, e["from"], o["type"], o["nbytes"], o["shard"] + 1, o["offset"],
                        how, f"{seconds:.3f}", check])) + "\n")
            self.report.flush()
            self.done_count += len(entries)
            print(f"[{self.done_count}/{self.todo_count}] {how} {', '.join(e['name'] for e in entries)}"
                  f" ({seconds:.1f} s)", flush=True)

    # --- jobs -------------------------------------------------------------------

    def write_data(self, outs) -> set:
        """Writes the outputs that carry their bytes in `data` (side tensors);
        returns the shards written, to be synced."""
        shards = set()
        for x in outs:
            if "data" not in x:
                continue
            view = memoryview(x["data"])
            pos = x["offset"]
            while view:
                k = os.pwrite(self.fds[x["shard"]], view, pos)
                view, pos = view[k:], pos + k
            shards.add(x["shard"])
        return shards

    def copy_job(self, entries):
        t0 = time.monotonic()
        shards = set()
        for e in entries:
            src, o = e["src"], e["outs"][0]
            g = src["file"]
            copy_range(g.file.fileno(), g.data_offset + src["offset"], self.fds[o["shard"]], o["offset"], o["nbytes"])
            shards.add(o["shard"])
            shards |= self.write_data(e["outs"][1:])
        for s in shards:
            os.fdatasync(self.fds[s])
        self.finish(entries, "copied", time.monotonic() - t0)

    def worker_job(self, e):
        t0 = time.monotonic()
        nbytes = sum(o["nbytes"] for o in e["outs"])
        key = self.plan.cache_key(e) if self.cache else None
        hit = self.cache.lookup(key, nbytes) if key and not e["redo"] else None
        if hit:
            fd = os.open(hit, os.O_RDONLY)
            try:
                pos = 0
                for o in e["outs"]:
                    copy_range(fd, pos, self.fds[o["shard"]], o["offset"], o["nbytes"])
                    pos += o["nbytes"]
            finally:
                os.close(fd)
            for s in {o["shard"] for o in e["outs"]}:
                os.fdatasync(self.fds[s])
            self.finish([e], "cached", time.monotonic() - t0)
            return
        src, o = e["src"], e["outs"][0]
        g = src["file"]
        cmd = [str(self.plan.encoder.path), "encode", e["rule"].action, *map(str, src["ne"]),
               "--in", f"{g.path.resolve()}:{g.data_offset + src['offset']}:{src['type']}",
               "--out", f"{self.part(o['shard']).resolve()}:{o['offset']}", "--threads", str(self.args.threads),
               "--state", str(self.work.state(e["name"]).resolve())]
        cmd += ["--check"] if self.args.check else []
        cmd += e["action"].worker_args(src, e["rule"].options)
        # A session of its own keeps a terminal's Ctrl-C from reaching the
        # worker: the first signal lets running tensors finish.
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, start_new_session=True)
        with self.lock:
            self.procs.add(p)
        try:
            out, _ = p.communicate()
        finally:
            with self.lock:
                self.procs.discard(p)
        if p.returncode != 0:
            raise RuntimeError(f"gguf_encode exited with status {p.returncode}: {' '.join(cmd)}")
        result = dict(w.split("=", 1) for w in (out.strip().splitlines() or [""])[-1].split()[1:] if "=" in w)
        if int(result.get("bytes", -1)) != o["nbytes"]:
            raise RuntimeError(f"gguf_encode wrote {result.get('bytes')} bytes, planned {o['nbytes']}")
        check = " ".join(f"{k}={v}" for k, v in result.items() if k not in ("bytes", "seconds"))
        for s in self.write_data(e["outs"]):
            os.fdatasync(self.fds[s])
        if self.cache:
            try:
                self.cache.store(key, [(self.fds[x["shard"]], x["offset"], x["nbytes"]) for x in e["outs"]],
                                 {"tensor": e["name"], "format": e["rule"].action, "options": e["options"],
                                  "encoder": self.plan.encoder.build_id, "source": e["identity"]["source"],
                                  "bytes": nbytes})
            except OSError as err:
                print(f"warning: {e['name']}: not cached: {err}", file=sys.stderr, flush=True)
        self.finish([e], "encoded", time.monotonic() - t0, check)

    def part(self, shard: int) -> Path:
        return Path(str(self.plan.paths[shard]) + ".part")

    def loop(self):
        while True:
            with self.lock:
                if self.stopping() or not self.queue:
                    return
                kind, item = self.queue.pop(0)
            try:
                (self.copy_job if kind == "copy" else self.worker_job)(item)
            except Exception as err:  # noqa: BLE001 - reported, then the run stops scheduling
                names = item if kind == "copy" else [item]
                self.fail(f"{', '.join(e['name'] for e in names)}: {err}")

    # --- the run ----------------------------------------------------------------

    def create_parts(self):
        # A worker's state describes pieces already in the old .part; with
        # a new .part it would skip pieces that are now zero.
        if (self.work.path / "state").exists():
            shutil.rmtree(self.work.path / "state")
        for i, (head, size) in enumerate(zip(self.plan.headers, self.plan.sizes)):
            fd = os.open(self.part(i), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.pwrite(fd, head, 0)
                try:
                    os.posix_fallocate(fd, 0, size)
                except OSError as err:
                    if err.errno not in (errno.EOPNOTSUPP, errno.EINVAL):
                        raise
                    os.ftruncate(fd, size)
                os.fsync(fd)
            finally:
                os.close(fd)
        fsync_dir(self.plan.paths[0].resolve().parent)

    def bad_part(self) -> str | None:
        for i, size in enumerate(self.plan.sizes):
            p = self.part(i)
            if not p.exists() or p.stat().st_size != size:
                return f"{p} is missing or not {size} bytes"
            with p.open("rb") as f:
                if f.read(len(self.plan.headers[i])) != self.plan.headers[i]:
                    return f"{p}: header differs from the plan"
        return None

    def prepare(self) -> bool:
        """Checks the work directory and output; creates both if new, and
        finishes the renames of a run stopped between them. False when the
        output is already complete."""
        plan, work = self.plan, self.work
        finals = [p.exists() for p in plan.paths]
        parts = [self.part(i).exists() for i in range(len(plan.paths))]
        stored = work.stored_plan()
        if stored is not None and stored != plan.identity:
            raise Refused(f"{work.path} holds a different plan (remove it, or use another --work, to start"
                          " over; --cache keeps unchanged encoded tensors):\n" + "\n".join(diff(stored, plan.identity)))
        if any(finals):
            if all(f or p for f, p in zip(finals, parts)) and stored is not None and all(
                    work.is_done(e) for e in plan.entries if e["outs"]):
                if self.args.redo:
                    raise Refused(f"{plan.paths[0]} is complete; --redo works on unfinished output only")
                for i in range(len(plan.paths)):
                    if not finals[i]:
                        fd = os.open(self.part(i), os.O_RDWR)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                        os.rename(self.part(i), plan.paths[i])
                fsync_dir(plan.paths[0].resolve().parent)
                return False
            raise Refused(f"{plan.paths[finals.index(True)]} already exists")
        if stored is None:
            if any(parts):
                raise Refused(f"{self.part(parts.index(True))} exists but {work.path} has no plan: pass the --work"
                              " directory of that run, or remove the .part files")
            work.path.mkdir(parents=True, exist_ok=True)
            if work.done.exists():
                shutil.rmtree(work.done)
            work.done.mkdir()
            (work.path / "report.tsv").unlink(missing_ok=True)
            (work.path / "recipe.txt").write_text(plan.recipe_text)
            # The plan goes first: a run killed while the .part files are
            # made then resumes by making them again.
            write_atomic(work.path / "plan.json", json.dumps(plan.identity, indent=1, sort_keys=True).encode())
            self.create_parts()
        elif bad := self.bad_part():
            if any(work.done.iterdir()):
                raise Refused(f"{bad}; remove {work.path} to start over")
            self.create_parts()
        return True

    def run(self) -> int:
        plan, args, work = self.plan, self.args, self.work
        # Installed first: a signal while the files are being prepared also
        # stops the run before any tensor starts.
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self.on_signal)
        work.path.mkdir(parents=True, exist_ok=True)
        lock = (work.path / "lock").open("w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"another run is using {work.path}") from None
        if not self.prepare():
            print(f"already complete: {', '.join(map(str, plan.paths))}")
            return 0
        (work.path / "state").mkdir(exist_ok=True)
        report = work.path / "report.tsv"
        new_report = not report.exists()
        self.report = report.open("a")
        if new_report:
            self.report.write("\t".join(REPORT_COLUMNS) + "\n")

        only = re.compile(args.only) if args.only else None
        redo = re.compile(args.redo) if args.redo else None
        for flag, rx in (("--only", only), ("--redo", redo)):
            if rx and not any(rx.fullmatch(e["name"]) for e in plan.entries):
                raise Refused(f"{flag} {rx.pattern!r} matches no tensor")
        pending = []
        for e in plan.entries:
            e["redo"] = bool(redo and redo.fullmatch(e["name"]))
            if e["redo"]:
                work.marker(e["name"]).unlink(missing_ok=True)
                work.state(e["name"]).unlink(missing_ok=True)
            if e["outs"] and not work.is_done(e) and (only is None or only.fullmatch(e["name"])):
                pending.append(e)
        fsync_dir(work.done)
        self.done_count, self.todo_count = 0, len(pending)

        jobs, batch, batch_bytes = [], [], 0
        for e in pending:
            if e["action"].worker:
                jobs.append((sum(o["nbytes"] for o in e["outs"]), ("worker", e)))
                continue
            n = sum(o["nbytes"] for o in e["outs"])
            if batch and batch_bytes + n > COPY_BATCH:
                jobs.append((batch_bytes, ("copy", batch)))
                batch, batch_bytes = [], 0
            batch.append(e)
            batch_bytes += n
        if batch:
            jobs.append((batch_bytes, ("copy", batch)))
        jobs.sort(key=lambda j: -j[0])  # largest first, so the tail is short
        self.queue = [j for _, j in jobs]

        self.fds = [os.open(self.part(i), os.O_RDWR) for i in range(len(plan.paths))]
        threads = [threading.Thread(target=self.loop, daemon=True) for _ in range(min(args.jobs, len(self.queue)))]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.2)
        self.report.close()

        remaining = sum(1 for e in plan.entries if e["outs"] and not work.is_done(e))
        if self.reason == "drain":
            Path(os.environ["JOB_DRAIN"]).unlink(missing_ok=True)
        if self.errors:
            print(f"failed: {len(self.errors)} errors, {remaining} tensors left; fix and rerun to resume",
                  file=sys.stderr)
            return 1
        if remaining and self.reason:
            print(f"{'drained' if self.reason == 'drain' else 'stopped'}: {remaining} tensors left;"
                  " rerun to resume", file=sys.stderr)
            return 0 if self.reason == "drain" else 128 + int(self.reason.split()[1])
        if remaining:
            print(f"--only done; {remaining} tensors left, output stays {self.part(0).name}"
                  + (" ..." if len(plan.paths) > 1 else ""))
            return 0
        for i, fd in enumerate(self.fds):
            os.fsync(fd)
            os.close(fd)
            os.rename(self.part(i), plan.paths[i])
        fsync_dir(plan.paths[0].resolve().parent)
        for p, n in zip(plan.paths, plan.sizes):
            print(f"wrote {p} ({human(n)})")
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True, help="recipe file (README.md: Recipes)")
    ap.add_argument("--input", action="append", required=True, metavar="NAME=PATH",
                    help="an input GGUF, any shard of a split set; the first is the primary")
    ap.add_argument("--out", required=True, help="output GGUF; split output adds -0000N-of-0000M")
    ap.add_argument("--split-size", type=parse_size, help="largest tensor data per output file (e.g. 48G)")
    ap.add_argument("--work", help="work directory (default: OUT.work)")
    ap.add_argument("--encoder", help="the gguf_encode worker, needed when the recipe encodes")
    ap.add_argument("--cache", help="encoded-tensor cache directory, shared between runs")
    ap.add_argument("--jobs", type=int, default=1, help="tensors converted at once (default 1)")
    ap.add_argument("--threads", type=int, help="threads per worker (default: CPUs / jobs)")
    ap.add_argument("--plan", action="store_true", help="print the plan and write nothing")
    ap.add_argument("--only", metavar="REGEX", help="convert only the matching tensors (a pilot)")
    ap.add_argument("--redo", metavar="REGEX", help="convert the matching tensors again")
    ap.add_argument("--check", action="store_true", help="decode each encoded tensor and compare it with its source")
    args = ap.parse_args(argv)
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    args.threads = args.threads or max(1, (os.cpu_count() or 1) // args.jobs)
    work = Work(Path(args.work) if args.work else Path(args.out + ".work"))
    try:
        plan = Plan(args)
        if args.plan:
            print_plan(plan, args, work)
            return 0
        return Runner(plan, args, work).run()
    except (Refused, R.RecipeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
