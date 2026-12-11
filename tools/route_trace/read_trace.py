#!/usr/bin/env python3
"""Reads a qwen4exp routing trace (GUFO_ROUTE_TRACE) and exports routed ids.

The format is src/families/qwen/qwen4exp_engine/route_trace.hpp's: a 48-byte
little-endian header per record, then int32 ids[n][k] and float32
weights[n][k]; version 2 records add, by payload bit, float32 norms[n][k]
(each chosen expert's output L2 norm before its router weight) and float32
shared_norm[n] and shared_logit[n] (the shared expert's output norm before
its gate, and the gate's pre-sigmoid logit). Version 1 files still read.
Request markers (path "request") carry no payload.

    python3 read_trace.py TRACE                       # summary by path
    python3 read_trace.py TRACE --npz out.npz         # decode rows, [T, L, k]
    python3 read_trace.py TRACE --npz out.npz --paths decode,verify,prefill

The npz holds ids [T, L, k] int32, w [T, L, k] float32 and, when the trace
has norms, ynorm [T, L, k] float32 aligned with ids (the layout of
moe-expert-sets' routing files: contribution = w * ynorm), shared_norm and
shared_logit [T, L] float32 (NaN where a record had none). It also holds
pos [T] (absolute cache position) and path [T] (the path code of each row's
record). A row is a cache position
of one session: when a position is computed more than once (rejected drafts
re-verified after a rollback, a re-run prompt), the latest record wins, which
is the committed token's routing. A request that restarts the positions (a
reset, or a shorter restored prefix) starts a new segment, seg [T]: segments
never merge and follow each other in file order. Only positions that every
exported layer covers are kept. Plain Python; numpy is needed only for --npz.
"""

import argparse
import struct
import sys
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field

MAGIC = 0x31545247
VERSION = 2
VERSIONS = (1, 2)
PAYLOAD = {"norms": 1 << 0, "shared": 1 << 1}
NAN = float("nan")
HEADER = struct.Struct("<IHBBiiiIqQQ")
assert HEADER.size == 48

PATHS = ("prefill", "decode", "verify", "draft", "request")
PATH_CODE = {name: code for code, name in enumerate(PATHS)}
FLAGS = {
    "last_only": 1 << 0,
    "kv_only": 1 << 1,
    "wide": 1 << 2,
    "batched": 1 << 3,
    "reset": 1 << 4,
    "pad_first": 1 << 5,
}


@dataclass
class Record:
    path: str
    flags: int
    layer: int
    n: int
    k: int
    pos: int
    pass_id: int
    session: int
    ids: array = field(default_factory=lambda: array("i"))
    w: array = field(default_factory=lambda: array("f"))
    index: int = 0  # order in the file
    # Version 2 payload (empty when the record has none): norms [n][k],
    # shared_norm [n], shared_logit [n].
    ynorm: array = field(default_factory=lambda: array("f"))
    shared_norm: array = field(default_factory=lambda: array("f"))
    shared_logit: array = field(default_factory=lambda: array("f"))

    def row(self, r):
        """Expert ids of row r (a tuple of k ints)."""
        return tuple(self.ids[r * self.k:(r + 1) * self.k])

    def weights(self, r):
        return tuple(self.w[r * self.k:(r + 1) * self.k])

    def norms(self, r):
        """Output norms of row r's experts (k floats; NaN when not traced)."""
        if not self.ynorm:
            return (NAN,) * self.k
        return tuple(self.ynorm[r * self.k:(r + 1) * self.k])

    def shared(self, r):
        """(shared expert output norm, gate logit) of row r (NaN if absent)."""
        if not self.shared_norm:
            return (NAN, NAN)
        return (self.shared_norm[r], self.shared_logit[r])

    def has(self, flag):
        return bool(self.flags & FLAGS[flag])


def _floats(data, at, count):
    a = array("f")
    a.frombytes(data[at:at + 4 * count])
    if sys.byteorder != "little":
        a.byteswap()
    return a


def read(path):
    """All records of a trace file, in file order."""
    out = []
    with open(path, "rb") as f:
        data = f.read()
    at = 0
    while at < len(data):
        if len(data) - at < HEADER.size:
            raise ValueError(f"truncated header at byte {at}")
        magic, version, code, flags, layer, n, k, payload, pos, pass_id, session = \
            HEADER.unpack_from(data, at)
        if magic != MAGIC or version not in VERSIONS:
            raise ValueError(f"bad magic/version at byte {at}: {magic:#x} v{version}")
        if code >= len(PATHS):
            raise ValueError(f"unknown path code {code} at byte {at}")
        if version == 1:
            payload = 0  # reserved, always 0
        at += HEADER.size
        count = n * k if code != PATH_CODE["request"] else 0
        ids, w = array("i"), array("f")
        ynorm, shared_norm, shared_logit = array("f"), array("f"), array("f")
        if count:
            size = 8 * count
            if payload & PAYLOAD["norms"]:
                size += 4 * count
            if payload & PAYLOAD["shared"]:
                size += 8 * n
            if at + size > len(data):
                raise ValueError(f"truncated payload at byte {at}")
            ids.frombytes(data[at:at + 4 * count])
            if sys.byteorder != "little":
                ids.byteswap()
            w = _floats(data, at + 4 * count, count)
            at += 8 * count
            if payload & PAYLOAD["norms"]:
                ynorm = _floats(data, at, count)
                at += 4 * count
            if payload & PAYLOAD["shared"]:
                shared_norm = _floats(data, at, n)
                shared_logit = _floats(data, at + 4 * n, n)
                at += 8 * n
        out.append(Record(PATHS[code], flags, layer, n, k, pos, pass_id, session, ids, w,
                          len(out), ynorm, shared_norm, shared_logit))
    return out


def write(path, records, version=VERSION):
    """Writes records (for tests and synthetic traces); version 1 drops the
    norms."""
    def put(f, values, kind):
        a = array(kind, values)
        if sys.byteorder != "little":
            a.byteswap()
        f.write(a.tobytes())

    with open(path, "ab") as f:
        for r in records:
            code = PATH_CODE[r.path]
            routed = code != PATH_CODE["request"]
            payload = 0
            if version >= 2 and routed:
                payload = ((PAYLOAD["norms"] if r.ynorm else 0)
                           | (PAYLOAD["shared"] if r.shared_norm else 0))
            f.write(HEADER.pack(MAGIC, version, code, r.flags, r.layer, r.n, r.k, payload,
                                r.pos, r.pass_id, r.session))
            if routed:
                put(f, r.ids, "i")
                put(f, r.w, "f")
                if payload & PAYLOAD["norms"]:
                    put(f, r.ynorm, "f")
                if payload & PAYLOAD["shared"]:
                    put(f, r.shared_norm, "f")
                    put(f, r.shared_logit, "f")


def by_path(records):
    """{path: [records]}, routing records only (markers under "request")."""
    out = defaultdict(list)
    for r in records:
        out[r.path].append(r)
    return dict(out)


def segments(records):
    """The segment of each record: (session, n), where n counts the session's
    restarts. A request marker starts a new segment when the session reset or
    its first computed position lies before the previous request's prompt end
    (the cache positions restart, so rows of the two must not merge)."""
    epoch, prompt_end, out = {}, {}, []
    for r in records:
        if r.path == "request":
            if r.session in prompt_end and (r.has("reset") or r.pos < prompt_end[r.session]):
                epoch[r.session] = epoch.get(r.session, 0) + 1
            prompt_end[r.session] = r.n
        out.append((r.session, epoch.get(r.session, 0)))
    return out


def positions(records, paths, session=None, layers=None):
    """{(session, segment): {layer: {pos: (ids, weights, path, norms,
    (shared norm, shared logit))}}}, latest record winning within a segment
    (see segments())."""
    out = defaultdict(lambda: defaultdict(dict))
    for r, seg in zip(records, segments(records)):
        if r.path not in paths or r.pos < 0:
            continue
        if session is not None and r.session != session:
            continue
        if layers is not None and r.layer not in layers:
            continue
        for i in range(r.n):
            if i == 0 and r.has("pad_first"):
                continue  # a padding copy of the next row
            out[seg][r.layer][r.pos + i] = (r.row(i), r.weights(i), r.path, r.norms(i),
                                             r.shared(i))
    return out


def summary(records):
    lines = []
    paths = by_path(records)
    for name in PATHS:
        rs = paths.get(name, [])
        if not rs:
            continue
        if name == "request":
            lines.append(f"request markers: {len(rs)} "
                         f"(prompt tokens {sum(r.n for r in rs)}, "
                         f"resets {sum(r.has('reset') for r in rs)})")
            continue
        layers = sorted({r.layer for r in rs})
        passes = len({(r.session, r.pass_id) for r in rs})
        rows = sum(r.n for r in rs)
        k = sorted({r.k for r in rs})
        flags = Counter(f for r in rs for f in FLAGS if r.has(f))
        normed = sum(1 for r in rs if r.ynorm)
        lines.append(f"{name}: {len(rs)} records, {passes} passes, {rows} layer-rows, k {k}, "
                     f"layers {layers[0]}..{layers[-1]} ({len(layers)})"
                     + (f", flags {dict(flags)}" if flags else "")
                     + f", with norms {normed}")
    sessions = {r.session for r in records}
    lines.append(f"sessions: {len(sessions)}")
    return "\n".join(lines)


def export(records, paths, session=None):
    """Rows of one session as a dict of lists: ids [T][L][k], w, ynorm,
    shared [T][L] of (norm, logit), pos [T], path [T], seg [T], plus layers
    and session. Segments (requests that restarted the cache positions)
    follow each other in file order, each by position."""
    table = positions(records, paths, session)
    if not table:
        raise ValueError(f"no rows on paths {sorted(paths)}")
    if session is None:
        rows = Counter()
        for (s, _), per_layer in table.items():
            rows[s] += sum(len(v) for v in per_layer.values())
        session = max(rows, key=rows.get)
    segs = sorted(seg for seg in table if seg[0] == session)
    layers = sorted({l for seg in segs for l in table[seg]})
    out = {name: [] for name in ("ids", "w", "ynorm", "shared", "pos", "path", "seg")}
    for seg in segs:
        per_layer = table[seg]
        if any(l not in per_layer for l in layers):
            continue
        for p in sorted(set.intersection(*(set(per_layer[l]) for l in layers))):
            cells = [per_layer[l][p] for l in layers]
            out["ids"].append([c[0] for c in cells])
            out["w"].append([c[1] for c in cells])
            out["ynorm"].append([c[3] for c in cells])
            out["shared"].append([c[4] for c in cells])
            out["pos"].append(p)
            out["path"].append(PATH_CODE[cells[0][2]])
            out["seg"].append(seg[1])
    out["layers"], out["session"] = layers, session
    return out


def save_npz(out, records, paths, session=None):
    import numpy as np

    e = export(records, paths, session)
    arrays = dict(ids=np.asarray(e["ids"], np.int32), w=np.asarray(e["w"], np.float32),
                  pos=np.asarray(e["pos"], np.int64), path=np.asarray(e["path"], np.uint8),
                  seg=np.asarray(e["seg"], np.int32), layers=np.asarray(e["layers"], np.int32))
    if any(r.ynorm for r in records if r.path in paths):
        arrays["ynorm"] = np.asarray(e["ynorm"], np.float32)
        shared = np.asarray(e["shared"], np.float32).reshape(len(e["pos"]), len(e["layers"]), 2)
        arrays["shared_norm"] = shared[..., 0]
        arrays["shared_logit"] = shared[..., 1]
    np.savez_compressed(out, **arrays)
    return len(e["pos"]), len(e["layers"]), e["session"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--npz", help="write ids/w (and ynorm) [T, L, k] for the chosen paths")
    ap.add_argument("--paths", default="decode,verify",
                    help="paths exported to --npz (default decode,verify: generated rows)")
    ap.add_argument("--session", type=lambda s: int(s, 0),
                    help="session tag (default: the one with most rows)")
    args = ap.parse_args()
    records = read(args.trace)
    print(summary(records))
    if args.npz:
        paths = set(args.paths.split(","))
        unknown = paths - set(PATHS)
        if unknown:
            ap.error(f"unknown paths {sorted(unknown)}")
        t, layers, session = save_npz(args.npz, records, paths, args.session)
        print(f"wrote {args.npz}: {t} rows x {layers} layers (session {session:#x})")


if __name__ == "__main__":
    main()
