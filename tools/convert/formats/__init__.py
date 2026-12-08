"""Recipe actions: `copy`, `drop`, and the formats found in this directory.

A format module defines `FORMAT`, an `Action` (usually a `WorkerFormat`). It
declares its recipe options and may refuse a tensor in `check`; `outputs`
lists the tensors it writes in place of its input tensor (its own first, then
any side tensors), `finish_outputs` may add side tensors that depend on
several input tensors, `kv` adds metadata markers when the format is used,
and `worker_args` passes a tensor's options to the gguf_encode worker.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf as G  # noqa: E402


class Option:
    """One KEY=VALUE recipe option: `kind` is int, float, str, bool or Path."""

    def __init__(self, kind, help: str = ""):
        self.kind, self.help = kind, help

    def parse(self, value: str, base: Path):
        if self.kind is bool:
            if value not in ("yes", "no"):
                raise ValueError("expected yes or no")
            return value == "yes"
        if self.kind is Path:
            return str((base / value).resolve())
        return self.kind(value)

    def identity(self, value):
        """The value as the plan and the cache key record it: a path also by
        its size and modification time, so a changed file is noticed."""
        if self.kind is Path:
            st = os.stat(value)
            return [value, st.st_size, st.st_mtime_ns]
        return value


class Action:
    name = ""
    options: dict[str, Option] = {}
    worker = False  # encoded by gguf_encode

    def check_options(self, options: dict):
        """Refuses option combinations; per-tensor checks go in `check`."""

    def check(self, tensor, options: dict, encoder):
        """Raises ValueError when the action cannot handle `tensor`."""

    def outputs(self, tensor, options: dict, encoder) -> list[dict]:
        """Tensors written for `tensor`: dicts of name, ne, type, nbytes; with
        "file": GROUP a tensor goes to a side file (see convert.py's Plan)."""
        return []

    def finish_outputs(self, entries: list[dict]):
        """Sees every plan entry of this action, in output order, once their
        `outs` are known; may append side tensors to an entry's `outs`, with
        their bytes in `data` (written by the orchestrator once the entry's
        own tensor is), or refuse the set with ValueError. An entry holds
        `name`, `rule`, `from` (the input's name), `input` (that GgufSet),
        `src` (its tensor), `primary` (the primary input's tensor) and `outs`."""

    def kv(self, uses: list, metadata: dict) -> list[bytes]:
        """Metadata records for the output; `uses` holds (tensor, options) and
        `metadata` the primary input's raw records by key."""
        return []

    def worker_keys(self, options: dict) -> set:
        """The worker options `worker_args` passes."""
        return set(options)

    def worker_args(self, tensor, options: dict) -> list[str]:
        return [f"{k}={v}" for k, v in sorted(options.items())]

    def ram_bytes(self, tensor, options: dict) -> int:
        """Estimated peak memory of one job, for --plan."""
        return 0

    def identity(self, options: dict) -> dict:
        return {k: self.options[k].identity(v) for k, v in sorted(options.items())}


class Copy(Action):
    name = "copy"

    def check(self, tensor, options, encoder):
        if G.tensor_nbytes(tensor["ne"], tensor["type"]) is None:
            raise ValueError(f"cannot size type {tensor['type']} with shape {tensor['ne']}")

    def outputs(self, tensor, options, encoder):
        return [{"name": tensor["name"], "ne": list(tensor["ne"]), "type": tensor["type"],
                 "nbytes": G.tensor_nbytes(tensor["ne"], tensor["type"])}]


class Drop(Action):
    name = "drop"


class Encoder:
    """The gguf_encode worker: its formats, source types, sizes and build id."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        try:
            out = subprocess.run([str(self.path), "formats"], check=True, capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError) as e:
            raise ValueError(f"{self.path}: cannot list formats: {e}") from None
        self.types, self.keys, self.sources = {}, {}, set()
        for line in out.splitlines():
            words = line.split()
            if words and words[0] == "source":
                self.sources = {int(t) for t in words[1].split(",") if t}
            elif words and words[0] == "format":
                self.types[words[1]] = int(words[2])
                self.keys[words[1]] = set(words[3].split(",")) - {"-"}
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        self.build_id = h.hexdigest()
        self._sizes = {}

    def size(self, fmt: str, ne) -> int:
        key = (fmt, tuple(ne))
        if key not in self._sizes:
            r = subprocess.run([str(self.path), "size", fmt, *map(str, ne)], capture_output=True, text=True)
            if r.returncode != 0:
                raise ValueError(r.stderr.strip() or f"{fmt} refuses shape {list(ne)}")
            self._sizes[key] = int(r.stdout.split()[0])
        return self._sizes[key]


class WorkerFormat(Action):
    """A format gguf_encode writes: one output tensor of the encoder's type and
    size, replacing the input tensor under the same name."""

    worker = True

    def check(self, tensor, options, encoder):
        if self.name not in encoder.types:
            raise ValueError(f"{encoder.path} was built without format {self.name}")
        if tensor["type"] not in encoder.sources:
            raise ValueError(f"{self.name} cannot read source type {tensor['type']}")
        missing = self.worker_keys(options) - encoder.keys[self.name]
        if missing:
            raise ValueError(f"{encoder.path} does not take {self.name} options {sorted(missing)}")

    def outputs(self, tensor, options, encoder):
        return [{"name": tensor["name"], "ne": list(tensor["ne"]), "type": encoder.types[self.name],
                 "nbytes": encoder.size(self.name, tensor["ne"])}]


def actions() -> dict[str, Action]:
    found = {"copy": Copy(), "drop": Drop()}
    for module in pkgutil.iter_modules([str(Path(__file__).resolve().parent)]):
        fmt = importlib.import_module(f"{__name__}.{module.name}").FORMAT
        if fmt.name in found:
            raise ValueError(f"format {fmt.name} defined twice")
        found[fmt.name] = fmt
    return found
