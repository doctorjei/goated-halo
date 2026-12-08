"""`ht4patch`: takes a tensor already encoded as HT4 (src/runtime/quant/ht4_store.hpp)
from a patch input, such as tools/ht4/quantize.py writes, in place of the
primary input's tensor of the same name and shape. Needs `from=PATCH`.

The HT4 bytes are copied unchanged. After each tensor `X.weight` come its
F16 rotation vectors `X_rot.su` (cols) and `X_rot.sv` (rows), copied from
the patch, and the output gets `<arch>.dense.rotation = hadamard128`, as
Gufo's qwen4exp loader reads them. The patch must carry a
`*.dense.rotation = hadamard128` key.
"""
from __future__ import annotations

from . import G, Copy

F16 = 1
ROTATION = "hadamard128"


def rotation_base(name: str) -> str:
    """`X` of `X.weight`; other names stay whole (as the loader does)."""
    return name.removesuffix(".weight")


class Ht4Patch(Copy):
    name = "ht4patch"

    def check(self, tensor, options, encoder):
        if tensor["type"] != G.HT4:
            raise ValueError(f"is type {tensor['type']} in the patch, not HT4 ({G.HT4})")
        ne = tensor["ne"]
        if len(ne) != 2 or G.tensor_nbytes(ne, G.HT4) is None:
            raise ValueError(f"HT4 shape {ne} is not [cols, rows] in multiples of 128")

    def finish_outputs(self, entries):
        marked = {}
        for e in entries:
            if e["rule"].source is None:
                raise ValueError(f"{e['name']}: ht4patch needs from=PATCH, the input holding the HT4 tensors")
            if list(e["primary"]["ne"]) != list(e["src"]["ne"]):
                raise ValueError(f"{e['name']}: shape {e['primary']['ne']} in the primary input,"
                                 f" {e['src']['ne']} in {e['from']}")
            patch = e["input"]
            if e["from"] not in marked:
                values = {G.kv_value(raw)[2] for key, raw in patch.kv if key.endswith(".dense.rotation")}
                if values != {ROTATION}:
                    raise ValueError(f"input {e['from']} has no *.dense.rotation = {ROTATION} key"
                                     f" (found {sorted(map(str, values))})")
                marked[e["from"]] = True
            cols, rows = e["src"]["ne"]
            base = rotation_base(e["name"])
            for suffix, n in (("_rot.su", cols), ("_rot.sv", rows)):
                name = base + suffix
                t = patch.by_name.get(name)
                if t is None or t["type"] != F16 or list(t["ne"]) != [n]:
                    found = "missing" if t is None else f"type {t['type']} shape {t['ne']}"
                    raise ValueError(f"{e['name']}: {e['from']} needs F16 {name} [{n}], {found}")
                e["outs"].append({"name": name, "ne": [n], "type": F16, "nbytes": 2 * n,
                                  "data": bytes(t["file"].raw(t, 2 * n))})

    def kv(self, uses, metadata):
        arch = G.kv_value(metadata["general.architecture"])[2]
        return [G.kv_record(f"{arch}.dense.rotation", G.STRING, ROTATION)]


FORMAT = Ht4Patch()
