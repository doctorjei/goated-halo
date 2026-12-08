"""`i4r128`: Gufo's rotated 4-bit expert format
(src/runtime/quant/i4r128_store.hpp), for the routed-expert tensors
`blk.N.ffn_{gate,up,down}_exps.weight`. Option `seed` (default 128).

Each layer needs all three expert tensors in this format with one seed. The
layer's rotation signs are drawn as tools/i4r128/quantize.py drew them, from
numpy's `default_rng([seed, layer])`, and written as F16 side tensors after
the layer's last expert tensor: ffn_experts_rot.su (hidden), ffn_gate_exps_rot.sv,
ffn_up_exps_rot.sv, ffn_down_exps_rot.su (ff) and ffn_down_exps_rot.sv
(hidden). The output gets `<arch>.experts.rotation = hadamard128`.
"""
from __future__ import annotations

import re

from . import G, Option, WorkerFormat

NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
F16 = 1
DEFAULT_SEED = 128
# The side tensors in the order their signs are drawn, with their length and
# the expert tensors whose su / sv they are.
SIGNS = (("ffn_experts_rot.su", "hidden"), ("ffn_gate_exps_rot.sv", "ff"), ("ffn_up_exps_rot.sv", "ff"),
         ("ffn_down_exps_rot.su", "ff"), ("ffn_down_exps_rot.sv", "hidden"))
USES = {"gate": ("ffn_experts_rot.su", "ffn_gate_exps_rot.sv"), "up": ("ffn_experts_rot.su", "ffn_up_exps_rot.sv"),
        "down": ("ffn_down_exps_rot.su", "ffn_down_exps_rot.sv")}

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1
M128 = (1 << 128) - 1
PCG_MULT = 0x2360ED051FC65DA44385DF649FCCF645


def _seed_sequence(entropy: list[int], words: int) -> list[int]:
    """numpy's SeedSequence(entropy).generate_state(words, np.uint32) for
    entropy words below 2**32."""
    pool = [0] * 4
    hash_const = 0x43B0D7E5

    def hashmix(value: int) -> int:
        nonlocal hash_const
        value ^= hash_const
        hash_const = (hash_const * 0x931E8875) & M32
        value = (value * hash_const) & M32
        return value ^ (value >> 16)

    def mix(x: int, y: int) -> int:
        r = (0xCA01F9DD * x - 0x4973F715 * y) & M32
        return r ^ (r >> 16)

    for i in range(4):
        pool[i] = hashmix(entropy[i] if i < len(entropy) else 0)
    for src in range(4):
        for dst in range(4):
            if src != dst:
                pool[dst] = mix(pool[dst], hashmix(pool[src]))
    for src in range(4, len(entropy)):
        for dst in range(4):
            pool[dst] = mix(pool[dst], hashmix(entropy[src]))
    out = []
    hash_const = 0x8B51F9DD
    for i in range(words):
        v = pool[i % 4] ^ hash_const
        hash_const = (hash_const * 0x58F38DED) & M32
        v = (v * hash_const) & M32
        out.append(v ^ (v >> 16))
    return out


class Pcg64:
    """numpy's PCG64 bit generator, seeded as np.random.default_rng(entropy)."""

    def __init__(self, entropy: list[int]):
        if any(not 0 <= e <= M32 for e in entropy):
            raise ValueError("seed words must be in 0..2**32-1")
        w = _seed_sequence(entropy, 8)
        v = [w[2 * i] | w[2 * i + 1] << 32 for i in range(4)]
        state, seq = v[0] << 64 | v[1], v[2] << 64 | v[3]
        self.inc = (seq << 1 | 1) & M128
        self.state = 0
        self._step()
        self.state = (self.state + state) & M128
        self._step()

    def _step(self):
        self.state = (self.state * PCG_MULT + self.inc) & M128

    def next64(self) -> int:
        self._step()
        x = (self.state >> 64) ^ (self.state & M64)
        rot = self.state >> 122
        return (x >> rot | x << (64 - rot)) & M64

    def signs(self, n: int) -> list[bool]:
        """i4r128.py random_signs as negatives: rng.random() < 0.5 exactly when
        the top bit of the draw is clear."""
        return [self.next64() >> 63 == 0 for _ in range(n)]


def layer_signs(seed: int, layer: int, hidden: int, ff: int) -> dict[str, list[bool]]:
    """The five sign vectors of a layer (True is -1), as quantize.py draws them."""
    rng = Pcg64([seed, layer])
    return {name: rng.signs(hidden if size == "hidden" else ff) for name, size in SIGNS}


def f16_bytes(negative: list[bool]) -> bytes:
    return b"".join(b"\x00\xbc" if s else b"\x00\x3c" for s in negative)


def hex_bits(negative: list[bool]) -> str:
    """Bit i (byte i / 8, bit i % 8) set where sign i is -1, as hex."""
    out = bytearray((len(negative) + 7) // 8)
    for i, s in enumerate(negative):
        if s:
            out[i // 8] |= 1 << (i % 8)
    return out.hex()


class I4r128(WorkerFormat):
    name = "i4r128"
    options = {"seed": Option(int, "rotation sign seed (default 128)")}

    def __init__(self):
        self._signs = {}

    def check_options(self, options):
        if not 0 <= options.get("seed", DEFAULT_SEED) <= M32:
            raise ValueError("seed must be in 0..4294967295")

    def worker_keys(self, options):
        return {"su", "sv"}

    def check(self, tensor, options, encoder):
        super().check(tensor, options, encoder)
        if not NAME.fullmatch(tensor["name"]):
            raise ValueError("i4r128 encodes only blk.N.ffn_{gate,up,down}_exps.weight")
        ne = tensor["ne"]
        if len(ne) not in (2, 3) or ne[0] % 128 or ne[1] % 128:
            raise ValueError(f"shape {ne} is not [cols, rows(, experts)] in multiples of 128")

    def finish_outputs(self, entries):
        layers = {}
        for e in entries:
            m = NAME.fullmatch(e["name"])
            layers.setdefault(int(m.group(1)), []).append((m.group(2), e))
        for layer, parts in layers.items():
            kinds = {k: e for k, e in parts}
            if sorted(kinds) != ["down", "gate", "up"]:
                raise ValueError(f"layer {layer}: i4r128 needs ffn_gate_exps, ffn_up_exps and ffn_down_exps,"
                                 f" got {sorted(kinds)}")
            seeds = {e["rule"].options.get("seed", DEFAULT_SEED) for e in kinds.values()}
            if len(seeds) != 1:
                raise ValueError(f"layer {layer}: expert tensors with different seeds {sorted(seeds)}")
            hidden, ff = kinds["gate"]["src"]["ne"][:2]
            want = {"gate": [hidden, ff], "up": [hidden, ff], "down": [ff, hidden]}
            for k, e in kinds.items():
                if list(e["src"]["ne"][:2]) != want[k]:
                    raise ValueError(f"layer {layer}: {e['name']} has shape {e['src']['ne']},"
                                     f" expected {want[k]} by ffn_gate_exps")
            signs = self._layer(seeds.pop(), layer, hidden, ff)
            parts[-1][1]["outs"] += [{"name": f"blk.{layer}.{name}", "ne": [len(signs[name])], "type": F16,
                                      "nbytes": 2 * len(signs[name]), "data": f16_bytes(signs[name])}
                                     for name, _ in SIGNS]

    def _layer(self, seed, layer, hidden, ff):
        key = (seed, layer, hidden, ff)
        if key not in self._signs:
            self._signs[key] = layer_signs(*key)
        return self._signs[key]

    def kv(self, uses, metadata):
        arch = G.kv_value(metadata["general.architecture"])[2]
        return [G.kv_record(f"{arch}.experts.rotation", G.STRING, "hadamard128")]

    def worker_args(self, tensor, options):
        m = NAME.fullmatch(tensor["name"])
        layer, kind = int(m.group(1)), m.group(2)
        cols, rows = tensor["ne"][:2]
        hidden, ff = (rows, cols) if kind == "down" else (cols, rows)
        signs = self._layer(options.get("seed", DEFAULT_SEED), layer, hidden, ff)
        su, sv = USES[kind]
        return [f"su={hex_bits(signs[su])}", f"sv={hex_bits(signs[sv])}"]

    def ram_bytes(self, tensor, options):
        # One piece of f32 rows (encode_i4r128.cpp), a working copy per thread
        # band and the encoded piece.
        return 3 * (64 << 20)


FORMAT = I4r128()
