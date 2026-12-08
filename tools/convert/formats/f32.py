"""`f32`: the source tensor decoded to F32. It has no options; it exercises the
worker path (any readable source type in, rows written at the planned offset)
and gives a plain reference copy of a quantized tensor."""
from __future__ import annotations

from . import WorkerFormat


class F32(WorkerFormat):
    name = "f32"

    def ram_bytes(self, tensor, options):
        return 2 * (64 << 20)  # one row chunk read and decoded (encode_f32.cpp)


FORMAT = F32()
