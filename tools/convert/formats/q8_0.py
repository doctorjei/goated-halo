"""`q8_0`: GGML Q8_0, 32-value blocks of an f16 scale and int8 codes, with
the qwen4exp loader's upload arithmetic (encode_q8_0.cpp), so a BF16 tensor
the loader would re-encode to Q8_0 gets the same bytes. No options; a row
(ne0) must be a multiple of 32."""
from __future__ import annotations

from . import WorkerFormat


class Q8_0(WorkerFormat):
    name = "q8_0"

    def check(self, tensor, options, encoder):
        if tensor["ne"][0] % 32:
            raise ValueError(f"q8_0 needs rows of a multiple of 32 values, not {tensor['ne'][0]}")
        super().check(tensor, options, encoder)

    def ram_bytes(self, tensor, options):
        return 2 * (64 << 20)  # a piece of rows read and decoded, then encoded (encode_q8_0.cpp)


FORMAT = Q8_0()
