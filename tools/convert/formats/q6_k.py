"""`q6_k`: GGML Q6_K, written by ggml's reference quantizer without an
importance matrix (src/runtime/quant/ggml_quantize's QuantizeQ6_K through
encode_q6_k.cpp). It has no options; a row (ne0) must be a multiple of 256."""
from __future__ import annotations

from . import WorkerFormat


class Q6K(WorkerFormat):
    name = "q6_k"

    def check(self, tensor, options, encoder):
        if tensor["ne"][0] % 256:
            raise ValueError(f"q6_k needs rows of a multiple of 256 values, not {tensor['ne'][0]}")
        super().check(tensor, options, encoder)

    def ram_bytes(self, tensor, options):
        return 2 * (64 << 20)  # a piece of rows read and decoded, then encoded (encode_q6_k.cpp)


FORMAT = Q6K()
