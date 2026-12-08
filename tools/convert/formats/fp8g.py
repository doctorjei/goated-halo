"""`fp8g`: one fp8 code per value and one f32 scale for the whole tensor
(src/runtime/quant/fp8g_store's EncodeFp8g), written in two passes over the
source; the worker resumes part way through the second (encode_fp8g.cpp).

`file=GROUP` writes the tensor to the side file `OUT-GROUP.gguf` instead
of the output, and sets `{arch}.ple.table_file` in the output to that file's
name: the n-gram table kept beside the model. Tensors with the same GROUP
share one side file.
"""
from __future__ import annotations

import re

from . import Option, WorkerFormat


class Fp8g(WorkerFormat):
    name = "fp8g"
    options = {"file": Option(str, "write to the side file OUT-GROUP.gguf, linked by {arch}.ple.table_file")}

    def check_options(self, options):
        if "file" in options and not re.fullmatch(r"[A-Za-z0-9_.-]+", options["file"]):
            raise ValueError("file= takes letters, digits, '_', '.' and '-' only (it names a file)")

    def worker_keys(self, options):
        return set()

    def outputs(self, tensor, options, encoder):
        out = super().outputs(tensor, options, encoder)
        if "file" in options:
            out[0].update({"file": options["file"], "link": "{arch}.ple.table_file"})
        return out

    def worker_args(self, tensor, options):
        return []

    def ram_bytes(self, tensor, options):
        return 3 * (64 << 20)  # a piece of rows read, decoded and encoded (encode_fp8g.cpp)


FORMAT = Fp8g()
