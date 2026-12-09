"""Checks of the I4R128 quantizer against the format Gufo decodes
(src/runtime/quant/ggml_dequant.cpp DequantizeI4R128, i4r_rotation.cpp).

Run: python3 tools/i4r128/test_i4r128.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i4r128 as q  # noqa: E402


def sylvester(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def main() -> int:
    rng = np.random.default_rng(1234)
    # The blockwise transform equals the dense orthonormal Sylvester matrix and
    # is its own inverse.
    x = rng.standard_normal((3, 256)).astype(np.float32)
    h = sylvester(128)
    want = np.concatenate([x[:, :128] @ h.T, x[:, 128:] @ h.T], axis=1)
    assert np.allclose(q.hadamard(x, axis=1), want, atol=1e-5)
    assert np.allclose(q.hadamard(q.hadamard(x, 1), 1), x, atol=1e-5)

    # Packing: byte b holds value b (low nibble) and 64 + b (high nibble),
    # then the f16 scale; a value is (code - 8) * d.
    codes = rng.integers(0, 16, size=(4, 128)).astype(np.uint8)
    scales = rng.random(4).astype(np.float16)
    blocks = q.pack(codes, scales)
    assert blocks.shape == (4, 66)
    assert (blocks[:, 5] & 0x0F == codes[:, 5]).all()
    assert (blocks[:, 5] >> 4 == codes[:, 69]).all()
    vals = q.unpack(blocks)
    assert np.allclose(vals, (codes.astype(np.float32) - 8) * scales.astype(np.float32)[:, None])

    # Round trip: W -> I4R128 -> W, with the rotation undone.
    rows, cols = 256, 384
    w = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    su = q.random_signs(cols, rng)
    sv = q.random_signs(rows, rng)
    blocks = q.quantize_matrix(w, su, sv)
    assert blocks.shape == (rows * cols // 128, 66)
    back = q.dequantize_matrix(blocks, rows, cols, su, sv)
    rel = np.linalg.norm(back - w) / np.linalg.norm(w)
    # 4-bit codes with one scale per 128 Gaussian values: about 9-11 % rms.
    assert rel < 0.13, rel
    # The scale search is no worse than the plain amax / 7.5 choice.
    m = q.rotate(w, su, sv).reshape(-1, 128)
    d0 = (np.abs(m).max(axis=1) / 7.5).astype(np.float16).astype(np.float32)
    c0 = np.clip(np.rint(m / d0[:, None]), -8, 7)
    e0 = ((m - c0 * d0[:, None]) ** 2).sum()
    c1, d1 = q.quantize_blocks(m)
    e1 = ((m - (c1.astype(np.float32) - 8) * d1.astype(np.float32)[:, None]) ** 2).sum()
    assert e1 <= e0 * 1.0001, (e1, e0)

    # A matvec through the stored form equals W x within the quantization
    # error, computed the way the kernels do: Hn(su * x), M row dots, Hn,
    # times sv.
    xin = rng.standard_normal(cols).astype(np.float32)
    mq = q.unpack(blocks).reshape(rows, cols)
    y = sv * q.hadamard(mq @ q.hadamard(su * xin, 0), 0)
    assert np.allclose(y, back @ xin, atol=1e-4)
    print(f"PASS: I4R128 quantizer (round-trip rms {rel:.4f}, scale search "
          f"{100 * (1 - e1 / e0):.1f} % less error than amax/7.5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
