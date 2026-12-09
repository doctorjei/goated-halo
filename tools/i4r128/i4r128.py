"""I4R128, Gufo's rotated 4-bit expert format (src/runtime/quant/i4r_rotation.hpp).

A weight matrix W [rows x cols] is stored as M in a Hadamard-rotated basis:

    W = diag(sv) * Hn * M * Hn * diag(su)

where Hn is the orthonormal 128-point Sylvester-Hadamard matrix applied per
128-value block (to the rows on the left, the columns on the right) and su/sv
are sign vectors. So M = Hn * diag(sv) * W * diag(su) * Hn. M is quantized in
blocks of 128 consecutive values of a row: 64 bytes of 4-bit codes (byte b
holds value b in its low nibble and value 64 + b in its high nibble), then an
f16 scale d; a value is (code - 8) * d.
"""
from __future__ import annotations

import numpy as np

BLOCK = 128
BLOCK_BYTES = 66
TYPE_ID = 64  # GgmlType::kI4R128 in src/formats/gguf/cpp/gguf_reader.hpp
INV_SQRT_BLOCK = 1.0 / np.sqrt(BLOCK)


def hadamard(x: np.ndarray, axis: int) -> np.ndarray:
    """Orthonormal Sylvester-Hadamard transform of each 128-value block along
    `axis` (its length a multiple of 128): out[i] = sum_j (-1)^popcount(i & j)
    in[j] / sqrt(128). Returns a new float32 array."""
    y = np.moveaxis(np.asarray(x, dtype=np.float32), axis, -1)
    n = y.shape[-1]
    if n % BLOCK != 0:
        raise ValueError(f"length {n} is not a multiple of {BLOCK}")
    lead = y.shape[:-1]
    y = y.reshape(*lead, n // BLOCK, BLOCK).copy()
    h = 1
    while h < BLOCK:
        y = y.reshape(*lead, n // BLOCK, BLOCK // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        h *= 2
    y = y.reshape(*lead, n) * np.float32(INV_SQRT_BLOCK)
    return np.moveaxis(y, -1, axis)


def rotate(w: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """M = Hn * diag(sv) * W * diag(su) * Hn for W [rows x cols]."""
    m = np.asarray(w, dtype=np.float32) * sv[:, None] * su[None, :]
    return hadamard(hadamard(m, axis=1), axis=0)


def unrotate(m: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """W = diag(sv) * Hn * M * Hn * diag(su)."""
    w = hadamard(hadamard(np.asarray(m, dtype=np.float32), axis=1), axis=0)
    return w * sv[:, None] * su[None, :]


# Scale candidates as a fraction of the block's largest magnitude: codes span
# -8..7, so d near amax / 7.5 balances the two ends; the search also tries
# looser and tighter clips and refines the best one by least squares. Nine
# candidates keep 15.4 % of the 16.8 % error reduction 31 give (Gaussian
# blocks, against amax / 7.5) at a sixth of the time.
_RATIOS = np.linspace(6.5, 8.5, 9, dtype=np.float32)


def _codes(v: np.ndarray, d: np.ndarray) -> np.ndarray:
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    return np.clip(np.rint(v * inv[..., None]), -8, 7)


def quantize_blocks(v: np.ndarray, chunk: int = 1024):
    """Blocks v [n x 128] -> (codes uint8 [n x 128] in 0..15, d float16 [n]),
    choosing per block the f16 scale with the least squared error."""
    v = np.asarray(v, dtype=np.float32)
    n = v.shape[0]
    codes = np.empty((n, BLOCK), dtype=np.uint8)
    scales = np.empty(n, dtype=np.float16)
    for s in range(0, n, chunk):
        x = v[s:s + chunk]
        amax = np.abs(x).max(axis=1)
        d = (amax[:, None] / _RATIOS[None, :]).astype(np.float16).astype(np.float32)
        q = np.clip(np.rint(x[:, None, :] / np.where(d > 0, d, 1.0)[..., None]), -8, 7)
        err = ((x[:, None, :] - q * d[..., None]) ** 2).sum(axis=2)
        best = err.argmin(axis=1)
        rows = np.arange(x.shape[0])
        db = d[rows, best]
        qb = q[rows, best]
        eb = err[rows, best]
        # Least-squares scale for the chosen codes, kept if it is better.
        qq = (qb * qb).sum(axis=1)
        dl = np.where(qq > 0, (qb * x).sum(axis=1) / np.where(qq > 0, qq, 1.0), 0.0)
        dl = dl.astype(np.float16).astype(np.float32)
        ql = _codes(x, dl)
        el = ((x - ql * dl[:, None]) ** 2).sum(axis=1)
        take = el < eb
        db = np.where(take, dl, db)
        qb = np.where(take[:, None], ql, qb)
        codes[s:s + chunk] = (qb + 8).astype(np.uint8)
        scales[s:s + chunk] = db.astype(np.float16)
    return codes, scales


def pack(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """(codes [n x 128] in 0..15, d f16 [n]) -> blocks uint8 [n x 66]."""
    n = codes.shape[0]
    out = np.empty((n, BLOCK_BYTES), dtype=np.uint8)
    out[:, :64] = (codes[:, :64] & 0x0F) | ((codes[:, 64:] & 0x0F) << 4)
    out[:, 64:] = scales.astype("<f2").view(np.uint8).reshape(n, 2)
    return out


def unpack(blocks: np.ndarray) -> np.ndarray:
    """Blocks uint8 [n x 66] -> values float32 [n x 128]."""
    b = np.asarray(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    lo = (b[:, :64] & 0x0F).astype(np.float32)
    hi = (b[:, :64] >> 4).astype(np.float32)
    d = b[:, 64:].copy().view("<f2").astype(np.float32).reshape(-1)
    return (np.concatenate([lo, hi], axis=1) - 8.0) * d[:, None]


def quantize_matrix(w: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """W [rows x cols] -> I4R128 blocks uint8 [rows * cols / 128 x 66], row-major."""
    m = rotate(w, su, sv)
    codes, scales = quantize_blocks(m.reshape(-1, BLOCK))
    return pack(codes, scales)


def dequantize_matrix(blocks: np.ndarray, rows: int, cols: int,
                      su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """I4R128 blocks -> W [rows x cols]."""
    return unrotate(unpack(blocks).reshape(rows, cols), su, sv)


def random_signs(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.random(n) < 0.5, -1.0, 1.0).astype(np.float32)
