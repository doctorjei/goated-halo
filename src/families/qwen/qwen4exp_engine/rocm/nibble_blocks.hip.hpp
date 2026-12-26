#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NIBBLE_BLOCKS_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NIBBLE_BLOCKS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/half2.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

// Blocks of 128 four-bit codes in 64 bytes: byte b holds value b in its low
// nibble and value 64 + b in its high one. A code c counts as c - 8. Four
// lanes share a block, a quarter of 16 bytes each.

typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));

// Input value v goes to LDS at [x0, x2, x1, x3] within its group of four, so
// each code pair of a word meets one aligned half2.
__device__ __forceinline__ void Stage(_Float16* xs, int v, float x) {
  const int i = v & 3;
  xs[(v & ~3) | ((i & 1) << 1) | (i >> 1)] = static_cast<_Float16>(x);
}

// Dot of quarter q of a code block (values 16q.. and 64 + 16q..) with the
// block's staged input. A nibble or'ed into 0x6400 is the f16 1024 + code.
__device__ __forceinline__ float DotQuarter(u32x4 codes, const _Float16* xs,
                                            int q) {
  const half2_t bias = AsHalf2(0x64086408u);  // 1032 = 1024 + 8
  const half2_t* lo = reinterpret_cast<const half2_t*>(xs + 16 * q);
  const half2_t* hi = reinterpret_cast<const half2_t*>(xs + 64 + 16 * q);
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t w = codes[k];
    const auto code = [&](int shift) {
      return AsHalf2(((w >> shift) & 0x000F000Fu) | 0x64006400u) - bias;
    };
    acc = __builtin_amdgcn_fdot2(code(0), lo[2 * k], acc, false);
    acc = __builtin_amdgcn_fdot2(code(8), lo[2 * k + 1], acc, false);
    acc = __builtin_amdgcn_fdot2(code(4), hi[2 * k], acc, false);
    acc = __builtin_amdgcn_fdot2(code(12), hi[2 * k + 1], acc, false);
  }
  return acc;
}

// DotQuarter with a scale for each half of the block. A code c counts as
// c - kCenter.
template<int kCenter = 8>
__device__ __forceinline__ float DotQuarter2(u32x4 codes, const _Float16* xs,
                                             int q, float lo_scale,
                                             float hi_scale) {
  const half2_t bias = AsHalf2(0x64006400u + kCenter * 0x10001u);
  const half2_t* lo = reinterpret_cast<const half2_t*>(xs + 16 * q);
  const half2_t* hi = reinterpret_cast<const half2_t*>(xs + 64 + 16 * q);
  float l = 0.0f, h = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t w = codes[k];
    const auto code = [&](int shift) {
      return AsHalf2(((w >> shift) & 0x000F000Fu) | 0x64006400u) - bias;
    };
    l = __builtin_amdgcn_fdot2(code(0), lo[2 * k], l, false);
    l = __builtin_amdgcn_fdot2(code(8), lo[2 * k + 1], l, false);
    h = __builtin_amdgcn_fdot2(code(4), hi[2 * k], h, false);
    h = __builtin_amdgcn_fdot2(code(12), hi[2 * k + 1], h, false);
  }
  return fmaf(l, lo_scale, h * hi_scale);
}

// Sixteen f16 weights of one row: the low nibbles of a 16-byte quarter
// (values 16q..) or the high ones (64 + 16q..), times the block scale.
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale) {
  const half2_t bias = AsHalf2(0x64086408u);
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
    h[2 * k] =
        (AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04010400u)) - bias) *
        scale;
    h[2 * k + 1] =
        (AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04030402u)) - bias) *
        scale;
  }
  return f;
}

// DecodeK16 with a bias on each weight, for codes that count as c - kCenter.
template<int kCenter = 8>
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale,
                                          half2_t offset) {
  const half2_t bias = AsHalf2(0x64006400u + kCenter * 0x10001u);
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
    h[2 * k] = __builtin_elementwise_fma(
        AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04010400u)) - bias,
        scale, offset);
    h[2 * k + 1] = __builtin_elementwise_fma(
        AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04030402u)) - bias,
        scale, offset);
  }
  return f;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NIBBLE_BLOCKS_HIP_HPP_
