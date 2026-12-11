#pragma once

// The q8_0 K/V cache rule, shared by every writer so that all of them store
// byte-identical blocks from the same inputs. A block is 32 consecutive values
// of one K or V row: int8 codes in [-127, 127] and one f16 scale, following
// llama.cpp's quantize_row_q8_0:
//
//   d = amax / 127, id = d ? 1 / d : 0, q = round(x * id), scale = f16(d)
//
// The engine kernels build with -ffast-math, which may turn the division and
// the reciprocal into approximations; both use correctly rounded intrinsics.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

inline constexpr int kKvQ8Block = 32;

/// The f32 scale d of a block whose largest magnitude is `amax`.
__device__ inline float KvQ8Scale(float amax) {
  return __fdiv_rn(amax, 127.0F);
}

/// 1 / d, or 0 for an all-zero block.
__device__ inline float KvQ8InverseScale(float scale) {
  return scale != 0.0F ? __frcp_rn(scale) : 0.0F;
}

/// The code of `x` in a block with inverse scale `inverse`.
__device__ inline std::int8_t KvQ8Code(float x, float inverse) {
  return static_cast<std::int8_t>(roundf(x * inverse));
}

/// The stored scale.
__device__ inline __half KvQ8StoredScale(float scale) {
  return __float2half_rn(scale);
}

/// A stored value as readers see it.
__device__ inline float KvQ8Value(std::int8_t code, __half scale) {
  return static_cast<float>(code) * __half2float(scale);
}

}  // namespace gufo::models::qwen4exp::rocm
