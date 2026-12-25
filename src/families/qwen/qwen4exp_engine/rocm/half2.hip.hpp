#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HALF2_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HALF2_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// Two f16 values in one register, as packed instructions take them.
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HALF2_HIP_HPP_
