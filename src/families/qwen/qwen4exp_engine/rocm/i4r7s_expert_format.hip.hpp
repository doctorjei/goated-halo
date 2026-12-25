#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_I4R7S_EXPERT_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_I4R7S_EXPERT_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/nibble_blocks.hip.hpp"
#include "src/runtime/quant/format_ids.hpp"

namespace gufo::models::qwen4exp::rocm {

/// I4R7S experts for the kernels of i4r_experts.hip.cpp (the interface is in
/// expert_formats.hip.hpp): a scale per block of 128.
struct I4r7s {
  static constexpr std::uint32_t kType = quant::kI4r7s;
  static constexpr bool kRotated = true;
  static constexpr bool kInputSums = false;

  // Each expert is one slab: its rows' codes, then its rows' f16 scales.
  template<int NB>
  struct Row {
    const std::uint8_t* codes;
    const __half* scales;
    __device__ Row(const std::uint8_t* base, const std::uint8_t* const* table,
                   std::uint32_t rows, int expert, int row) {
      const std::uint8_t* slab =
          table != nullptr
              ? table[expert]
              : base + static_cast<std::size_t>(expert) * rows * NB * 66;
      codes = slab + static_cast<std::size_t>(row) * NB * 64;
      scales =
          reinterpret_cast<const __half*>(slab + std::size_t{rows} * NB * 64) +
          static_cast<std::size_t>(row) * NB;
    }
  };

  template<int NB>
  struct Lane {
    u32x4 c[NB];
    const __half* scales;
    int q;
    __device__ __forceinline__ Lane(const Row<NB>& w, int quarter)
        : scales(w.scales), q(quarter) {
#pragma unroll
      for (int b = 0; b < NB; ++b)
        c[b] = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16));
    }
    __device__ __forceinline__ void Repeat() {
#pragma unroll
      for (int b = 0; b < NB; ++b)
        asm volatile("" : "+v"(c[b]));
    }
    __device__ __forceinline__ float Dot(const _Float16* xs,
                                         const float*) const {
      float acc = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b)
        acc = fmaf(DotQuarter(c[b], xs + b * 128, q), __half2float(scales[b]),
                   acc);
      return acc;
    }
  };

  struct Block {
    u32x4 c[4];
    half2_t scale;
    template<int NB>
    __device__ __forceinline__ void Load(const Row<NB>& w, int b) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        c[q] = *reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16);
      const _Float16 v = __builtin_bit_cast(_Float16, w.scales[b]);
      scale = half2_t{v, v};
    }
    __device__ __forceinline__ v16h Weights(int q, int part) const {
      return DecodeK16(c[q], part >= 4, scale);
    }
  };
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_I4R7S_EXPERT_FORMAT_HIP_HPP_
