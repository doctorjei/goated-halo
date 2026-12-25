#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/nibble_blocks.hip.hpp"
#include "src/runtime/quant/goat_format.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Goat4s experts (goat_format.hpp) for the kernels of i4r_experts.hip.cpp (the
/// interface is in expert_formats.hip.hpp). With g and o a group's gain and
/// offset times their masters, a weight is g * (code - 8) + (8 g - o): a scale
/// for the centered code, and a bias, which a dot product applies to the
/// group's input sum.
template<std::uint32_t kId>
struct Goat {
  static constexpr std::uint32_t kType = kId;
  static constexpr bool kRotated = true;
  static constexpr bool kInputSums = true;
  static constexpr int kGroup = quant::GoatGroup(kId);
  static constexpr int kGroups = 128 / kGroup;  // a block

  template<int NB>
  struct Row {
    const std::uint8_t* codes;
    const std::uint8_t* pairs;
    const __half* masters;
    __device__ Row(const std::uint8_t* base, const std::uint8_t* const* table,
                   std::uint32_t rows, int expert, int row) {
      constexpr std::size_t kPairBytes = (NB * kGroups + 1) / 2 * 3;
      constexpr std::size_t kMasters = (NB + 1) / 2 * 2;
      constexpr std::size_t kRowBytes = NB * 64 + kPairBytes + kMasters * 2;
      const std::uint8_t* slab =
          table != nullptr
              ? table[expert]
              : base + static_cast<std::size_t>(expert) * rows * kRowBytes;
      const auto r = static_cast<std::size_t>(row);
      codes = slab + r * NB * 64;
      pairs = slab + std::size_t{rows} * NB * 64 + r * kPairBytes;
      masters = reinterpret_cast<const __half*>(
                    slab + std::size_t{rows} * (NB * 64 + kPairBytes)) +
                r * kMasters;
    }
    // Scale and bias of group g of block b.
    __device__ __forceinline__ void Load(int b, int g, float& scale,
                                         float& bias) const {
      const int i = b * kGroups + g;
      const std::uint8_t* p = pairs + i / 2 * 3;
      const std::uint32_t pair =
          (i & 1) != 0 ? (p[1] >> 4) | (std::uint32_t{p[2]} << 4)
                       : p[0] | ((std::uint32_t{p[1]} & 0xFu) << 8);
      const __half* m = masters + b / 2 * 2;
      scale = __half2float(m[0]) * static_cast<float>(pair & 63u);
      bias = 8.0f * scale - __half2float(m[1]) * static_cast<float>(pair >> 6);
    }
  };

  // The lane needs the scales of its two quarters of every block, and the bias
  // of values 32q.. to 32q + 31.
  // The mask in the constructor keeps q's range known to the compiler; without
  // it, choosing the groups takes more registers and decode is 15% slower.
  template<int NB>
  struct Lane {
    float lo[NB], hi[NB], bias[NB];
    u32x4 c[NB];
    int q;
    __device__ __forceinline__ Lane(const Row<NB>& w, int quarter)
        : q(quarter & 3) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        float unused;
        w.Load(b, 16 * q / kGroup, lo[b], unused);
        w.Load(b, (64 + 16 * q) / kGroup, hi[b], unused);
        w.Load(b, 32 * q / kGroup, unused, bias[b]);
      }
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
                                         const float* sums) const {
      float acc = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        acc += DotQuarter2(c[b], xs + b * 128, q, lo[b], hi[b]);
        acc = fmaf(sums[4 * b + q], bias[b], acc);
      }
      return acc;
    }
  };

  struct Block {
    u32x4 c[4];
    half2_t scale[kGroups], bias[kGroups];
    template<int NB>
    __device__ __forceinline__ void Load(const Row<NB>& w, int b) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        c[q] = *reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16);
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        float s, o;
        w.Load(b, g, s, o);
        const auto sh = static_cast<_Float16>(s);
        const auto oh = static_cast<_Float16>(o);
        scale[g] = half2_t{sh, sh};
        bias[g] = half2_t{oh, oh};
      }
    }
    __device__ __forceinline__ v16h Weights(int q, int part) const {
      // 128-token items know the half only at run time: both halves' groups are
      // read at fixed places, since an indexed read would put them in scratch.
      const bool high = part >= 4;
      const int l = q * 16 / kGroup, h = l + kGroups / 2;
      return DecodeK16(c[q], high, high ? scale[h] : scale[l],
                       high ? bias[h] : bias[l]);
    }
  };
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
