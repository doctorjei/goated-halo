#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/nibble_blocks.hip.hpp"
#include "src/runtime/quant/goat_format.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Global memory (address space 1). The kernels pick a row's slab at run time
/// (gate or up, or a table entry), and through a generic pointer the compiler
/// emits flat loads, which also count against lgkmcnt: the first LDS wait would
/// then wait for every code load in flight. As in kernels_regw.hip.hpp.
template<class T>
using Global = const __attribute__((address_space(1))) T;

/// A word or vector of codes, kept out of the caches with kNontemporal.
template<bool kNontemporal, class T>
__device__ __forceinline__ T LoadCodes(Global<T>* p) {
  if constexpr (kNontemporal)
    return __builtin_nontemporal_load(p);
  else
    return *p;
}

/// The codes of a quarter of a block as stored, and as the nibbles that
/// nibble_blocks.hip.hpp takes.
template<int kBits>
struct GoatCodes;

template<>
struct GoatCodes<4> {
  u32x4 w;
  template<bool kNontemporal>
  __device__ __forceinline__ void Load(Global<std::uint8_t>* p) {
    w = LoadCodes<kNontemporal>(reinterpret_cast<Global<u32x4>*>(p));
  }
  __device__ __forceinline__ void Repeat() { asm volatile("" : "+v"(w)); }
  __device__ __forceinline__ u32x4 Nibbles() const { return w; }
};

// The top bits of the three words' nibbles are the fourth word's three bits.
template<>
struct GoatCodes<3> {
  std::uint32_t w[3];
  template<bool kNontemporal>
  __device__ __forceinline__ void Load(Global<std::uint8_t>* p) {
    const auto* words = reinterpret_cast<Global<std::uint32_t>*>(p);
#pragma unroll
    for (int j = 0; j < 3; ++j)
      w[j] = LoadCodes<kNontemporal>(words + j);
  }
  __device__ __forceinline__ void Repeat() {
    asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]));
  }
  __device__ __forceinline__ u32x4 Nibbles() const {
    constexpr std::uint32_t kLow = 0x77777777u;
    return {w[0] & kLow, w[1] & kLow, w[2] & kLow,
            (w[0] >> 3 & 0x11111111u) | (w[1] >> 2 & 0x22222222u) |
                (w[2] >> 1 & 0x44444444u)};
  }
};

/// Goat experts (goat_format.hpp) for the kernels of i4r_experts.hip.cpp (the
/// interface is in expert_formats.hip.hpp). With g and o a group's gain and
/// offset times their masters, a weight is g * (code - c) + (c g - o), c the
/// middle code: a scale for the centered code, and a bias, which a dot product
/// applies to the group's input sum.
template<std::uint32_t kId>
struct Goat {
  static constexpr std::uint32_t kType = kId;
  static constexpr bool kRotated = true;
  static constexpr bool kInputSums = true;
  static constexpr int kBits = quant::FormatBits(kId);
  static constexpr int kCenter = 1 << (kBits - 1);
  static constexpr int kQuarter = 4 * kBits;  // bytes of 32 codes
  static constexpr int kGroup = quant::GoatGroup(kId);
  static constexpr int kGroups = 128 / kGroup;  // a block

  template<int NB>
  struct Row {
    Global<std::uint8_t>* codes;
    Global<std::uint8_t>* pairs;
    Global<_Float16>* masters;
    __device__ Row(const std::uint8_t* base, const std::uint8_t* const* table,
                   std::uint32_t rows, int expert, int row) {
      constexpr quant::GoatLayout kLayout{
          .bits = kBits, .group = kGroup, .cols = NB * 128};
      constexpr std::size_t kRowBytes = kLayout.RowBytes();
      const auto* slab =
          (Global<std::uint8_t>*)(table != nullptr
                                      ? table[expert]
                                      : base +
                                            static_cast<std::size_t>(expert) *
                                                rows * kRowBytes);
      const auto r = static_cast<std::size_t>(row);
      codes = slab + kLayout.Codes(r);
      pairs = slab + kLayout.Pairs(rows, r);
      masters =
          reinterpret_cast<Global<_Float16>*>(slab + kLayout.Masters(rows, r));
    }
    // Scale and bias of group g of block b.
    __device__ __forceinline__ void Load(int b, int g, float& scale,
                                         float& bias) const {
      const int i = b * kGroups + g;
      Global<std::uint8_t>* p = pairs + quant::GoatLayout::Pair(i);
      const std::uint32_t pair =
          (i & 1) != 0 ? (p[1] >> 4) | (std::uint32_t{p[2]} << 4)
                       : p[0] | ((std::uint32_t{p[1]} & 0xFu) << 8);
      Global<_Float16>* m = masters + quant::GoatLayout::Master(b) / 2;
      scale = static_cast<float>(m[0]) * static_cast<float>(pair & 63u);
      bias = kCenter * scale -
             static_cast<float>(m[1]) * static_cast<float>(pair >> 6);
    }
  };

  // The lane needs the scales of its two quarters of every block, and the bias
  // of values 32q.. to 32q + 31.
  // The mask in the constructor keeps q's range known to the compiler; without
  // it, choosing the groups takes more registers and decode is 15% slower.
  template<int NB>
  struct Lane {
    float lo[NB], hi[NB], bias[NB];
    GoatCodes<kBits> c[NB];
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
        c[b].template Load<true>(w.codes + b * (4 * kQuarter) + q * kQuarter);
    }
    __device__ __forceinline__ void Repeat() {
#pragma unroll
      for (int b = 0; b < NB; ++b)
        c[b].Repeat();
    }
    __device__ __forceinline__ float Dot(const _Float16* xs,
                                         const float* sums) const {
      float acc = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        acc +=
            DotQuarter2<kCenter>(c[b].Nibbles(), xs + b * 128, q, lo[b], hi[b]);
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
      for (int q = 0; q < 4; ++q) {
        GoatCodes<kBits> codes;
        codes.template Load<false>(w.codes + b * (4 * kQuarter) + q * kQuarter);
        c[q] = codes.Nibbles();
      }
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
      return DecodeK16<kCenter>(c[q], high, high ? scale[h] : scale[l],
                                high ? bias[h] : bias[l]);
    }
  };
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_GOAT_EXPERT_FORMAT_HIP_HPP_
