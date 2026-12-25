#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NVFP4_EXPERT_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NVFP4_EXPERT_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/nibble_blocks.hip.hpp"
#include "src/runtime/quant/nvfp4_format.hpp"

namespace gufo::models::qwen4exp::rocm {

/// NVFP4 experts (nvfp4_format.hpp) for the kernels of i4r_experts.hip.cpp (the
/// interface is in expert_formats.hip.hpp). The bits of an E2M1 weight, or of
/// an E4M3 scale, at the top of an f16's exponent and mantissa are that value
/// times a power of two, subnormal ones included.
struct Nvfp4 {
  static constexpr std::uint32_t kType = quant::kNvfp4Id;
  static constexpr bool kRotated = false;
  static constexpr bool kInputSums = false;
  static constexpr int kHalfBlock = quant::kNvfp4BlockBytes;  // 64 weights

  // Two of the four weights in the low nibbles of `nibbles`: the bytes that
  // kSelect takes.
  template<std::uint32_t kSelect>
  __device__ static __forceinline__ half2_t Pair(std::uint32_t nibbles) {
    const std::uint32_t high =
        (nibbles & 0x07070707u) << 1 | (nibbles & 0x08080808u) << 4;
    return AsHalf2(__builtin_amdgcn_perm(0u, high, kSelect)) *
           half2_t{16384.0f16, 16384.0f16};
  }

  template<int NB>
  struct Row {
    const std::uint8_t* blocks;
    __device__ Row(const std::uint8_t* base, const std::uint8_t* const* table,
                   std::uint32_t rows, int expert, int row) {
      constexpr std::size_t kRowBytes = NB * 2 * kHalfBlock;
      const std::uint8_t* slab =
          table != nullptr
              ? table[expert]
              : base + static_cast<std::size_t>(expert) * rows * kRowBytes;
      blocks = slab + static_cast<std::size_t>(row) * kRowBytes;
    }
    // Weights 16 g.. of block b: their codes and their scale.
    __device__ __forceinline__ const std::uint32_t* Codes(int b, int g) const {
      return reinterpret_cast<const std::uint32_t*>(
          blocks + (2 * b + g / 4) * kHalfBlock + quant::kNvfp4ScaleBytes +
          g % 4 * 8);
    }
    __device__ __forceinline__ _Float16 Scale(int b, int g) const {
      const std::uint32_t bits = blocks[(2 * b + g / 4) * kHalfBlock + g % 4];
      if (bits == 0x7Fu)
        return 0.0f16;
      return __builtin_bit_cast(_Float16,
                                static_cast<std::uint16_t>(bits << 7)) *
             256.0f16;
    }
  };

  // Quarter q is values 32 q.. of each block, two groups.
  template<int NB>
  struct Lane {
    u32x4 c[NB];
    float scale[NB][2];
    int q;
    __device__ __forceinline__ Lane(const Row<NB>& w, int quarter)
        : q(quarter & 3) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const std::uint32_t* codes = w.Codes(b, 2 * q);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          c[b][k] = __builtin_nontemporal_load(codes + k);
        scale[b][0] = w.Scale(b, 2 * q);
        scale[b][1] = w.Scale(b, 2 * q + 1);
      }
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
      for (int b = 0; b < NB; ++b) {
        const half2_t* x =
            reinterpret_cast<const half2_t*>(xs + b * 128 + 32 * q);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          float sum = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            // Word k % 2 of the group, its low nibbles then its high ones;
            // Stage left the input as values 0, 2 and 1, 3 of each four.
            const std::uint32_t word = c[b][2 * g + k % 2];
            const std::uint32_t n = k < 2 ? word : word >> 4;
            const half2_t* in = x + 8 * g + 2 * k;
            sum =
                __builtin_amdgcn_fdot2(Pair<0x02040004u>(n), in[0], sum, false);
            sum =
                __builtin_amdgcn_fdot2(Pair<0x03040104u>(n), in[1], sum, false);
          }
          acc = fmaf(sum, scale[b][g], acc);
        }
      }
      return acc;
    }
  };

  // c[q] holds groups q and q + 4, which Weights chooses from at run time.
  struct Block {
    u32x4 c[4];
    half2_t scale[8];
    template<int NB>
    __device__ __forceinline__ void Load(const Row<NB>& w, int b) {
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const std::uint32_t* codes = w.Codes(b, g);
        c[g % 4][g / 4 * 2] = codes[0];
        c[g % 4][g / 4 * 2 + 1] = codes[1];
        const _Float16 s = w.Scale(b, g);
        scale[g] = half2_t{s, s};
      }
    }
    __device__ __forceinline__ v16h Weights(int q, int part) const {
      const bool high = part >= 4;
      const half2_t s = high ? scale[q + 4] : scale[q];
      v16h f;
      half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const std::uint32_t word = high ? c[q][2 + k % 2] : c[q][k % 2];
        const std::uint32_t n = k < 2 ? word : word >> 4;
        h[2 * k] = Pair<0x01040004u>(n) * s;
        h[2 * k + 1] = Pair<0x03040204u>(n) * s;
      }
      return f;
    }
  };
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_NVFP4_EXPERT_FORMAT_HIP_HPP_
