#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_TRELLIS_TILES_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_TRELLIS_TILES_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/half2.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

// Trellis-coded tiles of 16 x 16 values, 8 * kBits little-endian words read
// from the most significant bit as one circular bitstream: the 16-bit state of
// value i ends with stream bit kBits (i + 1) - 1. Each of a wave's 32 lanes
// decodes values 8 l .. 8 l + 7. Which row and column a value belongs to is the
// format's business (projection_formats.hip.hpp).

/// Lane l's part of a tile's bitstream.
template<int kBits>
struct TrellisLane;

template<>
struct TrellisLane<4> {
  static constexpr int kWords = 32;
  std::uint32_t cur, prv;
  __device__ __forceinline__ void Load(const std::uint32_t* tile, int lane) {
    cur = __builtin_nontemporal_load(tile + lane);
    prv = tile[(lane + kWords - 1) & (kWords - 1)];
  }
  __device__ __forceinline__ std::uint64_t Bits(int) const {
    return (static_cast<std::uint64_t>(prv) << 32) | cur;
  }
  /// The state of value 8 l + j in Bits().
  __device__ static __forceinline__ std::uint32_t State(std::uint64_t v,
                                                        int j) {
    return static_cast<std::uint32_t>(v >> (28 - 4 * j)) & 0xFFFFu;
  }
};

template<>
struct TrellisLane<5> {
  // The states are stream bits 40 l - 11 .. 40 l + 39, never at the start of
  // a word.
  static constexpr int kWords = 40;
  std::uint32_t w[3];
  __device__ static __forceinline__ int First(int lane) {
    return lane == 0 ? kWords * 32 - 11 : 40 * lane - 11;
  }
  __device__ __forceinline__ void Load(const std::uint32_t* tile, int lane) {
    const int first = First(lane) / 32;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int at = first + i;
      w[i] = tile[at < kWords ? at : at - kWords];
    }
  }
  __device__ __forceinline__ std::uint64_t Bits(int lane) const {
    const int shift = First(lane) & 31;
    const std::uint64_t top = (static_cast<std::uint64_t>(w[0]) << 32) | w[1];
    return (top << shift) | (w[2] >> (32 - shift));
  }
  __device__ static __forceinline__ std::uint32_t State(std::uint64_t v,
                                                        int j) {
    return static_cast<std::uint32_t>(v >> (48 - 5 * j)) & 0xFFFFu;
  }
};

/// s * 0x83DCD12D (mod 2^32) as s * 0xDCD12D + (s * 0x83 << 24), which is the
/// same for every s. With a 16-bit state both are 24-bit multiplies, full rate
/// on RDNA 3.5, where v_mul_lo_u32 is quarter rate. The empty asm keeps the
/// compiler from folding them back into one 32-bit multiply.
__device__ __forceinline__ std::uint32_t Mul1Hash(std::uint32_t s) {
  std::uint32_t high = s * 0x83u;
  asm("" : "+v"(high));
  return s * 0xDCD12Du + (high << 24);
}

/// The numbers of two states in the mul1 codebook: with a the byte sum of
/// s * 0x83DCD12D, the single f16 FMA (1024 + a) * 0x1EEE + 0xC931. The byte
/// sum is at most 1020, so v_sad_u8 adds the f16 bits of 1024 (0x6400) for
/// free and one shift-or packs the pair.
__device__ __forceinline__ half2_t Mul1Codebook(std::uint32_t s0,
                                                std::uint32_t s1) {
  const std::uint32_t a0 = __builtin_amdgcn_sad_u8(Mul1Hash(s0), 0u, 0x6400u);
  const std::uint32_t a1 = __builtin_amdgcn_sad_u8(Mul1Hash(s1), 0u, 0x6400u);
  const half2_t h = AsHalf2(a0 | (a1 << 16));
  return __builtin_elementwise_fma(h, AsHalf2(0x1EEE1EEEu),
                                   AsHalf2(0xC931C931u));
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_TRELLIS_TILES_HIP_HPP_
