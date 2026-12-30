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

/// 64 bits of a tile's stream, most significant first: lane l's eight states.
struct TrellisWindow {
  std::uint32_t hi, lo;
};

/// Lane l's part of a tile's bitstream.
template<int kBits>
struct TrellisLane;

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
  /// The place, in bytes, of the lane's words in a tile staged behind a copy
  /// of its last word.
  __device__ static __forceinline__ int Place(int lane) {
    return (((40 * lane - 11) >> 5) + 1) * 4;
  }
  __device__ __forceinline__ void Load(const unsigned char* p) {
    const auto* words = reinterpret_cast<const std::uint32_t*>(p);
#pragma unroll
    for (int i = 0; i < 3; ++i)
      w[i] = words[i];
  }
  /// Window's shift for this lane.
  __device__ static __forceinline__ int Shift(int lane) {
    return 32 - (First(lane) & 31);
  }
  /// The state of value 8 l + j is bits 48 - 5 j .. 63 - 5 j of hi:lo.
  __device__ __forceinline__ TrellisWindow Window(int shift) const {
    return {__builtin_amdgcn_alignbit(w[0], w[1], shift),
            __builtin_amdgcn_alignbit(w[1], w[2], shift)};
  }
};

/// The mul1 codebook's constants in scalar registers, for a whole kernel: as
/// literals each would lengthen every instruction of Mul1Pairs.
struct Mul1Operands {
  std::uint32_t low, low1, high, one, scale, bias;
  __device__ __forceinline__ Mul1Operands()
      : low(Scalar(0xD12Du)),
        low1(Scalar(0xD12Cu)),
        high(Scalar(0x83DCu)),
        one(Scalar(0x64006400u)),
        scale(Scalar(0x1EEE1EEEu)),
        bias(Scalar(0xC931C931u)) {}

private:
  __device__ static __forceinline__ std::uint32_t Scalar(std::uint32_t c) {
    std::uint32_t s;
    asm("" : "=s"(s) : "0"(c));
    return s;
  }
};

/// The numbers of a window's eight states, as four half2: with a the byte sum
/// of s * 0x83DCD12D (mod 2^32), the single f16 FMA (1024 + a) * 0x1EEE +
/// 0xC931.
///
/// The hash takes two full-rate 16-bit multiply-adds, which ignore what lies
/// above a state in its register, so nothing is masked. In place: w.high =
/// s * 0x83DC, and then s * 0xD12C + w is the hash, for w holds s and that
/// product. (The first state, in the high half of `hi`, starts a register of
/// its own.) The byte sums, at most 1020, are added to the f16 bits of 1024 by
/// v_sad_u8, and by v_sad_hi_u8 into the high half.
///
/// Assembly, because the order matters: the eight states advance in step, so
/// no instruction waits for the one before it, which would stall the SIMD for
/// all its waves; the compiler cannot space out assembly itself.
__device__ __forceinline__ void Mul1Pairs(const TrellisWindow& v,
                                          const Mul1Operands& k,
                                          half2_t (&pair)[4]) {
  std::uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
  asm("v_lshrrev_b32 %[p1], 11, %[hi]\n\t"
      "v_lshrrev_b32 %[p2], 6, %[hi]\n\t"
      "v_lshrrev_b32 %[p3], 1, %[hi]\n\t"
      "v_alignbit_b32 %[p4], %[hi], %[lo], 28\n\t"
      "v_alignbit_b32 %[p5], %[hi], %[lo], 23\n\t"
      "v_alignbit_b32 %[p6], %[hi], %[lo], 18\n\t"
      "v_lshrrev_b32 %[p7], 13, %[lo]\n\t"
      "v_mad_u32_u16 %[p0], %[hi], %[low], 0 op_sel:[1,0,0,0]\n\t"
      "v_mad_u16 %[p1], %[p1], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p2], %[p2], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p3], %[p3], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p4], %[p4], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p5], %[p5], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p6], %[p6], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p7], %[p7], %[high], 0 op_sel:[0,0,0,1]\n\t"
      "v_mad_u16 %[p0], %[hi], %[high], %[p0] op_sel:[1,0,1,1]\n\t"
      "v_mad_u32_u16 %[p1], %[p1], %[low1], %[p1]\n\t"
      "v_mad_u32_u16 %[p2], %[p2], %[low1], %[p2]\n\t"
      "v_mad_u32_u16 %[p3], %[p3], %[low1], %[p3]\n\t"
      "v_mad_u32_u16 %[p4], %[p4], %[low1], %[p4]\n\t"
      "v_mad_u32_u16 %[p5], %[p5], %[low1], %[p5]\n\t"
      "v_mad_u32_u16 %[p6], %[p6], %[low1], %[p6]\n\t"
      "v_mad_u32_u16 %[p7], %[p7], %[low1], %[p7]\n\t"
      "v_sad_u8 %[p0], %[p0], 0, %[one]\n\t"
      "v_sad_u8 %[p2], %[p2], 0, %[one]\n\t"
      "v_sad_u8 %[p4], %[p4], 0, %[one]\n\t"
      "v_sad_u8 %[p6], %[p6], 0, %[one]\n\t"
      "v_sad_hi_u8 %[p0], %[p1], 0, %[p0]\n\t"
      "v_sad_hi_u8 %[p2], %[p3], 0, %[p2]\n\t"
      "v_sad_hi_u8 %[p4], %[p5], 0, %[p4]\n\t"
      "v_sad_hi_u8 %[p6], %[p7], 0, %[p6]\n\t"
      "v_pk_fma_f16 %[p0], %[p0], %[scale], %[bias]\n\t"
      "v_pk_fma_f16 %[p2], %[p2], %[scale], %[bias]\n\t"
      "v_pk_fma_f16 %[p4], %[p4], %[scale], %[bias]\n\t"
      "v_pk_fma_f16 %[p6], %[p6], %[scale], %[bias]"
      : [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3),
        [p4] "=&v"(p4), [p5] "=&v"(p5), [p6] "=&v"(p6), [p7] "=&v"(p7)
      : [hi] "v"(v.hi), [lo] "v"(v.lo), [low] "s"(k.low), [low1] "s"(k.low1),
        [high] "s"(k.high), [one] "s"(k.one), [scale] "s"(k.scale),
        [bias] "s"(k.bias));
  pair[0] = AsHalf2(p0);
  pair[1] = AsHalf2(p2);
  pair[2] = AsHalf2(p4);
  pair[3] = AsHalf2(p6);
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_TRELLIS_TILES_HIP_HPP_
