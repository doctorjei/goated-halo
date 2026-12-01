// Batched I4R128 routed-expert kernels: three launches per MoE layer
// (router + top-k stay on the stock path; this file adds gate+up for all
// selected experts, and down for all selected experts with the combine).
//
// Provenance: the technique is Peonist's halogen-flash engine's, reimplemented
// clean-room from a functional spec of its i4r routed-expert decode (the "i4r
// decode spec", draft 1 + addendum 1) and the public hgn-spec v1.1.0; see
// docs/internal/design/hgn/PROVENANCE.md.
//
// Design summary (see docs/internal/design/i4r128/FUSED.md):
//   * Expert weights are repacked once at load into two regions per tensor:
//     all codes (rows x blocks x 64 B) then all f16 scales (rows x blocks).
//   * Row-only split: a 256-lane workgroup owns 64 output rows of one
//     selected expert; four adjacent lanes share a row and take one 16-byte
//     quarter of every 64-byte code block. All of a lane's code loads are
//     issued before any arithmetic.
//   * Nibbles become f16 exactly (code | 0x6400 is 1024 + code; one packed
//     subtraction of 1032 gives code - 8). Packed f16 pairs are dotted with
//     the f16 input into f32 (v_dot2_f32_f16); each 128-value block's scale
//     is applied once to the lane's block sum.
//   * The input is held in LDS as an f16 hi/lo split (x = hi + lo), so the
//     dot product sees ~22 bits of the f32 input for one extra dot2 per pair.
//     args.plain_f16 = 1 selects the plain f16 input (spec variant).
//   * Expert selection is read from device memory (ids / weights written by
//     the router's top-k). No host round trip; the launches are capturable.
//   * Finishing work runs in the last workgroup to arrive at a 128-row tile
//     (arrival counters, reset by that workgroup): Hadamard rotations in
//     registers within one wave, SwiGLU, the weighted combine over experts,
//     the output rotation once on the combined sum, and the gated shared
//     expert.
//   * Experts shared across a batch (MTP verify): the first slot in the batch
//     that selected an expert owns it. Its workgroups load the expert's codes
//     once and apply them to every token that selected it, one token at a
//     time through the same LDS buffer; the other slots' workgroups exit at
//     once. Arrival counts are unchanged, and each token's arithmetic is the
//     same as without sharing, so results are identical. Separate kernels
//     (GateUpShareKernel, DownShareKernel), used for batches of 2..32 tokens,
//     so the single-token and prefill kernels keep their register budget.
//   * Prefill chunks (more than 32 tokens): the slots are first grouped by
//     expert on the device (i4r_group_slots); GateUpGroupKernel and
//     DownGroupKernel give each expert its workgroups, which load its codes
//     once and run through all its slots. Once experts average 16 slots
//     the grouped launches run on the matrix cores (GateUpWmmaKernel,
//     DownWmmaKernel): same weights and input precision, a different
//     summation order. With a tile work list (i4r_prefill_tiles) the
//     matrix-core launches are GateUpPrefillKernel / DownPrefillKernel:
//     64-token x 256-row tiles, single-pass f16 inputs and weights.
//     Grouped down launches only write each slot's
//     output; a separate CombineKernel pass does the weighted combine.
//
// Rotation contract (unchanged from i4r_kernels.hip.cpp / the RFC):
//   xr   = Hn(su_experts * x)                  (fused into gate+up's staging)
//   g    = sv_gate * Hn(Mg xr),  u = sv_up * Hn(Mu xr)
//   d_in = Hn(su_down * silu(g) * u)
//   y_e  = sv_down * Hn(Md d_in)
//   out  = sum_e w_e y_e + sigmoid(gate) * shared
//        = sv_down * Hn(sum_e w_e Md d_in_e) + sigmoid(gate) * shared

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "src/core/quant/i4r_fused.hpp"

namespace gufo {
namespace quant {
namespace fused {

constexpr int kRowsPerWg = 64;
constexpr int kLanesPerRow = 4;
constexpr int kThreads = kRowsPerWg * kLanesPerRow;  // 256 = 8 waves of 32
constexpr int kWave = 32;
constexpr float kInvSqrt128 = 0.08838834764831845f;


typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));
using GateUpArgs = ::I4rGateUpArgs;
using DownArgs = ::I4rDownArgs;

__device__ __forceinline__ float Dot2(half2_t a, half2_t b, float c) {
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

// LDS position of input value v inside its group of four: the code word
// yields pairs (byte0, byte2) and (byte1, byte3), so the input is stored
// as [x0, x2, x1, x3] per group to make each pair one aligned half2.
__device__ __forceinline__ int Permute4(int v) {
  const int i = v & 3;
  return (v & ~3) | ((i & 1) << 1) | (i >> 1);
}

// 128-point orthonormal Walsh-Hadamard transform on one wave of 32 lanes.
// Lane l holds v[j] = tile[l + 32 j], j = 0..3. Strides 1..16 cross lanes,
// strides 32 and 64 stay inside the lane. Natural (Sylvester) order in and
// out; the stages commute, so the order matches i4r_fwht128.
__device__ __forceinline__ void Fwht128Wave(float v[4]) {
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int s = 1; s < kWave; s <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = __shfl_xor(v[j], s, kWave);
      v[j] = (lane & s) ? (p - v[j]) : (v[j] + p);
    }
  }
  float a = v[0] + v[1], b = v[0] - v[1];
  float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[2] = a - c;
  v[1] = b + d;
  v[3] = b - d;
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= kInvSqrt128;
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0f + __expf(-x));
}


/// halogen's bf16 rounding (follow-up spec 4.4): round to nearest even on
/// the bit pattern, no NaN/inf special case; the value stays in 32-bit.
__device__ __forceinline__ float HgnBf16(float x) {
  std::uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xFFFF0000u);
}
/// halogen's sigmoid (spec 4.4.1 point 2): 1 / (1 + e), e the hardware
/// base-2 exponential of x * (-log2 e), correctly rounded division.
__device__ __forceinline__ float HgnSigmoidDen(float x) {
  return 1.0f + __builtin_amdgcn_exp2f(x * -1.44269504088896341f);
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// Stores one input value into the hi/lo LDS arrays at its permuted slot.
template <bool kSplitInput>
__device__ __forceinline__ void StageValue(_Float16* hi, _Float16* lo, int v,
                                           float x) {
  const int p = Permute4(v);
  const _Float16 h = static_cast<_Float16>(x);
  hi[p] = h;
  if constexpr (kSplitInput) lo[p] = static_cast<_Float16>(x - static_cast<float>(h));
}

// Dot of one 16-byte code quarter (32 codes) against its input. q is the
// quarter (0..3); the low nibbles are values 16q..16q+15 of the block, the
// high nibbles 64+16q..64+16q+15. xb points at the block's 128 permuted
// inputs (hi), xl at the lo half (when split).
template <bool kSplitInput>
__device__ __forceinline__ float DotQuarter(u32x4 codes, const _Float16* xh,
                                            const _Float16* xl, int q) {
  const std::uint32_t w[4] = {codes[0], codes[1], codes[2], codes[3]};
  const half2_t bias = AsHalf2(0x64086408u);  // (1032, 1032)
  const half2_t* lo_h = reinterpret_cast<const half2_t*>(xh + 16 * q);
  const half2_t* hi_h = reinterpret_cast<const half2_t*>(xh + 64 + 16 * q);
  const half2_t* lo_l = reinterpret_cast<const half2_t*>(xl + 16 * q);
  const half2_t* hi_l = reinterpret_cast<const half2_t*>(xl + 64 + 16 * q);
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    // Word k holds bytes 4k..4k+3 of the quarter: values 4k..4k+3 (low
    // nibbles) and 64+4k.. (high nibbles), relative to the quarter base.
    const half2_t c02 = AsHalf2(((w[k] >> 0) & 0x000F000Fu) | 0x64006400u) - bias;
    const half2_t c13 = AsHalf2(((w[k] >> 8) & 0x000F000Fu) | 0x64006400u) - bias;
    const half2_t h02 = AsHalf2(((w[k] >> 4) & 0x000F000Fu) | 0x64006400u) - bias;
    const half2_t h13 = AsHalf2(((w[k] >> 12) & 0x000F000Fu) | 0x64006400u) - bias;
    acc = Dot2(c02, lo_h[2 * k], acc);
    acc = Dot2(c13, lo_h[2 * k + 1], acc);
    acc = Dot2(h02, hi_h[2 * k], acc);
    acc = Dot2(h13, hi_h[2 * k + 1], acc);
    if constexpr (kSplitInput) {
      acc = Dot2(c02, lo_l[2 * k], acc);
      acc = Dot2(c13, lo_l[2 * k + 1], acc);
      acc = Dot2(h02, hi_l[2 * k], acc);
      acc = Dot2(h13, hi_l[2 * k + 1], acc);
    }
  }
  return acc;
}

// Arrival: every lane has stored its partials. Returns true (uniform over
// the workgroup) in the last workgroup to arrive; that workgroup resets the
// counter for the next use and may then read every partial of the tile.
__device__ __forceinline__ bool LastArrival(unsigned* counter, unsigned expected) {
  __shared__ unsigned last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = atomicAdd(counter, 1u);
    last = (old == expected - 1u) ? 1u : 0u;
    if (last) atomicExch(counter, 0u);
  }
  __syncthreads();
  const bool is_last = last != 0u;
  if (is_last) __threadfence();
  return is_last;
}

// Coherent read of a partial written by another workgroup (bypasses the
// non-coherent per-CU cache).
__device__ __forceinline__ float LoadPartial(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Most tokens a batch can share an expert across (one member per token).
constexpr int kMaxMembers = 32;
constexpr int kMaxScanSlots = 256;

// Whether a batch uses the expert-sharing kernels: verify-sized batches only.
// Single tokens and prefill chunks keep the plain kernels.
__host__ __device__ inline bool ShareExperts(int n_tokens, int n_slots) {
  return n_tokens > 1 && n_tokens <= kMaxMembers && n_slots <= kMaxScanSlots;
}

// Finds the slots of the batch that selected this slot's expert. Returns the
// member count (uniform over the workgroup): 0 when an earlier slot owns the
// expert (this workgroup has nothing to do), else the members in slot order,
// starting with this slot. Within a token the selected experts are distinct,
// so the members are in distinct tokens. Without sharing (one token, or a
// batch too large for the scan) every slot owns itself.
__device__ __forceinline__ int ExpertMembers(const std::int32_t* ids, int slot, int n_slots,
                                             int n_tokens, int* members) {
  // Every thread checks one slot (n_slots <= kMaxScanSlots == kThreads): one
  // block-wide vote finds whether an earlier slot owns this expert, and wave
  // ballots with prefix counts place the members in ascending slot order (the
  // order a serial scan gives), with no single thread looping over the slots.
  __shared__ int count;
  __shared__ int wave_count[kThreads / kWave];
  if (!ShareExperts(n_tokens, n_slots)) {
    if (threadIdx.x == 0) members[0] = slot;
    __syncthreads();
    return 1;
  }
  const int j = static_cast<int>(threadIdx.x);
  const std::int32_t e = ids[slot];
  const bool match = j < n_slots && ids[j] == e;
  if (__syncthreads_or(match && j < slot)) return 0;  // an earlier slot owns it
  const unsigned long long ballot = __ballot(match);
  const int lane = j & (kWave - 1), wave = j / kWave;
  if (lane == 0) wave_count[wave] = __popcll(ballot);
  __syncthreads();
  int offset = 0;
  for (int w = 0; w < wave; ++w) offset += wave_count[w];
  if (match) members[offset + __popcll(ballot & ((1ull << lane) - 1ull))] = j;
  if (j == 0) {
    int total = 0;
    for (int w = 0; w < kThreads / kWave; ++w) total += wave_count[w];
    count = total;
  }
  __syncthreads();
  return count;
}

// ---------------------------------------------------------------------------
// Shared-expert down (addendum 1), as the second workgroup range of the
// gate+up launch: Q8_0 [hidden x shared_ff], repacked into int8 codes then
// f16 scales per 32-value block. Workgroup = one 128-row output tile x one
// 128-value input slice; two lanes per row, 64 codes (4 x 16 B) each.
// ---------------------------------------------------------------------------
template <bool kSplitInput>
__device__ __forceinline__ void SharedDownRange(const GateUpArgs& a, int w,
                                                _Float16* xh, _Float16* xl) {
  const int tiles = a.hidden / 128;
  const int slices = a.shared_ff / 128;
  const int token = w / (tiles * slices);
  const int r = w % (tiles * slices);
  const int tile = r / slices;
  const int slice = r % slices;
  const int tid = threadIdx.x;
  const int row = tile * 128 + (tid >> 1);
  const int hq = tid & 1;
  const std::size_t rows = static_cast<std::size_t>(a.hidden);
  const std::size_t row_bytes = static_cast<std::size_t>(a.shared_ff);
  const std::uint8_t* codes = a.shared_down + row * row_bytes + slice * 128 + hq * 64;
  u32x4 c[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    c[k] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(codes + 16 * k));
  const __half* scales = reinterpret_cast<const __half*>(a.shared_down + rows * row_bytes) +
                         row * (row_bytes / 32) + slice * 4 + hq * 2;
  const float* in = a.shared_in + static_cast<std::size_t>(token) * a.shared_ff + slice * 128;
  if (tid < 128) StageValue<kSplitInput>(xh, xl, tid, in[tid]);
  __syncthreads();
  const half2_t bias = AsHalf2(0x64806480u);  // (1152, 1152)
  const half2_t* ph = reinterpret_cast<const half2_t*>(xh + hq * 64);
  const half2_t* pl = reinterpret_cast<const half2_t*>(xl + hq * 64);
  float acc = 0.0f;
#pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    float bsum = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const u32x4 v = c[blk * 2 + kk];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t wv = v[j] ^ 0x80808080u;  // int8 -> offset binary
        const half2_t c02 = AsHalf2((wv & 0x00FF00FFu) | 0x64006400u) - bias;
        const half2_t c13 = AsHalf2(((wv >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
        const int pidx = (blk * 32 + kk * 16 + 4 * j) / 2;
        bsum = Dot2(c02, ph[pidx], bsum);
        bsum = Dot2(c13, ph[pidx + 1], bsum);
        if constexpr (kSplitInput) {
          bsum = Dot2(c02, pl[pidx], bsum);
          bsum = Dot2(c13, pl[pidx + 1], bsum);
        }
      }
    }
    acc = fmaf(bsum, __half2float(scales[blk]), acc);
  }
  acc += __shfl_xor(acc, 1, kWave);
  float* part = a.shared_part + (static_cast<std::size_t>(token) * slices + slice) * a.hidden;
  if (hq == 0) part[row] = acc;
  if (!LastArrival(a.shared_counters + token * tiles + tile, static_cast<unsigned>(slices)))
    return;
  if (tid >= kWave) return;
  const int lane = tid;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    float sum = 0.0f;
    for (int sl = 0; sl < slices; ++sl)
      sum += LoadPartial(a.shared_part + (static_cast<std::size_t>(token) * slices + sl) * a.hidden + i);
    a.shared_out[static_cast<std::size_t>(token) * a.hidden + i] = sum;
  }
}

// ---------------------------------------------------------------------------
// Gate + up for every selected (token, slot), with the input rotation fused
// into the LDS staging and SwiGLU + down-input rotation in the finisher.
//
// grid.x = n_slots * (2 * ff / 64). Within a slot, workgroup r covers tile
// r / 4 (128 rows of ff); r % 4 picks gate/up (bit 1) and the 64-row half
// (bit 0), so the four arrivals of a tile are adjacent.
// ---------------------------------------------------------------------------
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void GateUpKernel(GateUpArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];

  const int tiles = a.ff / 128;
  const int per_slot = tiles * 4;
  const int routed_wgs = per_slot * a.n_tokens * a.used;
  if (static_cast<int>(blockIdx.x) >= routed_wgs) {
    SharedDownRange<kSplitInput>(a, blockIdx.x - routed_wgs, xh, xl);
    return;
  }
  const int slot = blockIdx.x / per_slot;
  const int r = blockIdx.x % per_slot;
  const int tile = r >> 2;
  const int which = (r >> 1) & 1;  // 0 gate, 1 up
  const int half = r & 1;
  const int token = slot / a.used;
  const int tid = threadIdx.x;
  const int lane_row = tid >> 2;  // 0..63
  const int q = tid & 3;
  const int row = tile * 128 + half * 64 + lane_row;

  const int expert = a.ids[slot];
  const std::uint8_t* base = which == 0 ? a.gate : a.up;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.ff);
  const std::uint8_t* codes_row =
      base + (static_cast<std::size_t>(expert) * exp_rows + row) * row_codes;
  const __half* scales_row =
      reinterpret_cast<const __half*>(base + a.n_experts * exp_rows * row_codes) +
      (static_cast<std::size_t>(expert) * exp_rows + row) * NB;

  // Issue this lane's code loads first; the staging below overlaps them.
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(codes_row + b * 64 + q * 16));

  // Stage xr = Hn(su * x[token]) into LDS: wave w rotates blocks w, w+8, ...
  {
    const int wave = tid / kWave;
    const int lane = tid & (kWave - 1);
    const float* x = a.x + static_cast<std::size_t>(token) * kIn;
    for (int b = wave; b < NB; b += kThreads / kWave) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = b * 128 + lane + 32 * j;
        v[j] = x[i] * a.su_experts[i];
      }
      Fwht128Wave(v);
#pragma unroll
      for (int j = 0; j < 4; ++j) StageValue<kSplitInput>(xh, xl, b * 128 + lane + 32 * j, v[j]);
    }
  }
  __syncthreads();

  float s[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) s[b] = __half2float(scales_row[b]);
  float acc = 0.0f;
#pragma unroll
  for (int b = 0; b < NB; ++b)
    acc = fmaf(DotQuarter<kSplitInput>(c[b], xh + b * 128, xl + b * 128, q), s[b], acc);
  acc += __shfl_xor(acc, 1, kWave);
  acc += __shfl_xor(acc, 2, kWave);

  float* part = (which == 0 ? a.gate_part : a.up_part) +
                static_cast<std::size_t>(slot) * a.ff;
  if (q == 0) part[row] = acc;

  if (!LastArrival(a.counters + slot * tiles + tile, 4u)) return;
  if (tid >= kWave) return;

  // Finisher (one wave): g, u rotated out of the matmul basis, SwiGLU,
  // then rotated into down's input basis. Written in place over the gate
  // partials of this tile (only this wave touches them now).
  const int lane = tid;
  float* gp = a.gate_part + static_cast<std::size_t>(slot) * a.ff + tile * 128;
  const float* up = a.up_part + static_cast<std::size_t>(slot) * a.ff + tile * 128;
  float g[4], u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    g[j] = LoadPartial(gp + lane + 32 * j);
    u[j] = LoadPartial(up + lane + 32 * j);
  }
  Fwht128Wave(g);
  Fwht128Wave(u);
  float h[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    const float gv = g[j] * a.sv_gate[i];
    const float uv = u[j] * a.sv_up[i];
    h[j] = Silu(gv) * uv * a.su_down[i];
  }
  Fwht128Wave(h);
#pragma unroll
  for (int j = 0; j < 4; ++j) gp[lane + 32 * j] = h[j];
}

// ---------------------------------------------------------------------------
// Gate + up for a verify batch with experts shared across tokens (see the
// file comment); same layout and finisher as GateUpKernel. A separate kernel
// so the single-token and prefill path keeps its register budget.
// Gate + up for every selected (token, slot), with the input rotation fused
// into the LDS staging and SwiGLU + down-input rotation in the finisher.
//
// grid.x = n_slots * (2 * ff / 64). Within a slot, workgroup r covers tile
// r / 4 (128 rows of ff); r % 4 picks gate/up (bit 1) and the 64-row half
// (bit 0), so the four arrivals of a tile are adjacent.
// ---------------------------------------------------------------------------
// Gate + up of one expert's 64-row half tile for each member slot (slots
// that selected `expert`), one slot at a time through the same LDS buffer;
// the last of the tile's four workgroups to arrive at `counter` finishes the
// tile of every member. Shared by the verify (share) and prefill (grouped)
// kernels.
template <int NB, bool kSplitInput>
__device__ __forceinline__ void GateUpMembers(const GateUpArgs& a, int expert, int tile,
                                              int which, int half, const int* members,
                                              int n_mem, unsigned* counter, _Float16* xh,
                                              _Float16* xl) {
  constexpr int kIn = NB * 128;
  const int tid = threadIdx.x;
  const int lane_row = tid >> 2;  // 0..63
  const int q = tid & 3;
  const int row = tile * 128 + half * 64 + lane_row;
  const std::uint8_t* base = which == 0 ? a.gate : a.up;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.ff);
  const std::uint8_t* codes_row =
      base + (static_cast<std::size_t>(expert) * exp_rows + row) * row_codes;
  const __half* scales_row =
      reinterpret_cast<const __half*>(base + a.n_experts * exp_rows * row_codes) +
      (static_cast<std::size_t>(expert) * exp_rows + row) * NB;

  // Issue this lane's code loads first; the staging below overlaps them.
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(codes_row + b * 64 + q * 16));
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    const int mt = ms / a.used;
    if (m > 0) __syncthreads();  // the previous token's dot is done with LDS
    // Keep the code unpacking inside the loop: unpacked once for all tokens
    // it would need far more registers than the packed codes.
#pragma unroll
    for (int b = 0; b < NB; ++b) asm volatile("" : "+v"(c[b]));
    // Stage xr = Hn(su * x[token]) into LDS: wave w rotates blocks w, w+8, ...
    {
      const int wave = tid / kWave;
      const int lane = tid & (kWave - 1);
      const float* x = a.x + static_cast<std::size_t>(mt) * kIn;
      for (int b = wave; b < NB; b += kThreads / kWave) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = b * 128 + lane + 32 * j;
          v[j] = x[i] * a.su_experts[i];
        }
        Fwht128Wave(v);
#pragma unroll
        for (int j = 0; j < 4; ++j) StageValue<kSplitInput>(xh, xl, b * 128 + lane + 32 * j, v[j]);
      }
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; ++b)
      acc = fmaf(DotQuarter<kSplitInput>(c[b], xh + b * 128, xl + b * 128, q),
                 __half2float(scales_row[b]), acc);
    acc += __shfl_xor(acc, 1, kWave);
    acc += __shfl_xor(acc, 2, kWave);

    float* part = (which == 0 ? a.gate_part : a.up_part) +
                  static_cast<std::size_t>(ms) * a.ff;
    if (q == 0) part[row] = acc;
  }

  // The owner slot's four workgroups arrive for every member: they all hold
  // the same member list, so the last of them finishes the tile of each.
  if (!LastArrival(counter, 4u)) return;
  if (tid >= kWave) return;

  // Finisher (one wave), per member slot: g, u rotated out of the matmul
  // basis, SwiGLU, then rotated into down's input basis. Written in place
  // over the gate partials of this tile (only this wave touches them now).
  const int lane = tid;
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    float* gp = a.gate_part + static_cast<std::size_t>(ms) * a.ff + tile * 128;
    const float* up = a.up_part + static_cast<std::size_t>(ms) * a.ff + tile * 128;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g[j] = LoadPartial(gp + lane + 32 * j);
      u[j] = LoadPartial(up + lane + 32 * j);
    }
    Fwht128Wave(g);
    Fwht128Wave(u);
    float h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tile * 128 + lane + 32 * j;
      const float gv = g[j] * a.sv_gate[i];
      const float uv = u[j] * a.sv_up[i];
      h[j] = Silu(gv) * uv * a.su_down[i];
    }
    Fwht128Wave(h);
#pragma unroll
    for (int j = 0; j < 4; ++j) gp[lane + 32 * j] = h[j];
  }
}

template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void GateUpShareKernel(GateUpArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];

  const int tiles = a.ff / 128;
  const int per_slot = tiles * 4;
  const int routed_wgs = per_slot * a.n_tokens * a.used;
  if (static_cast<int>(blockIdx.x) >= routed_wgs) {
    SharedDownRange<kSplitInput>(a, blockIdx.x - routed_wgs, xh, xl);
    return;
  }
  const int slot = blockIdx.x / per_slot;
  const int r = blockIdx.x % per_slot;
  const int tile = r >> 2;
  const int which = (r >> 1) & 1;  // 0 gate, 1 up
  const int half = r & 1;
  __shared__ int members[kMaxMembers];
  const int n_mem = ExpertMembers(a.ids, slot, a.n_tokens * a.used, a.n_tokens, members);
  if (n_mem == 0) return;
  GateUpMembers<NB, kSplitInput>(a, a.ids[slot], tile, which, half, members, n_mem,
                                 a.counters + slot * tiles + tile, xh, xl);
}


// Gate + up for a prefill chunk, slots grouped by expert (i4r_group_slots):
// grid.x = n_experts * (2 * ff / 64), then the shared-expert range. Expert e's
// workgroups load its codes once and run through all its slots; experts no
// slot selected exit at once.
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void GateUpGroupKernel(GateUpArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];
  const int tiles = a.ff / 128;
  const int per_expert = tiles * 4;
  const int routed_wgs = per_expert * static_cast<int>(a.n_experts);
  if (static_cast<int>(blockIdx.x) >= routed_wgs) {
    SharedDownRange<kSplitInput>(a, blockIdx.x - routed_wgs, xh, xl);
    return;
  }
  const int e = blockIdx.x / per_expert;
  const int r = blockIdx.x % per_expert;
  const int off = a.group_offsets[e];
  const int n_mem = a.group_offsets[e + 1] - off;
  if (n_mem == 0) return;
  GateUpMembers<NB, kSplitInput>(a, e, r >> 2, (r >> 1) & 1, r & 1, a.group_slots + off, n_mem,
                                 a.group_counters + e * tiles + (r >> 2), xh, xl);
}

// Combine for one token's 128-row output tile (one wave): weighted sum of
// the token's slots, the output rotation once on the sum, the gated shared
// expert.
__device__ __forceinline__ void Combine(const DownArgs& a, int token, int tile) {
  const int lane = threadIdx.x & (kWave - 1);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (a.hgn_bf16 || a.hgn_decode) {
    for (int e = 0; e < a.used; ++e) {
      const int sl = token * a.used + e;
      const float w = a.weights[sl];
      if (a.hgn_bf16) {
        // bf16 slot outputs (DownPrefillKernel's hgn store).
        const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(a.down_part) +
                                 static_cast<std::size_t>(sl) * a.hidden + tile * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sum[j] = __fadd_rn(sum[j], __fmul_rn(w, __uint_as_float(static_cast<std::uint32_t>(p[lane + 32 * j]) << 16)));
      } else {
        // decode: 32-bit slot outputs (spec 4.6.4 point 1).
        const float* p = a.down_part + static_cast<std::size_t>(sl) * a.hidden + tile * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = __fadd_rn(sum[j], __fmul_rn(w, LoadPartial(p + lane + 32 * j)));
      }
    }
    Fwht128Wave(sum);
    const float gate = a.shared_out != nullptr
                           ? Sigmoid(a.shared_gate[static_cast<std::size_t>(token) * a.shared_gate_stride])
                           : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tile * 128 + lane + 32 * j;
      float o = HgnBf16(__fmul_rn(sum[j], a.sv_down[i]));
      if (a.shared_out != nullptr)
        o = HgnBf16(__fmaf_rn(gate, HgnBf16(a.shared_out[static_cast<std::size_t>(token) * a.hidden + i]), o));
      a.out[static_cast<std::size_t>(token) * a.hidden + i] = o;
    }
    return;
  }
  for (int e = 0; e < a.used; ++e) {
    const int sl = token * a.used + e;
    const float w = a.weights[sl];
    float* p = a.down_part + static_cast<std::size_t>(sl) * a.hidden + tile * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = LoadPartial(p + lane + 32 * j);
      sum[j] = fmaf(w, v[j], sum[j]);
    }
    if (a.per_slot_out) {
      // Test seam: the unweighted, fully rotated output of this slot, in
      // the [slots x hidden] layout of the unfused path.
      Fwht128Wave(v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = tile * 128 + lane + 32 * j;
        p[lane + 32 * j] = v[j] * a.sv_down[i];
      }
    }
  }
  Fwht128Wave(sum);
  const float gate = a.shared_out != nullptr
                         ? Sigmoid(a.shared_gate[static_cast<std::size_t>(token) *
                                                 a.shared_gate_stride])
                         : 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    float o = sum[j] * a.sv_down[i];
    if (a.shared_out != nullptr)
      o = fmaf(gate, a.shared_out[static_cast<std::size_t>(token) * a.hidden + i], o);
    a.out[static_cast<std::size_t>(token) * a.hidden + i] = o;
  }
}

// ---------------------------------------------------------------------------
// Down for every selected slot, then the combine over slots in the last
// workgroup to arrive at each 128-row output tile of a token.
//
// grid.x = n_tokens * (hidden / 128) * used * 2. Within a token, the 2*used
// workgroups of one output tile are adjacent.
// ---------------------------------------------------------------------------
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void DownKernel(DownArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];

  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int per_token = tiles * per_tile;
  const int token = blockIdx.x / per_token;
  const int r = blockIdx.x % per_token;
  const int tile = r / per_tile;
  const int k = (r % per_tile) >> 1;
  const int half = r & 1;
  const int slot = token * a.used + k;
  const int tid = threadIdx.x;
  const int lane_row = tid >> 2;
  const int q = tid & 3;
  const int row = tile * 128 + half * 64 + lane_row;

  const int expert = a.ids[slot];
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.hidden);
  const std::uint8_t* codes_row =
      a.down + (static_cast<std::size_t>(expert) * exp_rows + row) * row_codes;
  const __half* scales_row =
      reinterpret_cast<const __half*>(a.down + a.n_experts * exp_rows * row_codes) +
      (static_cast<std::size_t>(expert) * exp_rows + row) * NB;

  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(codes_row + b * 64 + q * 16));

  // Stage this slot's down input (already rotated by gate+up's finisher).
  const float* din = a.down_in + static_cast<std::size_t>(slot) * kIn;
  for (int i = tid; i < kIn; i += kThreads) StageValue<kSplitInput>(xh, xl, i, din[i]);
  __syncthreads();

  float s[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) s[b] = __half2float(scales_row[b]);
  float acc = 0.0f;
#pragma unroll
  for (int b = 0; b < NB; ++b)
    acc = fmaf(DotQuarter<kSplitInput>(c[b], xh + b * 128, xl + b * 128, q), s[b], acc);
  acc += __shfl_xor(acc, 1, kWave);
  acc += __shfl_xor(acc, 2, kWave);

  float* part = a.down_part + static_cast<std::size_t>(slot) * a.hidden;
  if (q == 0) part[row] = acc;

  if (!LastArrival(a.counters + token * tiles + tile, static_cast<unsigned>(per_tile)))
    return;
  if (tid >= kWave) return;
  if (a.hgn_decode) {
    // halogen decode combine (spec 4.6.4), the same function the verify
    // kernels use, so one token gets one result at every batch width.
    Combine(a, token, tile);
    return;
  }

  const int lane = tid;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int e = 0; e < a.used; ++e) {
    const int sl = token * a.used + e;
    const float w = a.weights[sl];
    float* p = a.down_part + static_cast<std::size_t>(sl) * a.hidden + tile * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = LoadPartial(p + lane + 32 * j);
      sum[j] = fmaf(w, v[j], sum[j]);
    }
    if (a.per_slot_out) {
      // Test seam: the unweighted, fully rotated output of this slot, in
      // the [slots x hidden] layout of the unfused path.
      Fwht128Wave(v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = tile * 128 + lane + 32 * j;
        p[lane + 32 * j] = v[j] * a.sv_down[i];
      }
    }
  }
  Fwht128Wave(sum);
  const float gate = a.shared_out != nullptr
                         ? Sigmoid(a.shared_gate[static_cast<std::size_t>(token) *
                                                 a.shared_gate_stride])
                         : 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    float o = sum[j] * a.sv_down[i];
    if (a.shared_out != nullptr)
      o = fmaf(gate, a.shared_out[static_cast<std::size_t>(token) * a.hidden + i], o);
    a.out[static_cast<std::size_t>(token) * a.hidden + i] = o;
  }
}

// ---------------------------------------------------------------------------
// Down for a verify batch with experts shared across tokens; same layout and
// combine as DownKernel.
// Down for every selected slot, then the combine over slots in the last
// workgroup to arrive at each 128-row output tile of a token.
//
// grid.x = n_tokens * (hidden / 128) * used * 2. Within a token, the 2*used
// workgroups of one output tile are adjacent.
// ---------------------------------------------------------------------------
// Down of one expert's 64-row half tile for each member slot, then one
// arrival per member token's output tile; the last to arrive at a token's
// tile combines it. Shared by the verify (share) and prefill (grouped)
// kernels.
template <int NB, bool kSplitInput, bool kArrive = true>
__device__ __forceinline__ void DownMembers(const DownArgs& a, int expert, int tile, int half,
                                            const int* members, int n_mem, _Float16* xh,
                                            _Float16* xl) {
  constexpr int kIn = NB * 128;
  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int tid = threadIdx.x;
  const int lane_row = tid >> 2;
  const int q = tid & 3;
  const int row = tile * 128 + half * 64 + lane_row;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.hidden);
  const std::uint8_t* codes_row =
      a.down + (static_cast<std::size_t>(expert) * exp_rows + row) * row_codes;
  const __half* scales_row =
      reinterpret_cast<const __half*>(a.down + a.n_experts * exp_rows * row_codes) +
      (static_cast<std::size_t>(expert) * exp_rows + row) * NB;

  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(codes_row + b * 64 + q * 16));
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    if (m > 0) __syncthreads();  // the previous slot's dot is done with LDS
    // Keep the code unpacking inside the loop: unpacked once for all tokens
    // it would need far more registers than the packed codes.
#pragma unroll
    for (int b = 0; b < NB; ++b) asm volatile("" : "+v"(c[b]));
    // Stage this slot's down input (already rotated by gate+up's finisher).
    const float* din = a.down_in + static_cast<std::size_t>(ms) * kIn;
    for (int i = tid; i < kIn; i += kThreads) StageValue<kSplitInput>(xh, xl, i, din[i]);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; ++b)
      acc = fmaf(DotQuarter<kSplitInput>(c[b], xh + b * 128, xl + b * 128, q),
                 __half2float(scales_row[b]), acc);
    acc += __shfl_xor(acc, 1, kWave);
    acc += __shfl_xor(acc, 2, kWave);

    float* part = a.down_part + static_cast<std::size_t>(ms) * a.hidden;
    if (q == 0) part[row] = acc;
  }

  if constexpr (!kArrive) return;  // grouped launches combine in a separate pass
  // One arrival per member token's tile (each slot still gets exactly two,
  // one per half); the last to arrive at a token's tile combines it.
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int mt = members[m] / a.used;
    const bool last =
        LastArrival(a.counters + mt * tiles + tile, static_cast<unsigned>(per_tile));
    if (last && tid < kWave) Combine(a, mt, tile);
  }
}

// Verify batches (up to kBatchMembers member slots): the same down products
// as DownMembers, but every member's input is staged in one pass, the dots run
// back to back with no barrier between them, and the member tokens' arrivals
// are counted after one fence. Each slot's products, sums and partial output
// are unchanged, and the combine reads the partials in its fixed order, so
// results are identical.
constexpr int kBatchMembers = 8;
template <int NB, bool kSplitInput>
__device__ __forceinline__ void DownMembersBatch(const DownArgs& a, int expert, int tile, int half,
                                                 const int* members, int n_mem,
                                                 _Float16 (*xh)[NB * 128], _Float16 (*xl)[NB * 128]) {
  constexpr int kIn = NB * 128;
  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int tid = threadIdx.x;
  const int lane_row = tid >> 2;
  const int q = tid & 3;
  const int row = tile * 128 + half * 64 + lane_row;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.hidden);
  const std::uint8_t* codes_row =
      a.down + (static_cast<std::size_t>(expert) * exp_rows + row) * row_codes;
  const __half* scales_row =
      reinterpret_cast<const __half*>(a.down + a.n_experts * exp_rows * row_codes) +
      (static_cast<std::size_t>(expert) * exp_rows + row) * NB;

  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(codes_row + b * 64 + q * 16));
  // Stage every member's down input (already rotated by gate+up's finisher).
  for (int i = tid; i < n_mem * kIn; i += kThreads) {
    const int m = i / kIn, v = i % kIn;
    StageValue<kSplitInput>(xh[m], xl[m], v,
                            a.down_in[static_cast<std::size_t>(members[m]) * kIn + v]);
  }
  __syncthreads();
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
#pragma unroll
    for (int b = 0; b < NB; ++b) asm volatile("" : "+v"(c[b]));
    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; ++b)
      acc = fmaf(DotQuarter<kSplitInput>(c[b], xh[m] + b * 128, xl[m] + b * 128, q),
                 __half2float(scales_row[b]), acc);
    acc += __shfl_xor(acc, 1, kWave);
    acc += __shfl_xor(acc, 2, kWave);
    float* part = a.down_part + static_cast<std::size_t>(members[m]) * a.hidden;
    if (q == 0) part[row] = acc;
  }
  // One arrival per member token's tile, all after one fence.
  __shared__ unsigned last_mask;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    unsigned mask = 0u;
    for (int m = 0; m < n_mem; ++m) {
      unsigned* counter = a.counters + (members[m] / a.used) * tiles + tile;
      const unsigned old = atomicAdd(counter, 1u);
      if (old == static_cast<unsigned>(per_tile) - 1u) {
        mask |= 1u << m;
        atomicExch(counter, 0u);
      }
    }
    last_mask = mask;
  }
  __syncthreads();
  const unsigned mask = last_mask;
  if (mask == 0u) return;
  __threadfence();
  if (tid >= kWave) return;
  for (int m = 0; m < n_mem; ++m)
    if (mask & (1u << m)) Combine(a, members[m] / a.used, tile);
}

template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void DownShareKernel(DownArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];

  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int per_token = tiles * per_tile;
  const int token = blockIdx.x / per_token;
  const int r = blockIdx.x % per_token;
  const int tile = r / per_tile;
  const int k = (r % per_tile) >> 1;
  const int half = r & 1;
  const int slot = token * a.used + k;
  const int n_tokens = static_cast<int>(gridDim.x) / per_token;
  __shared__ int members[kMaxMembers];
  const int n_mem = ExpertMembers(a.ids, slot, n_tokens * a.used, n_tokens, members);
  if (n_mem == 0) return;
  // Batched members only where their staged inputs fit in 40 KiB (the
  // model's 640-input down matrix: 10 KiB).
  constexpr bool kBatch = kBatchMembers * kIn * 2 * (kSplitInput ? 2 : 1) <= 40960;
  if constexpr (kBatch) {
    if (n_mem <= kBatchMembers) {
      __shared__ __attribute__((aligned(16))) _Float16 xh8[kBatchMembers][kIn];
      __shared__ __attribute__((aligned(16))) _Float16 xl8[kSplitInput ? kBatchMembers : 1][kSplitInput ? kIn : 8];
      DownMembersBatch<NB, kSplitInput>(a, a.ids[slot], tile, half, members, n_mem, xh8,
                                        reinterpret_cast<_Float16 (*)[kIn]>(&xl8[0][0]));
      return;
    }
  }
  DownMembers<NB, kSplitInput>(a, a.ids[slot], tile, half, members, n_mem, xh, xl);
}

// Down for a prefill chunk, slots grouped by expert: grid.x = n_experts *
// (hidden / 128) * 2.
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void DownGroupKernel(DownArgs a) {
  constexpr int kIn = NB * 128;
  __shared__ __attribute__((aligned(16))) _Float16 xh[kIn];
  __shared__ __attribute__((aligned(16))) _Float16 xl[kSplitInput ? kIn : 8];
  const int per_expert = (a.hidden / 128) * 2;
  const int e = blockIdx.x / per_expert;
  const int r = blockIdx.x % per_expert;
  const int off = a.group_offsets[e];
  const int n_mem = a.group_offsets[e + 1] - off;
  if (n_mem == 0) return;
  DownMembers<NB, kSplitInput, false>(a, e, r >> 1, r & 1, a.group_slots + off, n_mem, xh, xl);
}


// ---------------------------------------------------------------------------
// Prefill on the matrix cores (WMMA, wave32 f32 += f16 x f16, 16x16x16).
//
// A workgroup owns 64 output rows of one expert's matrix (as the grouped
// kernels above) and runs through the expert's slots 32 at a time. For each
// 128-value i4r block: the 64 rows' codes are unpacked to f16 (code - 8,
// exact) into LDS, the 32 tokens' inputs (f16 hi and lo halves) are staged
// beside them, each wave multiplies one 16-row x 16-token tile over the
// block's eight K16 steps (hi then lo per step), and the block's sums are
// scaled in f32 by each row's block scale. So the weights are exact and the
// inputs keep ~22 bits, as on the dot-product path; only the summation order
// differs. A token's result does not depend on the other tokens of its tile.
//
// Fragment layout (as the engine's dense f16 GEMM): an A or B fragment is
// one row (token) per lane, lanes l and l + 16 alike, 16 consecutive K
// halves; accumulator element e of lane l is row 2 e + l / 16, token l % 16.
// ---------------------------------------------------------------------------
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr int kWmmaTokens = 32;   // tokens per pass

// Grouped launches take the matrix cores once experts average at least 16
// slots: with fewer the 32-token tiles are mostly empty and the dot-product
// kernels win (512 experts: 43 against 69 us per token per layer at 256
// tokens; the matrix cores win at 2,304).
__host__ __device__ inline bool GroupWmma(int n_slots, int n_experts) {
  return n_slots >= 16 * n_experts;
}

// Host-side choice for the grouped launches: the tile-list WMMA kernels skip
// empty tiles and unfilled 16-token groups, so they serve every grouped batch
// (halogen also runs its tile kernel at every prompt length). The older
// threshold, 16 slots per expert on average, can be restored for comparison
// with GUFO_GROUP_WMMA_MIN_SLOTS=8192 (read once). Only for single-pass f16
// inputs (halogen-format weights).
inline bool GroupWmmaLaunch(int n_slots, int n_experts, bool tile_list, bool plain_f16) {
  static const long min_slots = [] {
    const char* e = std::getenv("GUFO_GROUP_WMMA_MIN_SLOTS");
    return e != nullptr ? std::strtol(e, nullptr, 10) : -1L;
  }();
  // Other quants (two-part inputs) keep the older threshold, so their results
  // are unchanged.
  if (!tile_list || !plain_f16) return GroupWmma(n_slots, n_experts);
  return min_slots < 0 ? n_slots > 0 : n_slots >= min_slots;
}

constexpr int kWmmaStride = 136;  // halves per LDS row (128 + 8 against bank conflicts)

struct WmmaLds {
  _Float16 a[64][kWmmaStride];             // one block of 64 rows
  _Float16 bh[kWmmaTokens][kWmmaStride];   // input hi halves
  _Float16 bl[kWmmaTokens][kWmmaStride];   // input lo halves
  float scale[64];
};

// Unpacks one i4r block (64 code bytes) of row r into a[r]: quarter q's byte
// i holds value 16 q + i (low nibble) and 64 + 16 q + i (high nibble).
__device__ __forceinline__ void StageCodesWmma(WmmaLds& s, const std::uint8_t* codes_row0,
                                               std::size_t row_codes, int b) {
  const int tid = threadIdx.x;
  const int r = tid >> 2, q = tid & 3;
  const u32x4 v = *reinterpret_cast<const u32x4*>(codes_row0 + r * row_codes + b * 64 + q * 16);
  const std::uint32_t w[4] = {v[0], v[1], v[2], v[3]};
  _Float16 lo[16], hi[16];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t byte = (w[k] >> (8 * i)) & 0xFFu;
      lo[4 * k + i] = static_cast<_Float16>(static_cast<int>(byte & 0xFu) - 8);
      hi[4 * k + i] = static_cast<_Float16>(static_cast<int>(byte >> 4) - 8);
    }
  }
  __builtin_memcpy(&s.a[r][16 * q], lo, 32);
  __builtin_memcpy(&s.a[r][64 + 16 * q], hi, 32);
}

// One block's product for this wave's tile, scaled into acc.
__device__ __forceinline__ void BlockWmma(const WmmaLds& s, int wr, int wt, bool split, v8f& acc) {
  const int lane = threadIdx.x & (kWave - 1);
  const int sub = lane & 15, hl = lane >> 4;
  v8f t = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    v16h fa, fh;
    __builtin_memcpy(&fa, &s.a[wr * 16 + sub][kk * 16], 32);
    __builtin_memcpy(&fh, &s.bh[wt * 16 + sub][kk * 16], 32);
    t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fh, t);
    if (split) {
      v16h fl;
      __builtin_memcpy(&fl, &s.bl[wt * 16 + sub][kk * 16], 32);
      t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fl, t);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = fmaf(t[e], s.scale[wr * 16 + 2 * e + hl], acc[e]);
}

// x' = Hn(su_experts * x) per 128-value block, as f16 hi + lo halves: the
// grouped gate+up input, rotated once per token per layer.
__global__ __launch_bounds__(256) void RotateExpertInputKernel(const float* __restrict__ x,
                                                               const float* __restrict__ su,
                                                               _Float16* __restrict__ hi,
                                                               _Float16* __restrict__ lo,
                                                               int n_blocks, int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w >= total) return;
  const int lane = threadIdx.x & (kWave - 1);
  const std::size_t base = static_cast<std::size_t>(w / n_blocks) * n_blocks * 128 + (w % n_blocks) * 128;
  const int b = w % n_blocks;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = x[base + lane + 32 * j] * su[b * 128 + lane + 32 * j];
  Fwht128Wave(v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const _Float16 h = static_cast<_Float16>(v[j]);
    hi[base + lane + 32 * j] = h;
    lo[base + lane + 32 * j] = static_cast<_Float16>(v[j] - static_cast<float>(h));
  }
}

// Gate + up, grouped, on the matrix cores. grid.x = n_experts * (2 ff / 64)
// then the shared-expert range; block r of an expert: tile r / 4, gate/up
// (bit 1), 64-row half (bit 0), as GateUpGroupKernel.
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void GateUpWmmaKernel(GateUpArgs a) {
  __shared__ __attribute__((aligned(16))) WmmaLds s;
  const int tiles = a.ff / 128;
  const int per_expert = tiles * 4;
  const int routed_wgs = per_expert * static_cast<int>(a.n_experts);
  if (static_cast<int>(blockIdx.x) >= routed_wgs) {
    SharedDownRange<kSplitInput>(a, blockIdx.x - routed_wgs, &s.a[0][0], &s.a[1][0]);
    return;
  }
  const int e = blockIdx.x / per_expert;
  const int r = blockIdx.x % per_expert;
  const int tile = r >> 2, which = (r >> 1) & 1, half = r & 1;
  const int off = a.group_offsets[e];
  const int n_mem = a.group_offsets[e + 1] - off;
  if (n_mem == 0) return;
  const int* members = a.group_slots + off;
  const int tid = threadIdx.x;
  const int wave = tid / kWave, lane = tid & (kWave - 1);
  const int wr = wave >> 1, wt = wave & 1;  // 4 row tiles x 2 token tiles
  const int row0 = tile * 128 + half * 64;

  const std::uint8_t* base = which == 0 ? a.gate : a.up;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.ff);
  const std::uint8_t* codes0 = base + (static_cast<std::size_t>(e) * exp_rows + row0) * row_codes;
  const __half* scales0 = reinterpret_cast<const __half*>(base + a.n_experts * exp_rows * row_codes) +
                          (static_cast<std::size_t>(e) * exp_rows + row0) * NB;
  float* part_base = which == 0 ? a.gate_part : a.up_part;
  const std::size_t hidden = static_cast<std::size_t>(NB) * 128;

#pragma unroll 1
  for (int g0 = 0; g0 < n_mem; g0 += kWmmaTokens) {
    v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      if (g0 > 0 || b > 0) __syncthreads();  // the previous block's reads are done
      StageCodesWmma(s, codes0, row_codes, b);
      // Inputs: 32 tokens x 128 values, hi and lo; 16 halves per thread.
      {
        const int t = tid >> 3, c = (tid & 7) * 16;
        const int m = g0 + t;
        u32x4 vh[2] = {u32x4{0, 0, 0, 0}, u32x4{0, 0, 0, 0}}, vl[2] = {vh[0], vh[1]};
        if (m < n_mem) {
          const std::size_t src = static_cast<std::size_t>(members[m] / a.used) * hidden + b * 128 + c;
          vh[0] = *reinterpret_cast<const u32x4*>(a.group_xr_hi + src);
          vh[1] = *reinterpret_cast<const u32x4*>(a.group_xr_hi + src + 8);
          if constexpr (kSplitInput) {
            vl[0] = *reinterpret_cast<const u32x4*>(a.group_xr_lo + src);
            vl[1] = *reinterpret_cast<const u32x4*>(a.group_xr_lo + src + 8);
          }
        }
        __builtin_memcpy(&s.bh[t][c], vh, 32);
        if constexpr (kSplitInput) __builtin_memcpy(&s.bl[t][c], vl, 32);
      }
      if (tid < 64) s.scale[tid] = __half2float(scales0[tid * NB + b]);
      __syncthreads();
      BlockWmma(s, wr, wt, kSplitInput, acc);
    }
    // Store: element e is row wr*16 + 2e + lane/16, token wt*16 + lane%16.
    const int m = g0 + wt * 16 + (lane & 15);
    if (m < n_mem) {
      float* p = part_base + static_cast<std::size_t>(members[m]) * a.ff + row0 + wr * 16 + (lane >> 4);
#pragma unroll
      for (int k = 0; k < 8; ++k) p[2 * k] = acc[k];
    }
  }

  if (!LastArrival(a.group_counters + e * tiles + tile, 4u)) return;
  if (tid >= kWave) return;
  // Finisher as in GateUpMembers: SwiGLU and the down-input rotation per slot.
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    float* gp = a.gate_part + static_cast<std::size_t>(ms) * a.ff + tile * 128;
    const float* up = a.up_part + static_cast<std::size_t>(ms) * a.ff + tile * 128;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g[j] = LoadPartial(gp + lane + 32 * j);
      u[j] = LoadPartial(up + lane + 32 * j);
    }
    Fwht128Wave(g);
    Fwht128Wave(u);
    float h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tile * 128 + lane + 32 * j;
      h[j] = Silu(g[j] * a.sv_gate[i]) * (u[j] * a.sv_up[i]) * a.su_down[i];
    }
    Fwht128Wave(h);
#pragma unroll
    for (int j = 0; j < 4; ++j) gp[lane + 32 * j] = h[j];
  }
}

// Down, grouped, on the matrix cores. grid.x = n_experts * (hidden / 128) * 2.
template <int NB, bool kSplitInput>
__global__ __launch_bounds__(kThreads) void DownWmmaKernel(DownArgs a) {
  __shared__ __attribute__((aligned(16))) WmmaLds s;
  const int tiles = a.hidden / 128;
  const int per_expert = tiles * 2;
  const int e = blockIdx.x / per_expert;
  const int r = blockIdx.x % per_expert;
  const int tile = r >> 1, half = r & 1;
  const int off = a.group_offsets[e];
  const int n_mem = a.group_offsets[e + 1] - off;
  if (n_mem == 0) return;
  const int* members = a.group_slots + off;
  const int tid = threadIdx.x;
  const int wave = tid / kWave, lane = tid & (kWave - 1);
  const int wr = wave >> 1, wt = wave & 1;
  const int row0 = tile * 128 + half * 64;
  constexpr int kIn = NB * 128;

  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.hidden);
  const std::uint8_t* codes0 = a.down + (static_cast<std::size_t>(e) * exp_rows + row0) * row_codes;
  const __half* scales0 = reinterpret_cast<const __half*>(a.down + a.n_experts * exp_rows * row_codes) +
                          (static_cast<std::size_t>(e) * exp_rows + row0) * NB;

#pragma unroll 1
  for (int g0 = 0; g0 < n_mem; g0 += kWmmaTokens) {
    v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      if (g0 > 0 || b > 0) __syncthreads();
      StageCodesWmma(s, codes0, row_codes, b);
      // Inputs (f32 down inputs, already rotated): hi/lo split on the way in.
      {
        const int t = tid >> 3, c = (tid & 7) * 16;
        const int m = g0 + t;
        float v[16];
        if (m < n_mem) {
          const float4* src = reinterpret_cast<const float4*>(
              a.down_in + static_cast<std::size_t>(members[m]) * kIn + b * 128 + c);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 f = src[i];
            v[4 * i] = f.x;
            v[4 * i + 1] = f.y;
            v[4 * i + 2] = f.z;
            v[4 * i + 3] = f.w;
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = 0.0f;
        }
        _Float16 hh[16], ll[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          hh[i] = static_cast<_Float16>(v[i]);
          ll[i] = static_cast<_Float16>(v[i] - static_cast<float>(hh[i]));
        }
        __builtin_memcpy(&s.bh[t][c], hh, 32);
        if constexpr (kSplitInput) __builtin_memcpy(&s.bl[t][c], ll, 32);
      }
      if (tid < 64) s.scale[tid] = __half2float(scales0[tid * NB + b]);
      __syncthreads();
      BlockWmma(s, wr, wt, kSplitInput, acc);
    }
    const int m = g0 + wt * 16 + (lane & 15);
    if (m < n_mem) {
      float* p = a.down_part + static_cast<std::size_t>(members[m]) * a.hidden + row0 + wr * 16 + (lane >> 4);
#pragma unroll
      for (int k = 0; k < 8; ++k) p[2 * k] = acc[k];
    }
  }

  // The combine runs as its own pass (CombineKernel): grouped launches
  // serve many tokens per workgroup, and one arrival per token cost a
  // barrier and an atomic each.
}

// Combine for the grouped launches, after all slots' down outputs are
// written: one wave per (token, 128-row output tile), 8 a workgroup. The same
// arithmetic and order as the last-arriver combine.
__global__ __launch_bounds__(256) void CombineKernel(DownArgs a, int total) {
  const int w = blockIdx.x * 8 + static_cast<int>(threadIdx.x) / kWave;
  if (w >= total) return;
  const int tiles = a.hidden / 128;
  Combine(a, w / tiles, w % tiles);
}

// ---------------------------------------------------------------------------
// Prefill v2: 64-token tiles from a work list, on the matrix cores.
//
// After i4r_group_slots, i4r_prefill_tiles lists every 64-token tile of
// every expert (expert, first slot index). A workgroup takes one tile and a
// 256-row block of the expert's matrix: for gate and up, 128 gate rows and the
// matching 128 up rows (so it also runs the finisher for its 128-row tile,
// with no arrival counters); for down, 256 output rows. Grids come from an
// upper bound on the tile count (n_experts + slots / 64); workgroups past the
// listed tiles exit at once.
//
// Single-pass f16: the 4-bit codes and their block scale are decoded to f16
// ((code - 8) * scale, rounded) straight into matrix fragments, the inputs are
// f16, products accumulate in f32 (wave32 16x16x16 WMMA). Each wave owns two
// 16-row tiles and the four 16-token tiles of the workgroup.
// ---------------------------------------------------------------------------
constexpr int kTileTokens = 64;
constexpr int kTileRows = 256;
constexpr int kBStride = 136;  // halves per staged token row (128 + 8)

struct PrefillLds {
  _Float16 b[2][kTileTokens][kBStride];  // double-buffered input blocks
};

// Sixteen f16 weights (one K16 step of one row) from 16 code bytes: the low
// nibbles (values 16q..16q+15 of the block) or the high nibbles (64+16q..).
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale2) {
  const half2_t bias = AsHalf2(0x64086408u);  // 1032 = 1024 + 8
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
    // One byte permute builds each f16 pair: the nibble bytes b0, b1 (or b2,
    // b3) of t as the low bytes and 0x64 (from the first operand) as the high
    // bytes, i.e. (1024 + code) in each half.
    const std::uint32_t p01 = __builtin_amdgcn_perm(0x64646464u, t, 0x04010400u);
    const std::uint32_t p23 = __builtin_amdgcn_perm(0x64646464u, t, 0x04030402u);
    h[2 * k] = (AsHalf2(p01) - bias) * scale2;
    h[2 * k + 1] = (AsHalf2(p23) - bias) * scale2;
  }
  return f;
}

// This lane's codes and block scales of block b for the wave's two row
// tiles (codes_row[i]: row tile i's row for this lane).
template <int RT>
__device__ __forceinline__ void LoadBlockCodes(const std::uint8_t* const codes_row[RT],
                                               const __half* const scale_row[RT], int b,
                                               u32x4 (&c)[RT][4], half2_t (&sc)[RT]) {
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    // Ordinary (cached) loads, not non-temporal: the four 16-byte loads of a
    // row's 64 bytes, and the next block's 64 bytes, share cache lines; with
    // non-temporal loads the lines were refetched (gate+up 8.4 -> 6.3 ms,
    // down 5.5 -> 3.7 ms per layer at a 2,304-token chunk on gfx1151).
#pragma unroll
    for (int q = 0; q < 4; ++q) c[i][q] = *reinterpret_cast<const u32x4*>(codes_row[i] + b * 64 + q * 16);
    const _Float16 s1 = __builtin_bit_cast(_Float16, scale_row[i][b]);
    sc[i] = half2_t{s1, s1};
  }
}

// acc += a * b on the matrix cores (wave32 16x16x16 f16 in, f32 accumulate),
// written as assembly on 32-bit words. Through the builtin, an A operand
// decoded in registers was rebuilt before every instruction with a no-op
// shift and 16-bit move per register (true16 lowering on gfx1151): 32 extra
// vector instructions per K16 step in the prefill expert kernels, about a
// third of their vector work. Same instruction, same results. No operand here
// is the result of the instruction before it, the case the hardware needs a
// wait for.
__device__ __forceinline__ void WmmaF16(v8f& acc, const v16h& a, const v16h& b) {
  using u32x8 = __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
      : "+v"(acc)
      : "v"(__builtin_bit_cast(u32x8, a)), "v"(__builtin_bit_cast(u32x8, b)));
}

// One 128-value block from staged input buffer `buf`: this wave's two row
// tiles against the four token tiles.
// RT row tiles x (8 / RT) token tiles per wave, token tiles from tbase.
template <int RT>
__device__ __forceinline__ void PrefillBlock(const PrefillLds& s, int buf, const u32x4 (&c)[RT][4],
                                             const half2_t (&sc)[RT], int tbase,
                                             v8f (&acc)[RT][8 / RT], int n_groups = 8) {
  constexpr int TT = 8 / RT;
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    // Token tiles at or past n_groups (uniform: the work item's filled
    // 16-token tiles) hold no tokens and get no matrix work.
    v16h fa[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) fa[i] = DecodeK16(c[i][kk & 3], kk >= 4, sc[i]);
#pragma unroll
    for (int j = 0; j < TT; ++j) {
      if (tbase + j >= n_groups) break;
      v16h fb;
      __builtin_memcpy(&fb, &s.b[buf][(tbase + j) * 16 + (lane & 15)][kk * 16], 32);
#pragma unroll
      for (int i = 0; i < RT; ++i) WmmaF16(acc[i][j], fa[i], fb);
    }
  }
}

// EXPERIMENTAL: GUFO_PREFILL_RT=4 runs the prefill expert kernels with four
// row tiles x two token tiles per wave instead of two x four (tile-shape
// sweep). Read once.
inline bool PrefillFourRowTiles() {
  static const bool v = [] {
    const char* e = std::getenv("GUFO_PREFILL_RT");
    return e != nullptr && e[0] == '4';
  }();
  return v;
}

__global__ void BuildTilesKernel(const std::int32_t* __restrict__ offsets, int n_experts,
                                 int2* __restrict__ items, std::int32_t* __restrict__ n_items) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int k = 0;
  for (int e = 0; e < n_experts; ++e)
    for (int s = offsets[e]; s < offsets[e + 1]; s += kTileTokens) items[k++] = make_int2(e, s);
  *n_items = k;
}

// Gate + up, prefill v2. grid.x = (ff / 128) * max_items.
template <int NB, int RT>
__global__ __launch_bounds__(kThreads) void GateUpPrefillKernel(GateUpArgs a) {
  __shared__ __attribute__((aligned(16))) PrefillLds s;
  const int tiles = a.ff / 128;
  const int routed_wgs = tiles * a.group_max_items;
  if (static_cast<int>(blockIdx.x) >= routed_wgs) {  // the shared-expert down range
    SharedDownRange<true>(a, blockIdx.x - routed_wgs, &s.b[0][0][0], &s.b[0][1][0]);
    return;
  }
  const int item = blockIdx.x / tiles;
  const int tile = blockIdx.x % tiles;
  if (item >= *a.group_n_items) return;
  const int2 it = static_cast<const int2*>(a.group_items)[item];
  const int e = it.x, first = it.y;
  const int end = min(first + kTileTokens, a.group_offsets[e + 1]);
  const int n_tok = end - first;
  const int n_groups = __builtin_amdgcn_readfirstlane((n_tok + 15) / 16);
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.ff);
  // Wave layout: RT row tiles x TT token tiles (RT = 2: wave w has row tiles
  // 2w, 2w+1 and all four token tiles; RT = 4: row tiles 4(w/2).. and token
  // tiles 2(w%2)..). Rows 0-127 are gate, 128-255 up.
  constexpr int TT = 8 / RT;
  const int wr = RT == 2 ? wave : wave >> 1;
  const int tbase = RT == 2 ? 0 : (wave & 1) * 2;
  const std::uint8_t* codes_row[RT];
  const __half* scale_row[RT];
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    const int r256 = (RT * wr + i) * 16 + (lane & 15);
    const std::uint8_t* base = r256 < 128 ? a.gate : a.up;
    const std::size_t row = static_cast<std::size_t>(e) * exp_rows + tile * 128 + (r256 & 127);
    codes_row[i] = base + row * row_codes;
    scale_row[i] = reinterpret_cast<const __half*>(base + a.n_experts * exp_rows * row_codes) + row * NB;
  }
  v8f acc[RT][TT];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int j = 0; j < TT; ++j) acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int hidden = NB * 128;
  // Pipelined over the 128-value blocks: block b + 1's codes and inputs are
  // fetched into registers while block b multiplies, then the inputs go to
  // the other LDS buffer; one barrier per block.
  const int st = tid >> 2, sc0 = (tid & 3) * 32;
  const std::size_t x_row =
      st < n_tok ? static_cast<std::size_t>(a.group_slots[first + st] / a.used) * hidden : 0;
  const auto fetch_x = [&](int b, u32x4 (&v)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = u32x4{0, 0, 0, 0};
    if (st < n_tok) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        v[q] = *reinterpret_cast<const u32x4*>(a.group_xr_hi + x_row + b * 128 + sc0 + 8 * q);
    }
  };
  u32x4 c[RT][4], cn[RT == 2 ? 2 : 1][4];
  half2_t sc[RT], scn[RT == 2 ? 2 : 1];
  u32x4 xv[4];
  LoadBlockCodes<RT>(codes_row, scale_row, 0, c, sc);
  fetch_x(0, xv);
  __builtin_memcpy(&s.b[0][st][sc0], xv, 64);
  __syncthreads();
#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const bool more = b + 1 < NB;
    if (more) {
      // Codes are prefetched only with two row tiles a wave (registers).
      if constexpr (RT == 2) LoadBlockCodes<2>(codes_row, scale_row, b + 1, cn, scn);
      fetch_x(b + 1, xv);
    }
    if constexpr (RT != 2) {
      if (b > 0) LoadBlockCodes<RT>(codes_row, scale_row, b, c, sc);
    }
    PrefillBlock<RT>(s, b & 1, c, sc, tbase, acc, n_groups);
    if (more) {
      __builtin_memcpy(&s.b[(b + 1) & 1][st][sc0], xv, 64);
      if constexpr (RT == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sc[i] = scn[i];
#pragma unroll
          for (int q = 0; q < 4; ++q) c[i][q] = cn[i][q];
        }
      }
    }
    __syncthreads();
  }
  // The workgroup holds all 128 gate and 128 up rows of its tile for its
  // tokens; the finisher needs them per token. They pass through the input
  // buffers' LDS (free after the loop's last barrier), 32 tokens at a time,
  // instead of a store to global scratch and coherent reloads (about 0.2 GB
  // of traffic per layer at 1,800 prompt tokens). Same f32 values, same
  // finisher arithmetic. Element k of lane l is row 2k + l/16 of its row
  // tile, token l%16.
  constexpr int kPartStride = 260;  // floats per token row (256 + 4)
  static_assert(32 * kPartStride * sizeof(float) <= sizeof(PrefillLds));
  float(*xs)[kPartStride] = reinterpret_cast<float(*)[kPartStride]>(&s.b[0][0][0]);
#pragma unroll 1
  for (int half = 0; half * 32 < n_tok; ++half) {
    if (half > 0) __syncthreads();  // the first half's finisher reads are done
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      const int r256 = (RT * wr + i) * 16 + (lane >> 4);
#pragma unroll
      for (int j = 0; j < TT; ++j) {
        if (((tbase + j) >> 1) != half) continue;  // uniform: this tile's half
        const int t = ((tbase + j) & 1) * 16 + (lane & 15);
#pragma unroll
        for (int k = 0; k < 8; ++k) xs[t][r256 + 2 * k] = acc[i][j][k];
      }
    }
    __syncthreads();
    // Finisher for the 128-row tile of each token (4 tokens per wave).
    const int n_half = min(32, n_tok - 32 * half);
#pragma unroll 1
    for (int t = wave; t < n_half; t += kThreads / kWave) {
      const int ms = a.group_slots[first + 32 * half + t];
      float* gp = a.gate_part + static_cast<std::size_t>(ms) * a.ff + tile * 128;
      float g[4], u[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        g[j] = xs[t][lane + 32 * j];
        u[j] = xs[t][128 + lane + 32 * j];
      }
      Fwht128Wave(g);
      Fwht128Wave(u);
      float h[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = tile * 128 + lane + 32 * j;
        h[j] = Silu(g[j] * a.sv_gate[i]) * (u[j] * a.sv_up[i]) * a.su_down[i];
      }
      Fwht128Wave(h);
#pragma unroll
      for (int j = 0; j < 4; ++j) gp[lane + 32 * j] = h[j];
    }
  }
}

// Down, prefill v2. grid.x = (hidden / 256) * max_items. Writes each slot's
// output; CombineKernel follows.
template <int NB, int RT>
__global__ __launch_bounds__(kThreads) void DownPrefillKernel(DownArgs a) {
  __shared__ __attribute__((aligned(16))) PrefillLds s;
  const int tiles = a.hidden / kTileRows;
  const int item = blockIdx.x / tiles;
  const int tile = blockIdx.x % tiles;
  if (item >= *a.group_n_items) return;
  const int2 it = static_cast<const int2*>(a.group_items)[item];
  const int e = it.x, first = it.y;
  const int end = min(first + kTileTokens, a.group_offsets[e + 1]);
  const int n_tok = end - first;
  const int n_groups = __builtin_amdgcn_readfirstlane((n_tok + 15) / 16);
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  constexpr int kIn = NB * 128;
  const std::size_t row_codes = static_cast<std::size_t>(NB) * 64;
  const std::size_t exp_rows = static_cast<std::size_t>(a.hidden);
  constexpr int TT = 8 / RT;
  const int wr = RT == 2 ? wave : wave >> 1;
  const int tbase = RT == 2 ? 0 : (wave & 1) * 2;
  const std::uint8_t* codes_row[RT];
  const __half* scale_row[RT];
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    const std::size_t row = static_cast<std::size_t>(e) * exp_rows + tile * kTileRows +
                            (RT * wr + i) * 16 + (lane & 15);
    codes_row[i] = a.down + row * row_codes;
    scale_row[i] = reinterpret_cast<const __half*>(a.down + a.n_experts * exp_rows * row_codes) + row * NB;
  }
  v8f acc[RT][TT];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int j = 0; j < TT; ++j) acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  // Pipelined as in GateUpPrefillKernel; the f32 down inputs are rounded to
  // f16 on their way into LDS.
  const int st = tid >> 2, sc0 = (tid & 3) * 32;
  const float* din_row =
      st < n_tok ? a.down_in + static_cast<std::size_t>(a.group_slots[first + st]) * kIn : nullptr;
  const auto fetch_x = [&](int b, float4 (&v)[8]) {
#pragma unroll
    for (int q = 0; q < 8; ++q) v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (din_row != nullptr) {
      const float4* src = reinterpret_cast<const float4*>(din_row + b * 128 + sc0);
#pragma unroll
      for (int q = 0; q < 8; ++q) v[q] = src[q];
    }
  };
  const auto store_x = [&](int buf, const float4 (&v)[8]) {
    _Float16 hv[32];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      hv[4 * q] = static_cast<_Float16>(v[q].x);
      hv[4 * q + 1] = static_cast<_Float16>(v[q].y);
      hv[4 * q + 2] = static_cast<_Float16>(v[q].z);
      hv[4 * q + 3] = static_cast<_Float16>(v[q].w);
    }
    __builtin_memcpy(&s.b[buf][st][sc0], hv, 64);
  };
  u32x4 c[RT][4], cn[RT == 2 ? 2 : 1][4];
  half2_t sc[RT], scn[RT == 2 ? 2 : 1];
  float4 xv[8];
  LoadBlockCodes<RT>(codes_row, scale_row, 0, c, sc);
  fetch_x(0, xv);
  store_x(0, xv);
  __syncthreads();
#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const bool more = b + 1 < NB;
    if (more) {
      // Codes are prefetched only with two row tiles a wave (registers).
      if constexpr (RT == 2) LoadBlockCodes<2>(codes_row, scale_row, b + 1, cn, scn);
      fetch_x(b + 1, xv);
    }
    if constexpr (RT != 2) {
      if (b > 0) LoadBlockCodes<RT>(codes_row, scale_row, b, c, sc);
    }
    PrefillBlock<RT>(s, b & 1, c, sc, tbase, acc, n_groups);
    if (more) {
      store_x((b + 1) & 1, xv);
      if constexpr (RT == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sc[i] = scn[i];
#pragma unroll
          for (int q = 0; q < 4; ++q) c[i][q] = cn[i][q];
        }
      }
    }
    __syncthreads();
  }
  if (a.hgn_bf16) {
    // Spec 4.4.4 point 1: the slot outputs are stored as bf16 (rotated
    // basis). Lanes l and l ^ 16 hold rows 2k and 2k + 1 of one token: they
    // swap, and each stores four bf16 pairs (lanes < 16 k = 0..3, the
    // others k = 4..7) as 32-bit words.
    auto* part16 = reinterpret_cast<std::uint16_t*>(a.down_part);
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      const int r0 = tile * kTileRows + (RT * wr + i) * 16;
#pragma unroll
      for (int j = 0; j < TT; ++j) {
        const int t = (tbase + j) * 16 + (lane & 15);
        std::uint32_t mine[8], other[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          mine[k] = __float_as_uint(HgnBf16(acc[i][j][k])) >> 16;
          other[k] = static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(mine[k]), 16, kWave));
        }
        if (t >= n_tok) continue;
        std::uint16_t* p = part16 + static_cast<std::size_t>(a.group_slots[first + t]) * a.hidden + r0;
        const bool hi = lane >= 16;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int k = hi ? kk + 4 : kk;
          // row 2k from the low lane, 2k + 1 from the high lane
          const std::uint32_t lo_v = hi ? other[k] : mine[k];
          const std::uint32_t hi_v = hi ? mine[k] : other[k];
          *reinterpret_cast<std::uint32_t*>(p + 2 * k) = lo_v | (hi_v << 16);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    const int r = tile * kTileRows + (RT * wr + i) * 16 + (lane >> 4);
#pragma unroll
    for (int j = 0; j < TT; ++j) {
      const int t = (tbase + j) * 16 + (lane & 15);
      if (t >= n_tok) continue;
      float* p = a.down_part + static_cast<std::size_t>(a.group_slots[first + t]) * a.hidden + r;
#pragma unroll
      for (int k = 0; k < 8; ++k) p[2 * k] = acc[i][j][k];
    }
  }
}

// ---------------------------------------------------------------------------
// Slot grouping for prefill: offsets[e + 1] counts the slots that selected
// expert e, an exclusive scan turns counts into offsets, and a scatter writes
// each slot at its expert's cursor. The order within an expert depends on
// the atomics, but each slot's result does not depend on that order.
// ---------------------------------------------------------------------------
__global__ void GroupCountKernel(const std::int32_t* __restrict__ ids, int n_slots,
                                 std::int32_t* __restrict__ offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots) atomicAdd(&offsets[ids[i] + 1], 1);
}

__global__ void GroupScanKernel(std::int32_t* __restrict__ offsets,
                                std::int32_t* __restrict__ cursor, int n_experts) {
  if (threadIdx.x != 0) return;
  std::int32_t run = 0;
  for (int e = 0; e < n_experts; ++e) {
    cursor[e] = run;
    run += offsets[e + 1];
    offsets[e + 1] = run;
  }
  offsets[0] = 0;
}

__global__ void GroupScatterKernel(const std::int32_t* __restrict__ ids, int n_slots,
                                   std::int32_t* __restrict__ cursor,
                                   std::int32_t* __restrict__ slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots) slots[atomicAdd(&cursor[ids[i]], 1)] = i;
}

// ---------------------------------------------------------------------------
// Load-time repack: interleaved 66-byte blocks -> codes region + scales
// region, for a whole [n_experts x rows] tensor. One thread per block.
// ---------------------------------------------------------------------------
__global__ void RepackKernel(const std::uint8_t* __restrict__ src,
                             std::uint8_t* __restrict__ dst,
                             std::size_t n_blocks) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_blocks) return;
  const std::uint8_t* b = src + i * 66;
  std::uint8_t* codes = dst + i * 64;
#pragma unroll
  for (int k = 0; k < 64; ++k) codes[k] = b[k];
  std::uint8_t* scales = dst + n_blocks * 64 + i * 2;
  scales[0] = b[64];
  scales[1] = b[65];
}

__global__ void RepackQ8Kernel(const std::uint8_t* __restrict__ src,
                               std::uint8_t* __restrict__ dst,
                               std::size_t n_blocks) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_blocks) return;
  const std::uint8_t* b = src + i * 34;
  std::uint8_t* codes = dst + i * 32;
#pragma unroll
  for (int k = 0; k < 32; ++k) codes[k] = b[2 + k];
  std::uint8_t* scales = dst + n_blocks * 32 + i * 2;
  scales[0] = b[0];
  scales[1] = b[1];
}

}  // namespace fused
}  // namespace quant
}  // namespace gufo

namespace {
using gufo::quant::fused::kThreads;

}  // namespace

extern "C" {

bool i4r_fused_gate_up(const I4rGateUpArgs* args, int n_slots, hipStream_t stream) {
  const I4rGateUpArgs& a = *args;
  if (a.ff % 128 != 0 || a.hidden % 128 != 0 || n_slots <= 0 || a.used <= 0 ||
      n_slots != a.n_tokens * a.used)
    return false;
  unsigned shared_wgs = 0;  // the shared-expert down range after the routed workgroups
  if (a.shared_down != nullptr) {
    if (a.shared_ff % 128 != 0 || a.shared_ff <= 0)
      return false;
    shared_wgs = static_cast<unsigned>(a.n_tokens) * (a.hidden / 128u) * (a.shared_ff / 128u);
  }
  unsigned wgs = static_cast<unsigned>(n_slots) * (2u * a.ff / 64u) + shared_wgs;
  const bool group = a.group_offsets != nullptr;
  const bool wmma =
      group && gufo::quant::fused::GroupWmmaLaunch(n_slots, static_cast<int>(a.n_experts),
                                                   a.group_items != nullptr, a.plain_f16 != 0);
  if (wmma && (a.group_xr_hi == nullptr || (!a.plain_f16 && a.group_xr_lo == nullptr)))
    return false;
  // Prefill v2 (tile work list, single-pass f16) when the work list is given.
  const bool v2 = wmma && a.group_items != nullptr;
  const bool rt4 = gufo::quant::fused::PrefillFourRowTiles();
  const dim3 v2_grid(static_cast<unsigned>(a.ff / 128) * static_cast<unsigned>(a.group_max_items) +
                     shared_wgs);
  if (group) wgs = static_cast<unsigned>(a.n_experts) * (2u * a.ff / 64u) + shared_wgs;
  const dim3 grid(wgs);
  const bool share = !group && gufo::quant::fused::ShareExperts(a.n_tokens, n_slots);
  switch (a.hidden / 128) {
#define GUFO_I4R_CASE(nb)                                                    \
  case nb:                                                                   \
    if (v2)                                                                  \
      (rt4 ? gufo::quant::fused::GateUpPrefillKernel<nb, 4>                     \
           : gufo::quant::fused::GateUpPrefillKernel<nb, 2>)<<<v2_grid, kThreads, 0, stream>>>(a); \
    else if (group && wmma && a.plain_f16)                                   \
      gufo::quant::fused::GateUpWmmaKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (group && wmma)                                                  \
      gufo::quant::fused::GateUpWmmaKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (group && a.plain_f16)                                           \
      gufo::quant::fused::GateUpGroupKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (group)                                                          \
      gufo::quant::fused::GateUpGroupKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (share && a.plain_f16)                                           \
      gufo::quant::fused::GateUpShareKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (share)                                                          \
      gufo::quant::fused::GateUpShareKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (a.plain_f16)                                                    \
      gufo::quant::fused::GateUpKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else                                                                     \
      gufo::quant::fused::GateUpKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    return true;
    GUFO_I4R_CASE(1)
    GUFO_I4R_CASE(2)
    GUFO_I4R_CASE(4)
    GUFO_I4R_CASE(5)
    GUFO_I4R_CASE(8)
    GUFO_I4R_CASE(16)
    GUFO_I4R_CASE(20)
    GUFO_I4R_CASE(32)
#undef GUFO_I4R_CASE
    default:
      return false;
  }
}

bool i4r_fused_down(const I4rDownArgs* args, int n_tokens, hipStream_t stream) {
  I4rDownArgs a = *args;
  if (a.ff % 128 != 0 || a.hidden % 128 != 0 || n_tokens <= 0) return false;
  const bool group = a.group_offsets != nullptr;
  const bool wmma = group && gufo::quant::fused::GroupWmmaLaunch(n_tokens * a.used,
                                                                 static_cast<int>(a.n_experts),
                                                                 a.group_items != nullptr, a.plain_f16 != 0);
  const dim3 grid(group ? static_cast<unsigned>(a.n_experts) * (a.hidden / 128u) * 2u
                        : static_cast<unsigned>(n_tokens) * (a.hidden / 128u) * a.used * 2u);
  const bool share = !group && gufo::quant::fused::ShareExperts(n_tokens, n_tokens * a.used);
  const bool v2 = wmma && a.group_items != nullptr;
  // Only the prompt-pass kernels store bf16 slot outputs; the combine must
  // read what the launched down kernel wrote.
  if (!v2) a.hgn_bf16 = 0;
  const bool rt4 = gufo::quant::fused::PrefillFourRowTiles();
  const dim3 v2_grid(static_cast<unsigned>(a.hidden / 256) * static_cast<unsigned>(a.group_max_items));
  switch (a.ff / 128) {
#define GUFO_I4R_CASE(nb)                                                    \
  case nb:                                                                   \
    if (v2)                                                                  \
      (rt4 ? gufo::quant::fused::DownPrefillKernel<nb, 4>                       \
           : gufo::quant::fused::DownPrefillKernel<nb, 2>)<<<v2_grid, kThreads, 0, stream>>>(a); \
    else if (group && wmma && a.plain_f16)                                   \
      gufo::quant::fused::DownWmmaKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (group && wmma)                                                  \
      gufo::quant::fused::DownWmmaKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (group && a.plain_f16)                                           \
      gufo::quant::fused::DownGroupKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (group)                                                          \
      gufo::quant::fused::DownGroupKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (share && a.plain_f16)                                           \
      gufo::quant::fused::DownShareKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else if (share)                                                          \
      gufo::quant::fused::DownShareKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    else if (a.plain_f16)                                                    \
      gufo::quant::fused::DownKernel<nb, false><<<grid, kThreads, 0, stream>>>(a); \
    else                                                                     \
      gufo::quant::fused::DownKernel<nb, true><<<grid, kThreads, 0, stream>>>(a); \
    if (group) {                                                             \
      const int total = n_tokens * static_cast<int>(a.hidden / 128);         \
      gufo::quant::fused::CombineKernel<<<(total + 7) / 8, 256, 0, stream>>>(a, total); \
    }                                                                        \
    return hipGetLastError() == hipSuccess;
    GUFO_I4R_CASE(1)
    GUFO_I4R_CASE(2)
    GUFO_I4R_CASE(4)
    GUFO_I4R_CASE(5)
    GUFO_I4R_CASE(8)
    GUFO_I4R_CASE(10)
    GUFO_I4R_CASE(16)
#undef GUFO_I4R_CASE
    default:
      return false;
  }
}

bool i4r_rotate_expert_input(const float* x, const float* su, std::uint16_t* hi,
                             std::uint16_t* lo, int n_tokens, int hidden, hipStream_t stream) {
  if (n_tokens <= 0 || hidden <= 0 || hidden % 128 != 0) return false;
  const int total = n_tokens * (hidden / 128);
  gufo::quant::fused::RotateExpertInputKernel<<<static_cast<unsigned>((total + 7) / 8), 256, 0,
                                                stream>>>(
      x, su, reinterpret_cast<_Float16*>(hi), reinterpret_cast<_Float16*>(lo), hidden / 128, total);
  return hipGetLastError() == hipSuccess;
}

bool i4r_prefill_tiles(const std::int32_t* offsets, int n_experts, void* items,
                       std::int32_t* n_items, hipStream_t stream) {
  gufo::quant::fused::BuildTilesKernel<<<1, 32, 0, stream>>>(offsets, n_experts,
                                                             static_cast<int2*>(items), n_items);
  return hipGetLastError() == hipSuccess;
}

int i4r_prefill_max_tiles(int n_slots, int n_experts) {
  return n_experts + (n_slots + gufo::quant::fused::kTileTokens - 1) / gufo::quant::fused::kTileTokens;
}

bool i4r_group_slots(const std::int32_t* ids, int n_slots, int n_experts,
                     std::int32_t* offsets, std::int32_t* cursor, std::int32_t* slots,
                     hipStream_t stream) {
  if (n_slots <= 0 || n_experts <= 0) return false;
  if (hipMemsetAsync(offsets, 0, (static_cast<std::size_t>(n_experts) + 1) * sizeof(std::int32_t),
                     stream) != hipSuccess)
    return false;
  const unsigned blocks = static_cast<unsigned>((n_slots + 255) / 256);
  gufo::quant::fused::GroupCountKernel<<<blocks, 256, 0, stream>>>(ids, n_slots, offsets);
  gufo::quant::fused::GroupScanKernel<<<1, 32, 0, stream>>>(offsets, cursor, n_experts);
  gufo::quant::fused::GroupScatterKernel<<<blocks, 256, 0, stream>>>(ids, n_slots, cursor, slots);
  return hipGetLastError() == hipSuccess;
}

bool i4r_repack_q8_split(const std::uint8_t* src, std::uint8_t* dst,
                         std::size_t n_blocks, hipStream_t stream) {
  if (n_blocks == 0) return true;
  const unsigned threads = 256;
  const unsigned blocks = static_cast<unsigned>((n_blocks + threads - 1) / threads);
  gufo::quant::fused::RepackQ8Kernel<<<blocks, threads, 0, stream>>>(src, dst, n_blocks);
  return hipGetLastError() == hipSuccess;
}

bool i4r_repack_split(const std::uint8_t* src, std::uint8_t* dst,
                      std::size_t n_blocks, hipStream_t stream) {
  if (n_blocks == 0) return true;
  const unsigned threads = 256;
  const unsigned blocks = static_cast<unsigned>((n_blocks + threads - 1) / threads);
  gufo::quant::fused::RepackKernel<<<blocks, threads, 0, stream>>>(src, dst, n_blocks);
  return hipGetLastError() == hipSuccess;
}

}  // extern "C"
