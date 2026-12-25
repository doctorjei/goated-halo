#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

// After the published i4r expert decode specification,
// https://github.com/doctorjei/i4r-expert-decode-halogen.
//
// A workgroup of 256 lanes owns 64 output rows of one expert; four lanes
// share a row, one 16-byte quarter of each 64-byte code block each. The last
// workgroup to arrive at a 128-row tile (arrival counters, reset by it)
// finishes the tile in one wave: the Hadamard rotations, SwiGLU, and for down
// the combine over the token's experts and the gated shared expert. In a
// batch of 2..32 tokens the first slot that selected an expert loads its codes
// once and applies them to every token that selected it.

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kMaxMembers = 32;
constexpr int kMaxScanSlots = 256;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// Orthonormal 128-point Walsh-Hadamard transform over one wave: lane l holds
// v[j] = block[l + 32 j].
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
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = (a + c) * kInvSqrt128;
  v[2] = (a - c) * kInvSqrt128;
  v[1] = (b + d) * kInvSqrt128;
  v[3] = (b - d) * kInvSqrt128;
}

__device__ __forceinline__ float At(const __half* v, int i) {
  return __half2float(v[i]);
}

// Input value v goes to LDS at [x0, x2, x1, x3] within its group of four, so
// each code pair of a word meets one aligned half2.
__device__ __forceinline__ void Stage(_Float16* xs, int v, float x) {
  const int i = v & 3;
  xs[(v & ~3) | ((i & 1) << 1) | (i >> 1)] = static_cast<_Float16>(x);
}

// Goat experts (goat_format.hpp) keep a gain and an offset per group of kGroup
// weights, where I4R7S keeps a scale per 128. With g and o a group's gain and
// offset times their masters, a weight is g * (code - 8) + (8 g - o): the
// centered codes the kernels multiply already, and a bias on the group's
// input sum. kGroup is 0 for I4R7S.
template<int NB, int kGroup>
struct GoatRow {
  static_assert(NB % 2 == 0, "a master pair covers two blocks of a row");
  static constexpr int kGroups = 128 / kGroup;  // a block
  const std::uint8_t* codes;
  const std::uint8_t* pairs;
  const __half* masters;
  __device__ GoatRow(const std::uint8_t* base, const std::uint8_t* const* table,
                     std::uint32_t rows, int expert, int row) {
    constexpr std::size_t kPairBytes = NB * kGroups / 2 * 3;
    constexpr std::size_t kRowBytes = NB * 64 + kPairBytes + NB * 2;
    const std::uint8_t* slab =
        table != nullptr
            ? table[expert]
            : base + static_cast<std::size_t>(expert) * rows * kRowBytes;
    const auto r = static_cast<std::size_t>(row);
    codes = slab + r * NB * 64;
    pairs = slab + std::size_t{rows} * NB * 64 + r * kPairBytes;
    masters = reinterpret_cast<const __half*>(
                  slab + std::size_t{rows} * (NB * 64 + kPairBytes)) +
              r * NB;
  }
  // Scale and bias of group g of block b.
  __device__ __forceinline__ void Load(int b, int g, float& scale,
                                       float& bias) const {
    const int i = b * kGroups + g;
    const std::uint8_t* p = pairs + i / 2 * 3;
    const std::uint32_t pair = (i & 1) != 0
                                   ? (p[1] >> 4) | (std::uint32_t{p[2]} << 4)
                                   : p[0] | ((std::uint32_t{p[1]} & 0xFu) << 8);
    const __half* m = masters + b / 2 * 2;
    scale = __half2float(m[0]) * static_cast<float>(pair & 63u);
    bias = 8.0f * scale - __half2float(m[1]) * static_cast<float>(pair >> 6);
  }
};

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

// True, uniformly, in the last workgroup to arrive; it resets the counter.
__device__ __forceinline__ bool LastArrival(unsigned* counter,
                                            unsigned expected) {
  __shared__ unsigned last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(counter, 1u) == expected - 1u;
    if (last)
      atomicExch(counter, 0u);
  }
  __syncthreads();
  const bool is_last = last != 0u;
  if (is_last)
    __threadfence();
  return is_last;
}

// A partial another workgroup wrote.
__device__ __forceinline__ float LoadPartial(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The slots of the batch that selected this slot's expert, in slot order and
// starting with this slot; 0 when an earlier slot owns the expert. Without
// sharing (one token, or more than 32) every slot owns itself.
__device__ __forceinline__ int ExpertMembers(const std::int32_t* ids, int slot,
                                             int n_slots, int n_tokens,
                                             int* members) {
  __shared__ int count;
  __shared__ int wave_count[kThreads / kWave];
  if (n_tokens == 1 || n_tokens > kMaxMembers || n_slots > kMaxScanSlots) {
    if (threadIdx.x == 0)
      members[0] = slot;
    __syncthreads();
    return 1;
  }
  const int j = static_cast<int>(threadIdx.x);
  const bool match = j < n_slots && ids[j] == ids[slot];
  if (__syncthreads_or(match && j < slot))
    return 0;
  const unsigned long long ballot = __ballot(match);
  const int lane = j & (kWave - 1), wave = j / kWave;
  if (lane == 0)
    wave_count[wave] = __popcll(ballot);
  __syncthreads();
  int offset = 0;
  for (int w = 0; w < wave; ++w)
    offset += wave_count[w];
  if (match)
    members[offset + __popcll(ballot & ((1ull << lane) - 1ull))] = j;
  if (j == 0) {
    int total = 0;
    for (int w = 0; w < kThreads / kWave; ++w)
      total += wave_count[w];
    count = total;
  }
  __syncthreads();
  return count;
}

// Codes then scales of row `row` of expert `expert`. Each expert is one
// slab (I4R7S): its rows' codes, then its rows' f16 scales. The slab is at
// table[expert] when the experts are streamed, else at expert * slab bytes.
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

template<int NB, int kGroup>
struct ExpertRowOf {
  using type = GoatRow<NB, kGroup>;
};
template<int NB>
struct ExpertRowOf<NB, 0> {
  using type = Row<NB>;
};
template<int NB, int kGroup>
using ExpertRow = typename ExpertRowOf<NB, kGroup>::type;

// DotQuarter with a scale for each half of the block.
__device__ __forceinline__ float DotQuarter2(u32x4 codes, const _Float16* xs,
                                             int q, float lo_scale,
                                             float hi_scale) {
  const half2_t bias = AsHalf2(0x64086408u);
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

// What lane q of a Goat row needs besides its codes: the scales of its two
// quarters of every block, and the bias of values 32q.. to 32q + 31.
template<int NB>
struct GoatLane {
  float lo[NB], hi[NB], bias[NB];
  template<int kGroup>
  __device__ __forceinline__ void Load(const GoatRow<NB, kGroup>& w, int q) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      float unused;
      w.Load(b, 16 * q / kGroup, lo[b], unused);
      w.Load(b, (64 + 16 * q) / kGroup, hi[b], unused);
      w.Load(b, 32 * q / kGroup, unused, bias[b]);
    }
  }
};

// RowDot of a Goat row; sums[4 b + j] is the sum of the staged input's
// values 32 j.. of block b.
template<int NB>
__device__ __forceinline__ float GoatRowDot(const u32x4 (&c)[NB],
                                            const GoatLane<NB>& w,
                                            const _Float16* xs,
                                            const float* sums, int q) {
  float acc = 0.0f;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    acc += DotQuarter2(c[b], xs + b * 128, q, w.lo[b], w.hi[b]);
    acc = fmaf(sums[4 * b + q], w.bias[b], acc);
  }
  acc += __shfl_xor(acc, 1, kWave);
  return acc + __shfl_xor(acc, 2, kWave);
}

// Dot of this lane's quarters of a row with the staged input, summed over
// the four lanes of the row.
template<int NB>
__device__ __forceinline__ float RowDot(const u32x4 (&c)[NB], const __half* s,
                                        const _Float16* xs, int q) {
  float acc = 0.0f;
#pragma unroll
  for (int b = 0; b < NB; ++b)
    acc = fmaf(DotQuarter(c[b], xs + b * 128, q), __half2float(s[b]), acc);
  acc += __shfl_xor(acc, 1, kWave);
  return acc + __shfl_xor(acc, 2, kWave);
}

// grid.x = slots * (ff / 128) * 4: per slot and 128-row tile, gate and up
// (bit 1) times the two 64-row halves (bit 0).
template<int NB, int kGroup = 0>
__global__ __launch_bounds__(kThreads) void GateUpKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) _Float16 xs[NB * 128];
  __shared__ float sums[kGroup != 0 ? NB * 4 : 1];
  __shared__ int members[kMaxMembers];
  const int tiles = a.ff / 128;
  const int slot = blockIdx.x / (tiles * 4);
  const int r = blockIdx.x % (tiles * 4);
  const int tile = r >> 2, up = (r >> 1) & 1, half = r & 1;
  const int n_mem =
      ExpertMembers(a.ids, slot, a.n_tokens * a.used, a.n_tokens, members);
  if (n_mem == 0)
    return;
  const int tid = threadIdx.x, q = tid & 3;
  const int wave = tid / kWave, lane = tid & (kWave - 1);
  const int row = tile * 128 + half * 64 + (tid >> 2);
  const ExpertRow<NB, kGroup> w(up ? a.up : a.gate,
                                up ? a.up_table : a.gate_table, a.ff,
                                a.ids[slot], row);
  GoatLane<kGroup != 0 ? NB : 1> goat;
  if constexpr (kGroup != 0)
    goat.Load(w, q);
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16));
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    if (m > 0)
      __syncthreads();
    // Unpack the codes per member, not once for all of them.
#pragma unroll
    for (int b = 0; b < NB; ++b)
      asm volatile("" : "+v"(c[b]));
    const float* x = a.x + static_cast<std::size_t>(ms / a.used) * NB * 128;
    for (int b = wave; b < NB; b += kThreads / kWave) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = b * 128 + lane + 32 * j;
        v[j] = x[i] * At(a.su_experts, i);
      }
      if constexpr (kGroup != 0) {
        // Summing the transform over values 32j.. to 32j + 31 leaves the four
        // inputs of lane 0: 32 / sqrt(128) times their 4-point transform.
        if (lane == 0) {
          constexpr float kSum = 2.8284271247461903f;
          const float s0 = v[0] + v[1], d0 = v[0] - v[1];
          const float s1 = v[2] + v[3], d1 = v[2] - v[3];
          sums[4 * b] = (s0 + s1) * kSum;
          sums[4 * b + 1] = (d0 + d1) * kSum;
          sums[4 * b + 2] = (s0 - s1) * kSum;
          sums[4 * b + 3] = (d0 - d1) * kSum;
        }
      }
      Fwht128Wave(v);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Stage(xs, b * 128 + lane + 32 * j, v[j]);
    }
    __syncthreads();
    float acc;
    if constexpr (kGroup != 0)
      acc = GoatRowDot<NB>(c, goat, xs, sums, q);
    else
      acc = RowDot<NB>(c, w.scales, xs, q);
    if (q == 0)
      (up ? a.up_part : a.gate_part)[std::size_t(ms) * a.ff + row] = acc;
  }
  if (!LastArrival(a.up_counters + slot * tiles + tile, 4u) || tid >= kWave)
    return;
  // Down input: Hn(su_down * silu(sv_gate * Hn(g)) * sv_up * Hn(u)).
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    float* gp = a.gate_part + std::size_t(members[m]) * a.ff + tile * 128;
    const float* upp = a.up_part + std::size_t(members[m]) * a.ff + tile * 128;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g[j] = LoadPartial(gp + lane + 32 * j);
      u[j] = LoadPartial(upp + lane + 32 * j);
    }
    Fwht128Wave(g);
    Fwht128Wave(u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tile * 128 + lane + 32 * j;
      g[j] = Silu(g[j] * At(a.sv_gate, i)) * u[j] * At(a.sv_up, i) *
             At(a.su_down, i);
    }
    Fwht128Wave(g);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      gp[lane + 32 * j] = g[j];
  }
}

__device__ __forceinline__ float LoadPartial(const _Float16* p) {
  return static_cast<float>(*p);
}

// out = sv_down * Hn(sum of the token's weighted slot outputs) plus the gated
// shared expert, for one 128-row tile. Decode writes the slot outputs in f32,
// prompt passes in f16.
template<typename T>
__device__ __forceinline__ void Combine(const I4rExpertArgs& a, int token,
                                        int tile) {
  const int lane = threadIdx.x & (kWave - 1);
  const T* part = reinterpret_cast<const T*>(a.down_part);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t e = 0; e < a.used; ++e) {
    const std::size_t sl = std::size_t(token) * a.used + e;
    const T* p = part + sl * a.hidden + tile * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum[j] = fmaf(a.weights[sl], LoadPartial(p + lane + 32 * j), sum[j]);
  }
  Fwht128Wave(sum);
  const float gate =
      Sigmoid(a.shared_gate[std::size_t(token) * a.shared_gate_stride]);
  const std::size_t base = std::size_t(token) * a.hidden + tile * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    a.out[base + i] = fmaf(gate, a.shared_out[base + i],
                           sum[j] * At(a.sv_down, tile * 128 + i));
  }
}

// grid.x = n_tokens * (hidden / 128) * used * 2: per token and 128-row tile,
// its slots times the two 64-row halves.
template<int NB, int kGroup = 0>
__global__ __launch_bounds__(kThreads) void DownKernel(I4rExpertArgs a) {
  // Verify batches: the inputs of up to kBatch member tokens are staged
  // together, then each member's dot runs as before (same arithmetic).
  constexpr int kBatch = NB <= 8 ? 8 : 2;
  __shared__ __attribute__((aligned(16))) _Float16 xs[kBatch][NB * 128];
  __shared__ float sums[kGroup != 0 ? kBatch : 1][kGroup != 0 ? NB * 4 : 1];
  __shared__ int members[kMaxMembers];
  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int token = blockIdx.x / (tiles * per_tile);
  const int r = blockIdx.x % (tiles * per_tile);
  const int tile = r / per_tile, half = r & 1;
  const int slot = token * a.used + (r % per_tile) / 2;
  const int n_mem =
      ExpertMembers(a.ids, slot, a.n_tokens * a.used, a.n_tokens, members);
  if (n_mem == 0)
    return;
  const int tid = threadIdx.x, q = tid & 3;
  const int row = tile * 128 + half * 64 + (tid >> 2);
  const ExpertRow<NB, kGroup> w(a.down, a.down_table, a.hidden, a.ids[slot],
                                row);
  GoatLane<kGroup != 0 ? NB : 1> goat;
  if constexpr (kGroup != 0)
    goat.Load(w, q);
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16));
#pragma unroll 1
  for (int m0 = 0; m0 < n_mem; m0 += kBatch) {
    const int nb = min(kBatch, n_mem - m0);
    if (m0 > 0)
      __syncthreads();
    for (int k = 0; k < nb; ++k) {
      const float* din = a.gate_part + std::size_t(members[m0 + k]) * NB * 128;
      for (int i = tid; i < NB * 128; i += kThreads) {
        const float x = din[i];
        Stage(xs[k], i, x);
        if constexpr (kGroup != 0) {
          // A wave holds 32 consecutive values.
          float sum = x;
#pragma unroll
          for (int d = 1; d < kWave; d <<= 1)
            sum += __shfl_xor(sum, d, kWave);
          if ((tid & (kWave - 1)) == 0)
            sums[k][i / 32] = sum;
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < nb; ++k) {
      // Unpack the codes per member, not once for all of them.
#pragma unroll
      for (int b = 0; b < NB; ++b)
        asm volatile("" : "+v"(c[b]));
      float acc;
      if constexpr (kGroup != 0)
        acc = GoatRowDot<NB>(c, goat, xs[k], sums[k], q);
      else
        acc = RowDot<NB>(c, w.scales, xs[k], q);
      if (q == 0)
        a.down_part[std::size_t(members[m0 + k]) * a.hidden + row] = acc;
    }
  }
  // One arrival per member token's tile; the last to arrive combines it.
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int mt = members[m] / a.used;
    if (LastArrival(a.down_counters + mt * tiles + tile, per_tile) &&
        tid < kWave)
      Combine<float>(a, mt, tile);
  }
}

// I4R128 blocks to I4R7S slabs: expert e's blocks (per_expert of them, row
// by row) become its codes then its scales at e * per_expert * 66.
__global__ void RepackKernel(const std::uint8_t* __restrict__ src,
                             std::uint8_t* __restrict__ dst,
                             std::size_t n_blocks, std::size_t per_expert) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_blocks)
    return;
  const std::size_t e = i / per_expert, j = i % per_expert;
  std::uint8_t* slab = dst + e * per_expert * 66;
  for (int k = 0; k < 64; ++k)
    slab[j * 64 + k] = src[i * 66 + k];
  slab[per_expert * 64 + j * 2] = src[i * 66 + 64];
  slab[per_expert * 64 + j * 2 + 1] = src[i * 66 + 65];
}

// Prompt passes: the slots are grouped by expert on the device, and each
// tile of an expert's slots (64 tokens, 128 from 4,096-token passes) is a
// work item. A workgroup takes one item and 256 rows of the expert's matrix
// (for gate and up, 128 gate rows and the matching 128 up rows, so it also
// finishes them), decodes the codes to f16 in registers and multiplies on
// the matrix cores. Down writes each slot's output; CombineKernel then
// combines every token.
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

constexpr int kTileRows = 256;
constexpr std::uint32_t kWideTileTokens = 4096;  // passes that take 128

// A work item of kTok tokens. Inputs are staged kStage values at a time,
// double-buffered (half a block for 128-token items).
template<int kTok>
struct Tile {
  static constexpr int kGroups = kTok / 16;
  static constexpr int kStage = kTok == 64 ? 128 : 64;
  static constexpr int kStages = 128 / kStage;       // a block
  static constexpr int kPerToken = kThreads / kTok;  // staging threads
  struct Lds {
    _Float16 b[2][kTok][kStage + 8];
  };
};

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

// DecodeK16 of a Goat row: each weight also gets its group's bias.
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale,
                                          half2_t offset) {
  const half2_t bias = AsHalf2(0x64086408u);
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

// acc += a * b (wave32 16x16x16, f16 in, f32 accumulate). Written as
// assembly: through the builtin, gfx1151's 16-bit lowering rebuilt the
// decoded operand before every instruction.
__device__ __forceinline__ void WmmaF16(v8f& acc, const v16h& a,
                                        const v16h& b) {
  using u32x8 = __attribute__((__vector_size__(32))) std::uint32_t;
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
      : "+v"(acc)
      : "v"(__builtin_bit_cast(u32x8, a)), "v"(__builtin_bit_cast(u32x8, b)));
}

// A block's scales, by group, and for Goat its biases.
template<int kGroup>
struct BlockScales {
  static constexpr int kGroups = 128 / kGroup;
  half2_t scale[kGroups], bias[kGroups];
  // Weights 16 kk.. of the block, from the codes that hold them.
  __device__ __forceinline__ v16h Decode(u32x4 c, int kk) const {
    // 128-token items know the half only at run time: both halves' groups are
    // read at fixed places, since an indexed read would put them in scratch.
    const bool high = kk >= 4;
    const int lo = (kk & 3) * 16 / kGroup, hi = lo + kGroups / 2;
    return DecodeK16(c, high, high ? scale[hi] : scale[lo],
                     high ? bias[hi] : bias[lo]);
  }
};
template<>
struct BlockScales<0> {
  half2_t scale;
  __device__ __forceinline__ v16h Decode(u32x4 c, int kk) const {
    return DecodeK16(c, kk >= 4, scale);
  }
};

// The two row tiles of a wave: codes and scales of block b.
template<int NB, int kGroup>
struct Rows {
  const ExpertRow<NB, kGroup> row[2];
  __device__ void Load(int b, u32x4 (&c)[2][4],
                       BlockScales<kGroup> (&s)[2]) const {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        c[i][q] =
            *reinterpret_cast<const u32x4*>(row[i].codes + b * 64 + q * 16);
      if constexpr (kGroup == 0) {
        const _Float16 v = __builtin_bit_cast(_Float16, row[i].scales[b]);
        s[i].scale = half2_t{v, v};
      } else {
#pragma unroll
        for (int g = 0; g < BlockScales<kGroup>::kGroups; ++g) {
          float scale, bias;
          row[i].Load(b, g, scale, bias);
          const auto v = static_cast<_Float16>(scale);
          const auto o = static_cast<_Float16>(bias);
          s[i].scale[g] = half2_t{v, v};
          s[i].bias[g] = half2_t{o, o};
        }
      }
    }
  }
};

// One staged part of a 128-value block against the wave's two row tiles,
// for the item's filled 16-token groups (all of them with kFull).
template<int kTok, bool kFull, int kGroup>
__device__ __forceinline__ void PromptStage(const typename Tile<kTok>::Lds& s,
                                            int buf, const u32x4 (&c)[2][4],
                                            const BlockScales<kGroup> (&sc)[2],
                                            v8f (&acc)[2][kTok / 16],
                                            int n_groups, int stage) {
  using T = Tile<kTok>;
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int kk = 0; kk < T::kStage / 16; ++kk) {
    const int part = T::kStages == 1 ? kk : stage * 4 + kk;
    const v16h a0 = sc[0].Decode(c[0][kk & 3], part);
    const v16h a1 = sc[1].Decode(c[1][kk & 3], part);
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j) {
      if (!kFull && j >= n_groups)
        break;
      v16h b;
      __builtin_memcpy(&b, &s.b[buf][j * 16 + (lane & 15)][kk * 16], 32);
      WmmaF16(acc[0][j], a0, b);
      WmmaF16(acc[1][j], a1, b);
    }
  }
}

// Slot grouping: counts, offsets and a scatter. The order within an expert
// varies with the atomics; no slot's result depends on it.
__global__ void GroupCountKernel(const std::int32_t* ids, int n_slots,
                                 std::int32_t* offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    atomicAdd(&offsets[ids[i] + 1], 1);
}

__global__ void GroupScanKernel(std::int32_t* offsets, std::int32_t* cursor,
                                int n_experts, int tile, int2* items,
                                std::int32_t* n_items) {
  if (threadIdx.x != 0)
    return;
  int run = 0, k = 0;
  for (int e = 0; e < n_experts; ++e) {
    cursor[e] = run;
    const int n = offsets[e + 1];
    for (int s = 0; s < n; s += tile)
      items[k++] = make_int2(e, run + s);
    run += n;
    offsets[e + 1] = run;
  }
  *n_items = k;
}

__global__ void GroupScatterKernel(const std::int32_t* ids, int n_slots,
                                   std::int32_t* cursor, std::int32_t* slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    slots[atomicAdd(&cursor[ids[i]], 1)] = i;
}

// xr = Hn(su * x) per 128-value block, in f16: gate and up's input.
__global__ void RotateInputKernel(I4rExpertArgs a, int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w >= total)
    return;
  const int lane = threadIdx.x & (kWave - 1);
  const int blocks = a.hidden / 128, b = w % blocks;
  const std::size_t base = std::size_t(w) * 128;
  const std::size_t half = std::size_t(w / blocks) * a.x_half_stride + b * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = (a.x_half != nullptr ? __half2float(a.x_half[half + lane + 32 * j])
                                : a.x[base + lane + 32 * j]) *
           At(a.su_experts, b * 128 + lane + 32 * j);
  Fwht128Wave(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a.xr[base + lane + 32 * j] = __float2half(v[j]);
}

// The item, its first slot index and token count; false past the list.
struct Item {
  int expert, first, n_tok, n_groups;
  template<int kTok>
  __device__ bool Read(const I4rExpertArgs& a, int item) {
    if (item >= *a.group_n_items)
      return false;
    const int2 it = a.group_items[item];
    expert = it.x;
    first = it.y;
    n_tok = min(first + kTok, a.group_offsets[expert + 1]) - first;
    n_groups = __builtin_amdgcn_readfirstlane((n_tok + 15) / 16);
    return true;
  }
};

// Runs the K walk: the next stage's input (and, for 64-token items, codes)
// is fetched while this stage multiplies.
template<int NB, int kTok, bool kFull, typename X, int kGroup, typename Fetch,
         typename Put>
__device__ __forceinline__ void PromptWalk(typename Tile<kTok>::Lds& s,
                                           const Rows<NB, kGroup>& rows,
                                           v8f (&acc)[2][kTok / 16],
                                           int n_groups, Fetch fetch, Put put) {
  using T = Tile<kTok>;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j)
      acc[i][j] = v8f{};
  u32x4 c[2][4], cn[2][4];
  BlockScales<kGroup> sc[2], scn[2];
  rows.Load(0, c, sc);
  X x;
  fetch(0, x);
  put(0, x);
  __syncthreads();
  constexpr int kAll = NB * T::kStages;
#pragma unroll 1
  for (int g = 0; g < kAll; ++g) {
    const bool more = g + 1 < kAll;
    const int stage = g % T::kStages;
    if (more) {
      // 128-token items hold twice the accumulators: no code prefetch.
      if constexpr (kTok == 64)
        rows.Load(g + 1, cn, scn);
      fetch(g + 1, x);
    }
    PromptStage<kTok, kFull, kGroup>(s, g & 1, c, sc, acc, n_groups, stage);
    if (more) {
      put((g + 1) & 1, x);
      if constexpr (kTok == 64) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sc[i] = scn[i];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            c[i][q] = cn[i][q];
        }
      } else if (stage == T::kStages - 1) {
        rows.Load(g / T::kStages + 1, c, sc);
      }
    }
    __syncthreads();
  }
}

// grid.x = (ff / 128) * items. 128-token items write the down input in f16.
template<int NB, int kTok, int kGroup = 0>
__global__ __launch_bounds__(kThreads) void GateUpPromptKernel(
    I4rExpertArgs a) {
  using T = Tile<kTok>;
  __shared__ __attribute__((aligned(16))) typename T::Lds s;
  const int tiles = a.ff / 128, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  // Wave w: row tiles 2w, 2w + 1 of 16 rows; rows 0-127 gate, 128-255 up.
  const auto expert_row = [&](int i) {
    const int r = (2 * wave + i) * 16 + (lane & 15);
    return ExpertRow<NB, kGroup>(r < 128 ? a.gate : a.up,
                                 r < 128 ? a.gate_table : a.up_table, a.ff,
                                 it.expert, tile * 128 + (r & 127));
  };
  const Rows<NB, kGroup> rows{{expert_row(0), expert_row(1)}};
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const __half* xr =
      st < it.n_tok
          ? a.xr + std::size_t(a.group_slots[it.first + st] / a.used) * NB * 128
          : nullptr;
  v8f acc[2][T::kGroups];
  PromptWalk<NB, kTok, false, std::array<u32x4, 4>>(
      s, rows, acc, it.n_groups,
      [&](int g, std::array<u32x4, 4>& v) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          v[q] = xr != nullptr ? *reinterpret_cast<const u32x4*>(
                                     xr + g * T::kStage + c0 + 8 * q)
                               : u32x4{};
      },
      [&](int buf, const std::array<u32x4, 4>& v) {
        __builtin_memcpy(&s.b[buf][st][c0], v.data(), 64);
      });
  // The partials pass through LDS 32 tokens at a time (element k of lane l
  // is row 2k + l / 16 of its row tile, token l % 16), then one wave per
  // token finishes its 128-row tile as the decode finisher does.
  constexpr int kPart = 260;
  float (*xs)[kPart] = reinterpret_cast<float (*)[kPart]>(&s.b[0][0][0]);
#pragma unroll 1
  for (int half = 0; half * 32 < it.n_tok; ++half) {
    if (half > 0)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < T::kGroups; ++j) {
        if ((j >> 1) != half)
          continue;
        const int t = (j & 1) * 16 + (lane & 15);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          xs[t][(2 * wave + i) * 16 + (lane >> 4) + 2 * k] = acc[i][j][k];
      }
    __syncthreads();
#pragma unroll 1
    for (int t = wave; t < min(32, it.n_tok - 32 * half);
         t += kThreads / kWave) {
      float g[4], u[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        g[j] = xs[t][lane + 32 * j];
        u[j] = xs[t][128 + lane + 32 * j];
      }
      Fwht128Wave(g);
      Fwht128Wave(u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = tile * 128 + lane + 32 * j;
        g[j] = Silu(g[j] * At(a.sv_gate, i)) * u[j] * At(a.sv_up, i) *
               At(a.su_down, i);
      }
      Fwht128Wave(g);
      const std::size_t o =
          std::size_t(a.group_slots[it.first + 32 * half + t]) * a.ff +
          tile * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (kTok == 128)
          reinterpret_cast<_Float16*>(a.gate_part)[o + lane + 32 * j] =
              static_cast<_Float16>(g[j]);
        else
          a.gate_part[o + lane + 32 * j] = g[j];
      }
    }
  }
}

// Writes each slot's output: f32 stores, or with kHalf coalesced f16 rows;
// kRot (with kHalf) rotates each 128-row block first (sv_down * H), so the
// slot rows are final and the weighted sum can run elsewhere.
template<int NB, int kTok, bool kHalf, bool kRot, bool kFull, int kGroup>
__device__ __forceinline__ void DownPromptBody(const I4rExpertArgs& a,
                                               typename Tile<kTok>::Lds& s,
                                               const Item& it, int tile) {
  using T = Tile<kTok>;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  const auto expert_row = [&](int i) {
    return ExpertRow<NB, kGroup>(
        a.down, a.down_table, a.hidden, it.expert,
        tile * kTileRows + (2 * wave + i) * 16 + (lane & 15));
  };
  const Rows<NB, kGroup> rows{{expert_row(0), expert_row(1)}};
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const std::size_t din =
      st < it.n_tok ? std::size_t(a.group_slots[it.first + st]) * NB * 128 + c0
                    : ~std::size_t{0};
  v8f acc[2][T::kGroups];
  if constexpr (kTok == 128) {
    const auto* rows16 = reinterpret_cast<const _Float16*>(a.gate_part);
    PromptWalk<NB, kTok, kFull, std::array<u32x4, 4>>(
        s, rows, acc, it.n_groups,
        [&](int g, std::array<u32x4, 4>& v) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            v[q] = din != ~std::size_t{0} ? reinterpret_cast<const u32x4*>(
                                                rows16 + din + g * T::kStage)[q]
                                          : u32x4{};
        },
        [&](int buf, const std::array<u32x4, 4>& v) {
          __builtin_memcpy(&s.b[buf][st][c0], v.data(), 64);
        });
  } else {
    PromptWalk<NB, kTok, kFull, std::array<float4, 8>>(
        s, rows, acc, it.n_groups,
        [&](int g, std::array<float4, 8>& v) {
#pragma unroll
          for (int q = 0; q < 8; ++q)
            v[q] = din != ~std::size_t{0}
                       ? reinterpret_cast<const float4*>(a.gate_part + din +
                                                         g * T::kStage)[q]
                       : float4{};
        },
        [&](int buf, const std::array<float4, 8>& v) {
          _Float16 h[32];
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            h[4 * q] = static_cast<_Float16>(v[q].x);
            h[4 * q + 1] = static_cast<_Float16>(v[q].y);
            h[4 * q + 2] = static_cast<_Float16>(v[q].z);
            h[4 * q + 3] = static_cast<_Float16>(v[q].w);
          }
          __builtin_memcpy(&s.b[buf][st][c0], h, 64);
        });
  }
  if constexpr (!kHalf) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < T::kGroups; ++j) {
        const int t = j * 16 + (lane & 15);
        if (t >= it.n_tok)
          continue;
        float* p = a.down_part +
                   std::size_t(a.group_slots[it.first + t]) * a.hidden +
                   tile * kTileRows + (2 * wave + i) * 16 + (lane >> 4);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          p[2 * k] = acc[i][j][k];
      }
    return;
  } else {
    // The outputs pass through LDS 16 tokens at a time and leave as coalesced
    // f16 rows (after snailbrainx's qwen4-35b-strix-halo patch, MIT).
    constexpr int kPart = 260;
    float (*xs)[kPart] = reinterpret_cast<float (*)[kPart]>(&s.b[0][0][0]);
    auto* out = reinterpret_cast<half2_t*>(a.down_part);
#pragma unroll 1
    for (int grp = 0; grp < it.n_groups; ++grp) {
      if (grp > 0)
        __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < T::kGroups; ++j) {
          if (j != grp)
            continue;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            xs[lane & 15][(2 * wave + i) * 16 + (lane >> 4) + 2 * k] =
                acc[i][j][k];
        }
      __syncthreads();
#pragma unroll 1
      for (int t = wave; t < min(16, it.n_tok - 16 * grp);
           t += kThreads / kWave) {
        if constexpr (kRot) {
          _Float16* q =
              reinterpret_cast<_Float16*>(a.down_part) +
              std::size_t(a.group_slots[it.first + 16 * grp + t]) * a.hidden +
              tile * kTileRows;
#pragma unroll
          for (int h = 0; h < kTileRows / 128; ++h) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              v[j] = xs[t][h * 128 + lane + 32 * j];
            Fwht128Wave(v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int i = h * 128 + lane + 32 * j;
              q[i] = static_cast<_Float16>(v[j] *
                                           At(a.sv_down, tile * kTileRows + i));
            }
          }
          continue;
        }
        half2_t* p =
            out +
            (std::size_t(a.group_slots[it.first + 16 * grp + t]) * a.hidden +
             tile * kTileRows) /
                2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c = 2 * (lane + 32 * k);
          p[lane + 32 * k] = half2_t{static_cast<_Float16>(xs[t][c]),
                                     static_cast<_Float16>(xs[t][c + 1])};
        }
      }
    }
  }
}

// grid.x = (hidden / 256) * items.
template<int NB, int kTok, bool kHalf, bool kRot, int kGroup = 0>
__global__ __launch_bounds__(kThreads) void DownPromptKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) typename Tile<kTok>::Lds s;
  const int tiles = a.hidden / kTileRows, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  // Full 128-token items skip the per-group checks.
  if constexpr (kTok == 128)
    if (it.n_tok == kTok)
      return DownPromptBody<NB, kTok, kHalf, kRot, true, kGroup>(a, s, it,
                                                                 tile);
  DownPromptBody<NB, kTok, kHalf, kRot, false, kGroup>(a, s, it, tile);
}

// One wave per (token, 128-row tile), as the decode combine. T is the slot
// output type DownPromptKernel wrote.
template<typename T>
__global__ __launch_bounds__(256) void CombineKernel(I4rExpertArgs a,
                                                     int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w < total)
    Combine<T>(a, w / (a.hidden / 128), w % (a.hidden / 128));
}

#define GUFO_I4R_LAUNCH(kernel, blocks, grid, a, stream, ...)                  \
  switch (blocks) {                                                            \
    case 1:                                                                    \
      kernel<1 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 2:                                                                    \
      kernel<2 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 4:                                                                    \
      kernel<4 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 5:                                                                    \
      kernel<5 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 8:                                                                    \
      kernel<8 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 16:                                                                   \
      kernel<16 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a); \
      break;                                                                   \
    case 20:                                                                   \
      kernel<20 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a); \
      break;                                                                   \
    default:                                                                   \
      return false;                                                            \
  }                                                                            \
  return hipGetLastError() == hipSuccess

// The same kernels for Goat experts, for Qwen4's widths (hidden 2,048, ff 512).
#define GUFO_GOAT_GROUP(kernel, NB, group, grid, a, stream, ...) \
  switch (group) {                                               \
    case 128:                                                    \
      kernel<NB __VA_OPT__(, ) __VA_ARGS__, 128>                 \
          <<<grid, kThreads, 0, stream>>>(a);                    \
      break;                                                     \
    case 64:                                                     \
      kernel<NB __VA_OPT__(, ) __VA_ARGS__, 64>                  \
          <<<grid, kThreads, 0, stream>>>(a);                    \
      break;                                                     \
    case 32:                                                     \
      kernel<NB __VA_OPT__(, ) __VA_ARGS__, 32>                  \
          <<<grid, kThreads, 0, stream>>>(a);                    \
      break;                                                     \
    default:                                                     \
      return false;                                              \
  }                                                              \
  return hipGetLastError() == hipSuccess

bool GoatGateUp(const I4rExpertArgs& a, int tile, std::uint32_t grid,
                hipStream_t stream) {
  if (!GoatExpertsSupported(a.hidden, a.ff))
    return false;
  if (tile == 128) {
    GUFO_GOAT_GROUP(GateUpPromptKernel, 16, a.gate_group, grid, a, stream, 128);
  }
  if (tile == 64) {
    GUFO_GOAT_GROUP(GateUpPromptKernel, 16, a.gate_group, grid, a, stream, 64);
  }
  GUFO_GOAT_GROUP(GateUpKernel, 16, a.gate_group, grid, a, stream);
}

bool GoatDown(const I4rExpertArgs& a, int tile, std::uint32_t grid,
              hipStream_t stream) {
  if (!GoatExpertsSupported(a.hidden, a.ff))
    return false;
  if (tile == 128) {
    if (a.rotated_slots) {
      GUFO_GOAT_GROUP(DownPromptKernel, 4, a.down_group, grid, a, stream, 128,
                      true, true);
    }
    GUFO_GOAT_GROUP(DownPromptKernel, 4, a.down_group, grid, a, stream, 128,
                    true, false);
  }
  if (tile == 64) {
    if (a.rotated_slots) {
      GUFO_GOAT_GROUP(DownPromptKernel, 4, a.down_group, grid, a, stream, 64,
                      true, true);
    }
    GUFO_GOAT_GROUP(DownPromptKernel, 4, a.down_group, grid, a, stream, 64,
                    true, false);
  }
  GUFO_GOAT_GROUP(DownKernel, 4, a.down_group, grid, a, stream);
}

bool Built(std::uint32_t width) {
  switch (width / 128) {
    case 1:
    case 2:
    case 4:
    case 5:
    case 8:
    case 16:
    case 20:
      return width % 128 == 0;
    default:
      return false;
  }
}

}  // namespace

bool I4rExpertsSupported(std::uint32_t hidden, std::uint32_t ff) {
  return Built(hidden) && Built(ff);
}

bool GoatExpertsSupported(std::uint32_t hidden, std::uint32_t ff) {
  return hidden == 2048 && ff == 512;
}

// Tokens a prompt-pass item takes; 0 for the decode kernels.
int PromptTile(const I4rExpertArgs& a) {
  if (a.group_offsets == nullptr || !I4rPromptBatch(a.n_tokens, a.used) ||
      a.hidden % kTileRows != 0)
    return 0;
  return a.n_tokens >= kWideTileTokens ? 128 : 64;
}

bool I4rRotatedSlots(std::uint32_t n_tokens, std::uint32_t used,
                     std::uint32_t hidden) {
  return I4rPromptBatch(n_tokens, used) && hidden % kTileRows == 0;
}

bool I4rGateUp(const I4rExpertArgs& a, hipStream_t stream) {
  if (const int tile = PromptTile(a); tile != 0) {
    const int slots = a.n_tokens * a.used, blocks = a.n_tokens * a.hidden / 128;
    const std::uint32_t items = I4rPromptItems(slots, a.n_experts);
    if (hipMemsetAsync(a.group_offsets, 0, (a.n_experts + 1) * 4, stream) !=
        hipSuccess)
      return false;
    GroupCountKernel<<<(slots + 255) / 256, 256, 0, stream>>>(a.ids, slots,
                                                              a.group_offsets);
    GroupScanKernel<<<1, 32, 0, stream>>>(a.group_offsets, a.group_cursor,
                                          a.n_experts, tile, a.group_items,
                                          a.group_n_items);
    GroupScatterKernel<<<(slots + 255) / 256, 256, 0, stream>>>(
        a.ids, slots, a.group_cursor, a.group_slots);
    RotateInputKernel<<<(blocks + 7) / 8, 256, 0, stream>>>(a, blocks);
    if (a.gate_group != 0)
      return GoatGateUp(a, tile, (a.ff / 128) * items, stream);
    if (tile == 128) {
      GUFO_I4R_LAUNCH(GateUpPromptKernel, a.hidden / 128, (a.ff / 128) * items,
                      a, stream, 128);
    }
    GUFO_I4R_LAUNCH(GateUpPromptKernel, a.hidden / 128, (a.ff / 128) * items, a,
                    stream, 64);
  }
  if (a.gate_group != 0)
    return GoatGateUp(a, 0, a.n_tokens * a.used * (a.ff / 32), stream);
  GUFO_I4R_LAUNCH(GateUpKernel, a.hidden / 128,
                  a.n_tokens * a.used * (a.ff / 32), a, stream);
}

bool I4rDown(const I4rExpertArgs& a, hipStream_t stream) {
  if (const int tile = PromptTile(a); tile != 0) {
    const std::uint32_t items =
        I4rPromptItems(a.n_tokens * a.used, a.n_experts);
    // Slot outputs are f16 rows; rotated ones leave the MoE epilogue to the
    // caller's combine.
    const bool rot = a.rotated_slots;
    const auto down = [&]() -> bool {
      if (a.down_group != 0)
        return GoatDown(a, tile, (a.hidden / kTileRows) * items, stream);
      if (rot) {
        if (tile == 128) {
          GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                          (a.hidden / kTileRows) * items, a, stream, 128, true,
                          true);
        }
        GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                        (a.hidden / kTileRows) * items, a, stream, 64, true,
                        true);
      }
      if (tile == 128) {
        GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                        (a.hidden / kTileRows) * items, a, stream, 128, true,
                        false);
      }
      GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                      (a.hidden / kTileRows) * items, a, stream, 64, true,
                      false);
    };
    if (!down())
      return false;
    if (rot)
      return true;  // the caller sums the rotated slot rows
    const int total = a.n_tokens * (a.hidden / 128);
    CombineKernel<_Float16><<<(total + 7) / 8, 256, 0, stream>>>(a, total);
    return hipGetLastError() == hipSuccess;
  }
  if (a.down_group != 0)
    return GoatDown(a, 0, a.n_tokens * (a.hidden / 128) * a.used * 2, stream);
  GUFO_I4R_LAUNCH(DownKernel, a.ff / 128,
                  a.n_tokens * (a.hidden / 128) * a.used * 2, a, stream);
}

bool I4rRepack(const void* src, void* dst, std::size_t n_blocks,
               std::size_t blocks_per_expert, hipStream_t stream) {
  if (n_blocks == 0)
    return true;
  if (blocks_per_expert == 0 || n_blocks % blocks_per_expert != 0)
    return false;
  RepackKernel<<<(n_blocks + 255) / 256, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(src), static_cast<std::uint8_t*>(dst),
      n_blocks, blocks_per_expert);
  return hipGetLastError() == hipSuccess;
}

namespace {

/// One wave per token: the experts ranked [skip, skip + count) by router
/// logit (lowest index first on ties), -1 past the experts.
template<unsigned MaxExperts>
__global__ void RouterNearMissKernel(const float* logits, std::uint32_t stride,
                                     std::uint32_t n_experts,
                                     std::uint32_t skip, std::uint32_t count,
                                     std::int32_t* out) {
  constexpr unsigned Items = MaxExperts / 32;
  constexpr unsigned kNone = 0xffffffffu;
  const float* src = logits + static_cast<std::size_t>(blockIdx.x) * stride;
  // Logits are finite; taken experts and the padding become -inf.
  float values[Items];
#pragma unroll
  for (unsigned j = 0; j < Items; ++j) {
    const unsigned e = threadIdx.x + j * 32;
    values[j] = e < n_experts ? src[e] : -INFINITY;
  }
  for (unsigned slot = 0; slot < skip + count; ++slot) {
    float best = -INFINITY;
    unsigned index = kNone;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      if (values[j] > best) {
        best = values[j];
        index = threadIdx.x + j * 32;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_xor(best, offset, 32);
      const unsigned oi = __shfl_xor(index, offset, 32);
      if (other > best || (other == best && oi < index)) {
        best = other;
        index = oi;
      }
    }
    if (slot >= skip && threadIdx.x == 0)
      out[blockIdx.x * count + (slot - skip)] =
          index < n_experts ? static_cast<std::int32_t>(index) : -1;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j)
      if (threadIdx.x + j * 32 == index)
        values[j] = -INFINITY;
  }
}

}  // namespace

bool RouterNearMisses(const float* logits, std::uint32_t stride,
                      std::uint32_t n_tokens, std::uint32_t n_experts,
                      std::uint32_t skip, std::uint32_t count,
                      std::int32_t* out, hipStream_t stream) {
  if (n_experts > 1024 || n_tokens == 0)
    return false;
  if (n_experts <= 512)
    hipLaunchKernelGGL((RouterNearMissKernel<512>), dim3(n_tokens), dim3(32), 0,
                       stream, logits, stride, n_experts, skip, count, out);
  else
    hipLaunchKernelGGL((RouterNearMissKernel<1024>), dim3(n_tokens), dim3(32),
                       0, stream, logits, stride, n_experts, skip, count, out);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm
