#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_formats.hip.hpp"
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
// once and applies them to every token that selected it. Batches of up to
// kMaxDecodeTokens tokens have kernels of their own, whose workgroups own
// whole tiles, if their experts are stored rotated.

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kMaxMembers = 32;
constexpr int kMaxScanSlots = 256;

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset, 32)
// does: on gfx1150 and gfx1151 a DPP row_xmask (offsets below 16) or
// v_permlanex16 (16) instead of an LDS round trip (ds_bpermute), as
// kernels_common.hip.hpp's XorLane, which this file cannot include (its
// v16h and kThreads differ from this file's). Only the transport differs:
// results are bitwise the same. Every lane must be active and the offset a
// compile-time constant after unrolling.
__device__ __forceinline__ float XorLane(float v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  const int i = __builtin_bit_cast(int, v);
  switch (offset) {
    case 1:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, i, 0x161, 0xF, 0xF, false));
    case 2:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, i, 0x162, 0xF, 0xF, false));
    case 4:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, i, 0x164, 0xF, 0xF, false));
    case 8:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, i, 0x168, 0xF, 0xF, false));
    case 16:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98,
                                              false, false));
  }
#endif
  return __shfl_xor(v, offset, kWave);
}

// Orthonormal 128-point Walsh-Hadamard transform over one wave: lane l holds
// v[j] = block[l + 32 j].
__device__ __forceinline__ void Fwht128Wave(float v[4]) {
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int s = 1; s < kWave; s <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = XorLane(v[j], s);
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

// Both do nothing for a format that is not stored rotated, whose sign vectors
// are null.
template<bool kRotated>
__device__ __forceinline__ void Rotate(float v[4]) {
  if constexpr (kRotated)
    Fwht128Wave(v);
}
template<bool kRotated>
__device__ __forceinline__ float Signed(float x, const __half* signs, int i) {
  if constexpr (kRotated)
    return x * At(signs, i);
  return x;
}

// The sum of x over a wave.
__device__ __forceinline__ float SumWave(float x) {
#pragma unroll
  for (int d = 1; d < kWave; d <<= 1)
    x += XorLane(x, d);
  return x;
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

// The sum of a dot product over the four lanes of a row.
__device__ __forceinline__ float SumRow(float acc) {
  acc += XorLane(acc, 1);
  return acc + XorLane(acc, 2);
}

// Turns a tile's gate rows into the down input, given its up rows:
// Hn(su_down * silu(sv_gate * Hn(g)) * sv_up * Hn(u)).
template<bool kRotated>
__device__ __forceinline__ void DownInput(const I4rExpertArgs& a, int tile,
                                          float g[4], float u[4]) {
  const int lane = threadIdx.x & (kWave - 1);
  Rotate<kRotated>(g);
  Rotate<kRotated>(u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tile * 128 + lane + 32 * j;
    g[j] = Signed<kRotated>(
        Signed<kRotated>(Silu(Signed<kRotated>(g[j], a.sv_gate, i)) * u[j],
                         a.sv_up, i),
        a.su_down, i);
  }
  Rotate<kRotated>(g);
}

// grid.x = slots * (ff / 128) * 4: per slot and 128-row tile, gate and up
// (bit 1) times the two 64-row halves (bit 0).
template<int NB, class Format>
__global__ __launch_bounds__(kThreads) void GateUpKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) _Float16 xs[NB * 128];
  __shared__ float sums[Format::kInputSums ? NB * 4 : 1];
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
  const typename Format::template Row<NB> w(up ? a.up : a.gate,
                                            up ? a.up_table : a.gate_table,
                                            a.ff, a.ids[slot], row);
  typename Format::template Lane<NB> weights(w, q);
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    if (m > 0)
      __syncthreads();
    weights.Repeat();
    const float* x = a.x + static_cast<std::size_t>(ms / a.used) * NB * 128;
    for (int b = wave; b < NB; b += kThreads / kWave) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = b * 128 + lane + 32 * j;
        v[j] = Signed<Format::kRotated>(x[i], a.su_experts, i);
      }
      if constexpr (Format::kInputSums && !Format::kRotated) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float sum = SumWave(v[j]);
          if (lane == 0)
            sums[4 * b + j] = sum;
        }
      } else if constexpr (Format::kInputSums) {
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
      Rotate<Format::kRotated>(v);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Stage(xs, b * 128 + lane + 32 * j, v[j]);
    }
    __syncthreads();
    const float acc = SumRow(weights.Dot(xs, sums));
    if (q == 0)
      (up ? a.up_part : a.gate_part)[std::size_t(ms) * a.ff + row] = acc;
  }
  if (!LastArrival(a.up_counters + slot * tiles + tile, 4u) || tid >= kWave)
    return;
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
    DownInput<Format::kRotated>(a, tile, g, u);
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
template<typename T, bool kRotated>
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
  Rotate<kRotated>(sum);
  const float gate =
      Sigmoid(a.shared_gate[std::size_t(token) * a.shared_gate_stride]);
  const std::size_t base = std::size_t(token) * a.hidden + tile * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    a.out[base + i] = fmaf(gate, a.shared_out[base + i],
                           Signed<kRotated>(sum[j], a.sv_down, tile * 128 + i));
  }
}

// grid.x = n_tokens * (hidden / 128) * used * 2: per token and 128-row tile,
// its slots times the two 64-row halves.
template<int NB, class Format>
__global__ __launch_bounds__(kThreads) void DownKernel(I4rExpertArgs a) {
  // Verify batches: the inputs of up to kBatch member tokens are staged
  // together, then each member's dot runs as before (same arithmetic).
  constexpr int kBatch = NB <= 8 ? 8 : 2;
  __shared__ __attribute__((aligned(16))) _Float16 xs[kBatch][NB * 128];
  __shared__ float sums[Format::kInputSums ? kBatch : 1]
                       [Format::kInputSums ? NB * 4 : 1];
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
  const typename Format::template Row<NB> w(a.down, a.down_table, a.hidden,
                                            a.ids[slot], row);
  typename Format::template Lane<NB> weights(w, q);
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
        if constexpr (Format::kInputSums) {
          // A wave holds 32 consecutive values.
          const float sum = SumWave(x);
          if ((tid & (kWave - 1)) == 0)
            sums[k][i / 32] = sum;
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < nb; ++k) {
      weights.Repeat();
      const float acc =
          SumRow(weights.Dot(xs[k], sums[Format::kInputSums ? k : 0]));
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
      Combine<float, Format::kRotated>(a, mt, tile);
  }
}

// Decode batches of up to kMaxDecodeTokens tokens. A workgroup owns whole
// 128-row output tiles, so nothing passes through global memory between a dot
// product and the end of its launch: while weights stream, every read waits a
// microsecond or more behind them, whatever its size. For the same reason a
// workgroup requests all it needs besides weights before it uses any of it,
// and then keeps weights on the way: registers take the next row's part as
// soon as theirs is used.
constexpr int kMaxDecodeTokens = 8;
/// Experts of a token, at most, in the models whose rows have NB blocks: 8 in
/// Qwen4 (16, and 4 for down), 10 in Flash-Next (20 and 5).
template<int NB>
constexpr int kMaxDecodeUsed = NB % 5 == 0 ? 10 : 8;
template<int NB>
constexpr int kMaxDecodeSlots = kMaxDecodeTokens * kMaxDecodeUsed<NB>;

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
// Registers that a loop can index: the compiler puts arrays into scratch.
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x16 __attribute__((ext_vector_type(16)));

/// Uses of the values start here: the compiler must not wait for one before
/// it has issued the loads above.
template<class T>
__device__ __forceinline__ void Loaded(T& v) {
  asm volatile("" : "+v"(v));
}
template<class T, std::size_t N>
__device__ __forceinline__ void Loaded(T (&v)[N]) {
#pragma unroll
  for (std::size_t i = 0; i < N; ++i)
    Loaded(v[i]);
}

/// A barrier for shared memory alone: __syncthreads would also wait for every
/// global load in flight.
__device__ __forceinline__ void SyncShared() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/// Values 4 i .. 4 i + 3.
__device__ __forceinline__ half4 Halves(const __half* p, std::size_t i) {
  return reinterpret_cast<const half4*>(p)[i];
}
__device__ __forceinline__ f32x4 Floats(const float* p, std::size_t i) {
  return reinterpret_cast<const f32x4*>(p)[i];
}

/// One stage of a Hadamard transform across a wave.
__device__ __forceinline__ float Butterfly(float v, int offset) {
  const int lane = threadIdx.x & (kWave - 1);
  const float p = XorLane(v, offset);
  return (lane & offset) ? (p - v) : (v + p);
}

// Fwht128Wave, stage for stage, for a wave whose lane l holds values 4 l ..
// 4 l + 3, one load or store.
__device__ __forceinline__ void Fwht128Fours(float (&v)[4]) {
  // Values that are products are rounded before the first sums.
#pragma unroll
  for (int j = 0; j < 4; ++j)
    asm volatile("" : "+v"(v[j]));
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int s = 1; s < kWave; s <<= 1)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = Butterfly(v[j], s);
  constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] *= kInvSqrt128;
}

/// Four consecutive inputs to shared memory, in the order of Stage.
__device__ __forceinline__ void StageFours(_Float16* xs, const float (&v)[4]) {
  half2_t* p = reinterpret_cast<half2_t*>(xs);
  p[0] = half2_t{static_cast<_Float16>(v[0]), static_cast<_Float16>(v[2])};
  p[1] = half2_t{static_cast<_Float16>(v[1]), static_cast<_Float16>(v[3])};
}

/// Some of a batch's slots.
template<int kSlots>
using SlotSet =
    std::conditional_t<(kSlots > 64), unsigned __int128, std::uint64_t>;

/// A number for each slot of a batch: lane l holds slot l's, 32 + l's, ..
template<int kSlots>
struct SlotValues {
  static constexpr int kPerLane = (kSlots + kWave - 1) / kWave;
  int v[kPerLane];
  /// Slot `slot`'s, in every lane.
  __device__ __forceinline__ int At(int slot) const {
    int at = v[0];
#pragma unroll
    for (int i = 1; i < kPerLane; ++i) {
      // Read first: a choice between addresses would put v into scratch.
      const int other = v[i];
      at = slot < i * kWave ? at : other;
    }
    return __builtin_amdgcn_readlane(at, slot & (kWave - 1));
  }
};

/// A walk through the distinct experts of a batch, in the order their first
/// slots come. All of it is uniform, and the same in every wave.
template<int kSlots>
struct ExpertWalk {
  using Set = SlotSet<kSlots>;
  Set left;                  // the slots whose experts are to come
  int slot = 0, expert = 0;  // the first slot of the expert
  Set slots = 0;             // all that selected it

  __device__ __forceinline__ explicit ExpertWalk(int n_slots)
      : left(~Set{0} >> (8 * static_cast<int>(sizeof(Set)) - n_slots)) {}
  __device__ __forceinline__ bool Next(const SlotValues<kSlots>& ids) {
    if (left == 0)
      return false;
    slot = __builtin_ctzg(left);
    expert = ids.At(slot);
    Set same = 0;
#pragma unroll
    for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i)
      same |= Set{__builtin_amdgcn_ballot_w32(ids.v[i] == expert)} << i * kWave;
    slots = left & same;
    left ^= slots;
    return true;
  }
};

/// ids[slot] for every slot of a batch.
template<int kSlots>
__device__ __forceinline__ SlotValues<kSlots> LoadIds(const std::int32_t* ids,
                                                      int n_slots) {
  const int lane = threadIdx.x & (kWave - 1);
  SlotValues<kSlots> values;
#pragma unroll
  for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i)
    values.v[i] = ids[min(i * kWave + lane, n_slots - 1)];
  return values;
}

/// Takes the lowest slot out of `slots`.
template<class Set>
__device__ __forceinline__ int TakeSlot(Set& slots) {
  const int slot = __builtin_ctzg(slots);
  slots &= slots - 1;
  return slot;
}

/// Adds block b of a quarter row times each of `n` > 0 staged inputs to acc.
template<int NB, class Format>
__device__ __forceinline__ void DotBlock(
    const typename Format::template Quarter<NB>& w, int b, int q,
    const typename Format::Operands& operands, const _Float16* xs,
    const float* sums, int n, f32x8& acc) {
  const typename Format::Open open(w, b, q, operands);
  int k = 0;
#pragma unroll 1
  do {
    const int i = k * NB + b;
    float sum = acc[k];
    sum = open.Dot(xs + i * 128, sums + i * 4, q, sum);
    acc[k] = sum;
  } while (++k < n);
}

// grid.x = slots * (ff / 128): per distinct expert and 128-row tile its gate
// rows, then its up rows, a pass of kGateUpThreads / 4 rows at a time;
// workgroups past the batch's distinct experts have nothing to do. A pass's
// rows come in one burst: 8 KiB in a row for each wave, which DRAM delivers up
// to a fifth faster than the same rows column by column.
constexpr int kGateUpThreads = 256;
/// Shared memory: for each token its input, rotated, the input's sums, and its
/// gate and up rows of the tile; then the tile's sign vectors.
template<int NB>
constexpr std::size_t GateUpSharedBytes(std::uint32_t n_tokens) {
  return n_tokens * std::size_t{NB * (128 * 2 + 4 * 4) + 256 * 4} + 3 * 128 * 2;
}

template<int NB, class Format>
__global__ __launch_bounds__(kGateUpThreads) void GateUpTileKernel(
    I4rExpertArgs a) {
  constexpr int kWaves = kGateUpThreads / kWave;
  constexpr int kRows = kGateUpThreads / 4;
  constexpr int kPasses = 256 / kRows;
  constexpr int kBlocks = (NB + kWaves - 1) / kWaves;  // that a wave stages
  extern __shared__ __attribute__((aligned(16))) _Float16 xs[];
  float* const sums = reinterpret_cast<float*>(xs + a.n_tokens * NB * 128);
  float* const part = sums + a.n_tokens * NB * 4;
  half4* const signs = reinterpret_cast<half4*>(part + a.n_tokens * 256);
  using Row = typename Format::template Row<NB>;
  const int tid = threadIdx.x & (kGateUpThreads - 1), q = tid % 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int lane = tid % kWave;
  const int tiles = a.ff / 128, tile = blockIdx.x % tiles;

  constexpr int kSlots = kMaxDecodeSlots<NB>;
  const int n_slots = a.n_tokens * a.used;
  const SlotValues<kSlots> ids = LoadIds<kSlots>(a.ids, n_slots);
  const auto block = [&](int c) { return min(wave + c * kWaves, NB - 1); };
  half4 su[kBlocks];
#pragma unroll
  for (int c = 0; c < kBlocks; ++c)
    su[c] = Halves(a.su_experts, block(c) * 32 + lane);
  half4 sg = Halves(a.sv_gate, tile * 32 + lane);
  half4 sv = Halves(a.sv_up, tile * 32 + lane);
  half4 sd = Halves(a.su_down, tile * 32 + lane);
  ExpertWalk<kSlots> walk(n_slots);
#pragma unroll 1
  for (int k = blockIdx.x / tiles; k >= 0; --k)
    if (!walk.Next(ids))
      return;
  const int n_mem = __builtin_popcountg(walk.slots);
  // Four values of each of kBatch members, for each block.
  constexpr int kBatch = 4;
  f32x16 x[kBlocks];
  const std::uint32_t inverse = 65535u / a.used + 1;
  auto slots = walk.slots;
  const auto load_inputs = [&] {
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      if (slots == 0)
        break;
      const std::uint32_t token = TakeSlot(slots) * inverse >> 16;
#pragma unroll
      for (int c = 0; c < kBlocks; ++c) {
        const f32x4 v = Floats(a.x + static_cast<std::size_t>(token) * NB * 128,
                               block(c) * 32 + lane);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          x[c][4 * i + j] = v[j];
      }
    }
  };
  load_inputs();
  const std::size_t offset =
      static_cast<std::size_t>(walk.expert) * Row::SlabBytes(a.ff);
  const std::uint8_t* const gate =
      a.gate_table != nullptr ? a.gate_table[walk.expert] : a.gate + offset;
  const std::uint8_t* const up =
      a.up_table != nullptr ? a.up_table[walk.expert] : a.up + offset;
  const auto row_of = [&](int pass) {
    return Row(pass * kRows < 128 ? gate : up, a.ff,
               tile * 128 + pass * kRows % 128 + tid / 4);
  };
  using Quarter = typename Format::template Quarter<NB>;
  Quarter w;
  w.Load(row_of(0), q);
  Loaded(su);
  Loaded(sg);
  Loaded(sv);
  Loaded(sd);
  Loaded(x);
  if (wave == 0) {
    signs[lane] = sg;
    signs[32 + lane] = sv;
    signs[64 + lane] = sd;
  }

#pragma unroll 1
  for (int first = 0;;) {
    const int end = min(first + kBatch, n_mem);
#pragma unroll
    for (int c = 0; c < kBlocks; ++c) {
      const int b = block(c);
#pragma unroll 1
      for (int i = first; i < end; ++i) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[j] = x[c][4 * (i - first) + j] * su[c][j];
        Loaded(v);
        // The sum of 32 values of the transform is 32 / sqrt(128) times one of
        // the 4-point transform of its inputs 0, 32, 64 and 96.
        const float sum = Butterfly(Butterfly(v[0], 8), 16);
        if (lane % 8 == 0)
          sums[(i * NB + b) * 4 + lane / 8] = sum * 2.8284271247461903f;
        Fwht128Fours(v);
        StageFours(xs + (i * NB + b) * 128 + 4 * lane, v);
      }
    }
    first = end;
    if (first == n_mem)
      break;
    load_inputs();
    Loaded(x);
  }
  SyncShared();

  const typename Format::Operands operands;
#pragma unroll 1
  for (int pass = 0;;) {
    // Blocks and inputs are loops that index registers: unrolled, the kernel
    // would outgrow what a launch finds in the instruction cache, which starts
    // empty.
    f32x8 acc{};
#pragma unroll 1
    for (int first = 0;;) {
      const int end = min(first + Quarter::kPart, NB);
#pragma unroll 1
      for (int b = first; b < end; ++b)
        DotBlock<NB, Format>(w, b, q, operands, xs, sums, n_mem, acc);
      if (end == NB)
        break;
      first = end;
      w.NextPart();
    }
#pragma unroll 1
    for (int i = 0; i < n_mem; ++i) {
      const float sum = SumRow(acc[i]);
      if (q == 0)
        part[i * 256 + pass * kRows + tid / 4] = sum;
    }
    if (++pass == kPasses)
      break;
    w.Load(row_of(pass), q);
  }
  SyncShared();

  // One wave per slot turns its gate and up rows into the down input, as
  // DownInput does.
  if (wave >= n_mem)
    return;
  slots = walk.slots;
  int slot = TakeSlot(slots);
#pragma unroll 1
  for (int i = 0; i < wave; ++i)
    slot = TakeSlot(slots);
  float g[4], u[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    g[j] = part[wave * 256 + 4 * lane + j];
    u[j] = part[wave * 256 + 128 + 4 * lane + j];
  }
  Fwht128Fours(g);
  Fwht128Fours(u);
  sg = signs[lane];
  sv = signs[32 + lane];
  sd = signs[64 + lane];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    g[j] = Silu(g[j] * sg[j]) * u[j] * sv[j] * sd[j];
  Fwht128Fours(g);
  reinterpret_cast<f32x4*>(a.gate_part + static_cast<std::size_t>(slot) *
                                             a.ff)[tile * 32 + lane] =
      f32x4{g[0], g[1], g[2], g[3]};
}

// grid.x = hidden / 128: a 128-row tile of every distinct expert, four lanes
// to a row, and with them the tile's output for every token. The slots' inputs
// are staged kDownGroup at a time, in the order their dot products come, while
// the group before is in use.
constexpr int kDownThreads = 512;
constexpr int kDownGroup = 8;
/// Shared memory: two groups' inputs, those inputs' sums, and the tile of every
/// slot.
template<int NB>
constexpr std::size_t DownSharedBytes(std::uint32_t n_slots) {
  return 2 * kDownGroup * NB * (128 * 2 + 4 * 4) +
         std::size_t{n_slots} * 128 * 4;
}

template<int NB, class Format>
__global__ __launch_bounds__(kDownThreads) void DownTileKernel(
    I4rExpertArgs a) {
  constexpr int kWaves = kDownThreads / kWave;
  constexpr int kGroup = kDownGroup;
  constexpr int kJobs = (kGroup * NB + kWaves - 1) / kWaves;
  extern __shared__ __attribute__((aligned(16))) _Float16 xs[];
  float* const sums = reinterpret_cast<float*>(xs + 2 * kGroup * NB * 128);
  float* const part = sums + 2 * kGroup * NB * 4;
  using Row = typename Format::template Row<NB>;
  const int tid = threadIdx.x & (kDownThreads - 1), q = tid % 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int lane = tid % kWave;
  const int tile = blockIdx.x;
  constexpr int kUsed = kMaxDecodeUsed<NB>, kSlots = kMaxDecodeSlots<NB>;
  const int n_slots = a.n_tokens * a.used;

  // Besides the ids, what the end of the kernel reads: one wave per token.
  const SlotValues<kSlots> ids = LoadIds<kSlots>(a.ids, n_slots);
  ExpertWalk<kSlots> use(n_slots);
  const int token = min(wave, static_cast<int>(a.n_tokens) - 1);
  float weights[kUsed];
#pragma unroll
  for (int e = 0; e < kUsed; ++e)
    weights[e] =
        a.weights[token * a.used + min(e, static_cast<int>(a.used) - 1)];
  float gate = a.shared_gate[std::size_t(token) * a.shared_gate_stride];
  f32x4 shared =
      Floats(a.shared_out + std::size_t(token) * a.hidden, tile * 32 + lane);
  half4 sv = Halves(a.sv_down, tile * 32 + lane);

  // A wave stages the blocks wave, wave + kWaves, .. of a group's slots.
  struct Inputs {
    f32x4 x[kJobs];
  };
  const auto load_inputs = [&](std::uint64_t group) {
    Inputs in;
#pragma unroll
    for (int c = 0; c < kJobs; ++c) {
      const int job = min(wave + c * kWaves, kGroup * NB - 1);
      const int slot =
          static_cast<int>(group >> 8 * (job / NB)) & (kSlots > 64 ? 127 : 63);
      in.x[c] = Floats(a.gate_part, (slot * NB + job % NB) * 32 + lane);
    }
    return in;
  };
  const auto store_inputs = [&](int buffer, Inputs in) {
    Loaded(in.x);
#pragma unroll
    for (int c = 0; c < kJobs; ++c) {
      const int job =
          buffer * kGroup * NB + min(wave + c * kWaves, kGroup * NB - 1);
      const float v[4] = {in.x[c].x, in.x[c].y, in.x[c].z, in.x[c].w};
      StageFours(xs + job * 128 + 4 * lane, v);
      // The sum of 32 consecutive values, eight lanes', pair by pair.
      float pairs[2] = {v[0] + v[1], v[2] + v[3]};
      Loaded(pairs);
      float sum = pairs[0] + pairs[1];
#pragma unroll
      for (int d = 1; d < 8; d <<= 1)
        sum += XorLane(sum, d);
      if (lane % 8 == 0)
        sums[4 * job + lane / 8] = sum;
    }
  };
  // The next group of slots in the order of the walk, a byte each. An expert's
  // are never split.
  ExpertWalk<kSlots> stage = use;
  const auto next_group = [&] {
    std::uint64_t group = 0;
    int size = 0;
#pragma unroll 1
    while (stage.left != 0) {
      ExpertWalk<kSlots> expert = stage;
      expert.Next(ids);
      if (size + __builtin_popcountg(expert.slots) > kGroup)
        break;
      stage = expert;
#pragma unroll 1
      for (auto slots = expert.slots; slots != 0; ++size)
        group |= std::uint64_t(TakeSlot(slots)) << 8 * size;
    }
    return group;
  };
  // Two groups are staged at first, and a third is on its way: before the
  // weights, or its first use would wait for them.
  Inputs in[2];
#pragma unroll
  for (Inputs& i : in)
    i = load_inputs(next_group());
  bool more = stage.left != 0;
  Inputs later = load_inputs(next_group());

  // Where the experts' matrices are: found by all lanes at once.
  const auto slab_of = [&](int expert) {
    return reinterpret_cast<std::uint64_t>(
        a.down_table != nullptr ? a.down_table[expert]
                                : a.down + static_cast<std::size_t>(expert) *
                                               Row::SlabBytes(a.hidden));
  };
  SlotValues<kSlots> slab_low, slab_high;
#pragma unroll
  for (int i = 0; i < SlotValues<kSlots>::kPerLane; ++i) {
    const std::uint64_t slab = slab_of(ids.v[i]);
    slab_low.v[i] = static_cast<int>(slab);
    slab_high.v[i] = static_cast<int>(slab >> 32);
  }
  const auto row_of = [&](ExpertWalk<kSlots>& walk) {
    // Past the last expert, whatever: a load that may not be made would have
    // others wait.
    if (!walk.Next(ids))
      return Row(a.shared_out);
    const std::uint64_t slab =
        std::uint64_t{static_cast<std::uint32_t>(slab_high.At(walk.slot))}
            << 32 |
        static_cast<std::uint32_t>(slab_low.At(walk.slot));
    return Row(reinterpret_cast<const std::uint8_t*>(slab), a.hidden,
               tile * 128 + tid / 4);
  };
  // Two experts' rows are on the way or in use; a block's registers take the
  // next one's as soon as they are free.
  constexpr int kAhead = 2;
  typename Format::template Quarter<NB> w[kAhead];
  ExpertWalk<kSlots> fetch = use;
#pragma unroll
  for (int k = 0; k < kAhead; ++k) {
    const Row row = row_of(fetch);
#pragma unroll
    for (int b = 0; b < NB; ++b)
      w[k].Replace(row, b, q);
  }
  Loaded(weights);
  Loaded(gate);
  Loaded(shared);
  Loaded(sv);
#pragma unroll
  for (int i = 0; i < 2; ++i)
    store_inputs(i, in[i]);
  SyncShared();

  const typename Format::Operands operands;
  int buffer = 0, at = 0;  // the next input
  while (use.left != 0) {
#pragma unroll
    for (int k = 0; k < kAhead; ++k) {
      // Past the last expert the registers hold nothing, and n is 0. Leaving
      // the loop here would give the compiler a way round the loads below.
      const int n = !use.Next(ids) ? 0 : __builtin_popcountg(use.slots);
      if (at + n > kGroup) {
        // On to the next group, which is staged; the buffer of the one before
        // is free.
        SyncShared();
        buffer ^= 1;
        at = 0;
        if (more) {
          store_inputs(buffer ^ 1, later);
          more = stage.left != 0;
          if (more)
            later = load_inputs(next_group());
        }
      }
      const Row next = row_of(fetch);
      const int first = (buffer * kGroup + at) * NB;
      f32x8 acc{};
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        w[k].Await(b);
        if (n > 0)
          DotBlock<NB, Format>(w[k], b, q, operands, xs + first * 128,
                               sums + first * 4, n, acc);
        w[k].Replace(next, b, q);
      }
      at += n;
      auto slots = use.slots;
#pragma unroll 1
      for (int i = 0; i < n; ++i) {
        const float sum = SumRow(acc[i]);
        const int slot = TakeSlot(slots);
        if (q == 0)
          part[slot * 128 + tid / 4] = sum;
      }
    }
  }
  SyncShared();

  // out = sv_down * Hn(sum of the token's weighted slot outputs) plus the
  // gated shared expert, as Combine has it.
  if (wave >= static_cast<int>(a.n_tokens))
    return;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int e = 0; e < kUsed; ++e)
    if (e < static_cast<int>(a.used))
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sum[j] = fmaf(weights[e],
                      part[(token * a.used + e) * 128 + 4 * lane + j], sum[j]);
  Fwht128Fours(sum);
  gate = Sigmoid(gate);
  reinterpret_cast<f32x4*>(a.out +
                           std::size_t(token) * a.hidden)[tile * 32 + lane] =
      f32x4{fmaf(gate, shared.x, sum[0] * sv[0]),
            fmaf(gate, shared.y, sum[1] * sv[1]),
            fmaf(gate, shared.z, sum[2] * sv[2]),
            fmaf(gate, shared.w, sum[3] * sv[3])};
}

/// Whether the tile kernels take a decode batch.
bool DecodeTiles(const I4rExpertArgs& a) {
  bool fits = false;
  WithExpertFormat<true>(ExpertFormats{}, a.gate_type, a.hidden,
                         [&]<int NB, class F>() {
                           fits = F::kRotated && a.used <= kMaxDecodeUsed<NB>;
                         });
  return fits && a.n_tokens <= kMaxDecodeTokens;
}

// Prompt passes: the slots are grouped by expert on the device, and each
// tile of an expert's slots (64 tokens, 128 from 4,096-token passes) is a
// work item. A workgroup takes one item and 256 rows of the expert's matrix
// (for gate and up, 128 gate rows and the matching 128 up rows, so it also
// finishes them), decodes the codes to f16 in registers and multiplies on
// the matrix cores. Down writes each slot's output; CombineKernel then
// combines every token.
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

// The two row tiles of a wave.
template<int NB, class Format>
struct Rows {
  const typename Format::template Row<NB> row[2];
  __device__ void Load(int b, typename Format::Block (&w)[2]) const {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      w[i].Load(row[i], b);
  }
};

// One staged part of a 128-value block against the wave's two row tiles,
// for the item's filled 16-token groups (all of them with kFull).
template<int kTok, bool kFull, class Block>
__device__ __forceinline__ void PromptStage(const typename Tile<kTok>::Lds& s,
                                            int buf, const Block (&w)[2],
                                            v8f (&acc)[2][kTok / 16],
                                            int n_groups, int stage) {
  using T = Tile<kTok>;
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int kk = 0; kk < T::kStage / 16; ++kk) {
    const int part = T::kStages == 1 ? kk : stage * 4 + kk;
    const v16h a0 = w[0].Weights(kk & 3, part);
    const v16h a1 = w[1].Weights(kk & 3, part);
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

// xr = Hn(su * x) per 128-value block, in f16: gate and up's input. Without
// kRotated it is x.
template<bool kRotated>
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
    v[j] = Signed<kRotated>(a.x_half != nullptr
                                ? __half2float(a.x_half[half + lane + 32 * j])
                                : a.x[base + lane + 32 * j],
                            a.su_experts, b * 128 + lane + 32 * j);
  Rotate<kRotated>(v);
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
template<int NB, int kTok, bool kFull, typename X, class Format, typename Fetch,
         typename Put>
__device__ __forceinline__ void PromptWalk(typename Tile<kTok>::Lds& s,
                                           const Rows<NB, Format>& rows,
                                           v8f (&acc)[2][kTok / 16],
                                           int n_groups, Fetch fetch, Put put) {
  using T = Tile<kTok>;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j)
      acc[i][j] = v8f{};
  typename Format::Block w[2], next[2];
  rows.Load(0, w);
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
        rows.Load(g + 1, next);
      fetch(g + 1, x);
    }
    PromptStage<kTok, kFull>(s, g & 1, w, acc, n_groups, stage);
    if (more) {
      put((g + 1) & 1, x);
      if constexpr (kTok == 64) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
          w[i] = next[i];
      } else if (stage == T::kStages - 1) {
        rows.Load(g / T::kStages + 1, w);
      }
    }
    __syncthreads();
  }
}

// grid.x = (ff / 128) * items. 128-token items write the down input in f16.
template<int NB, class Format, int kTok>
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
    return typename Format::template Row<NB>(
        r < 128 ? a.gate : a.up, r < 128 ? a.gate_table : a.up_table, a.ff,
        it.expert, tile * 128 + (r & 127));
  };
  const Rows<NB, Format> rows{{expert_row(0), expert_row(1)}};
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
      DownInput<Format::kRotated>(a, tile, g, u);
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
template<int NB, class Format, int kTok, bool kHalf, bool kRot, bool kFull>
__device__ __forceinline__ void DownPromptBody(const I4rExpertArgs& a,
                                               typename Tile<kTok>::Lds& s,
                                               const Item& it, int tile) {
  using T = Tile<kTok>;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  const auto expert_row = [&](int i) {
    return typename Format::template Row<NB>(
        a.down, a.down_table, a.hidden, it.expert,
        tile * kTileRows + (2 * wave + i) * 16 + (lane & 15));
  };
  const Rows<NB, Format> rows{{expert_row(0), expert_row(1)}};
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
template<int NB, class Format, int kTok, bool kHalf, bool kRot>
__global__ __launch_bounds__(kThreads) void DownPromptKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) typename Tile<kTok>::Lds s;
  const int tiles = a.hidden / kTileRows, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  // Full 128-token items skip the per-group checks.
  if constexpr (kTok == 128)
    if (it.n_tok == kTok)
      return DownPromptBody<NB, Format, kTok, kHalf, kRot, true>(a, s, it,
                                                                 tile);
  DownPromptBody<NB, Format, kTok, kHalf, kRot, false>(a, s, it, tile);
}

// One wave per (token, 128-row tile), as the decode combine. T is the slot
// output type DownPromptKernel wrote.
template<typename T, bool kRotated>
__global__ __launch_bounds__(256) void CombineKernel(I4rExpertArgs a,
                                                     int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w < total)
    Combine<T, kRotated>(a, w / (a.hidden / 128), w % (a.hidden / 128));
}

#define GUFO_EXPERT_LAUNCH(kernel, hidden, type, width, grid, a, stream, ...) \
  (WithExpertFormat<hidden>(ExpertFormats{}, type, width,                     \
                            [&]<int NB, class F>() {                          \
                              kernel<NB, F __VA_OPT__(, ) __VA_ARGS__>        \
                                  <<<grid, kThreads, 0, stream>>>(a);         \
                            }) &&                                             \
   hipGetLastError() == hipSuccess)

#define GUFO_TILE_LAUNCH(kernel, hidden, type, width, grid, threads, shared, \
                         a, stream)                                          \
  (WithExpertFormat<hidden>(ExpertFormats{}, type, width,                    \
                            [&]<int NB, class F>() {                         \
                              if constexpr (F::kRotated)                     \
                                kernel<NB, F>                                \
                                    <<<grid, threads, shared, stream>>>(a);  \
                            }) &&                                            \
   hipGetLastError() == hipSuccess)

}  // namespace

bool ExpertsSupported(std::uint32_t type, std::uint32_t hidden,
                      std::uint32_t ff) {
  const auto listed = []<int NB, class F>() {};
  return WithExpertFormat<true>(ExpertFormats{}, type, hidden, listed) &&
         WithExpertFormat<false>(ExpertFormats{}, type, ff, listed);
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
    if (RotatedExperts(ExpertFormats{}, a.gate_type))
      RotateInputKernel<true><<<(blocks + 7) / 8, 256, 0, stream>>>(a, blocks);
    else
      RotateInputKernel<false><<<(blocks + 7) / 8, 256, 0, stream>>>(a, blocks);
    const std::uint32_t grid = (a.ff / 128) * items;
    return tile == 128
               ? GUFO_EXPERT_LAUNCH(GateUpPromptKernel, true, a.gate_type,
                                    a.hidden, grid, a, stream, 128)
               : GUFO_EXPERT_LAUNCH(GateUpPromptKernel, true, a.gate_type,
                                    a.hidden, grid, a, stream, 64);
  }
  if (DecodeTiles(a))
    return GUFO_TILE_LAUNCH(GateUpTileKernel, true, a.gate_type, a.hidden,
                            a.n_tokens * a.used * (a.ff / 128), kGateUpThreads,
                            GateUpSharedBytes<NB>(a.n_tokens), a, stream);
  return GUFO_EXPERT_LAUNCH(GateUpKernel, true, a.gate_type, a.hidden,
                            a.n_tokens * a.used * (a.ff / 32), a, stream);
}

bool I4rDown(const I4rExpertArgs& a, hipStream_t stream) {
  if (const int tile = PromptTile(a); tile != 0) {
    const std::uint32_t items =
        I4rPromptItems(a.n_tokens * a.used, a.n_experts);
    // Slot outputs are f16 rows; with rotated_slots they are final and leave
    // the MoE epilogue to the caller's combine. An unrotated format's always
    // are final.
    const bool rotated = RotatedExperts(ExpertFormats{}, a.down_type);
    const bool rot = a.rotated_slots && rotated;
    const std::uint32_t grid = (a.hidden / kTileRows) * items;
    const auto down = [&]<int kTok, bool kRot>() {
      return GUFO_EXPERT_LAUNCH(DownPromptKernel, false, a.down_type, a.ff,
                                grid, a, stream, kTok, true, kRot);
    };
    const bool launched = tile == 128
                              ? (rot ? down.template operator()<128, true>()
                                     : down.template operator()<128, false>())
                              : (rot ? down.template operator()<64, true>()
                                     : down.template operator()<64, false>());
    if (!launched)
      return false;
    if (a.rotated_slots)
      return true;  // the caller sums the slot rows
    const int total = a.n_tokens * (a.hidden / 128);
    if (rotated)
      CombineKernel<_Float16, true>
          <<<(total + 7) / 8, 256, 0, stream>>>(a, total);
    else
      CombineKernel<_Float16, false>
          <<<(total + 7) / 8, 256, 0, stream>>>(a, total);
    return hipGetLastError() == hipSuccess;
  }
  if (DecodeTiles(a))
    return GUFO_TILE_LAUNCH(
        DownTileKernel, false, a.down_type, a.ff, a.hidden / 128, kDownThreads,
        DownSharedBytes<NB>(a.n_tokens * a.used), a, stream);
  return GUFO_EXPERT_LAUNCH(DownKernel, false, a.down_type, a.ff,
                            a.n_tokens * (a.hidden / 128) * a.used * 2, a,
                            stream);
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
