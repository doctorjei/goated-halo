// Matrix-vector products for trellis-coded weights, read in place (see
// ht_dense.hpp). The kernels are templates over a format, which says how a
// tile's bits and values are laid out (projection_formats.hip.hpp). Tiles of 16
// x 16 values are ordered band (128 rows), column of tiles, row of tiles.
//
// Decode batches (HtGroupKernel):
//   * One workgroup owns one 128-row band and a contiguous slice of the input,
//     in blocks of 128 columns; the host picks the split per matrix shape. A
//     wave stages a block for every token: x * su, a 128-point Hadamard
//     transform in registers, rounded to f16 into shared memory.
//   * While weights stream, a load waits a microsecond or more behind them,
//     whatever its size: a wave issues every load, its first codes included,
//     before it uses one.
//   * A step is two columns of tiles, the upper or the lower four of each: two
//     runs of 640 bytes, which a wave reads as whole cache lines. The waves
//     take the slice's steps in turn. A lane needs words that others loaded,
//     so codes pass through shared memory; the next step's are requested as
//     soon as they are there.
//   * The codebook is computed in registers (trellis_tiles.hip.hpp). Packed f16
//     dot products accumulate into f32, 8 rows x T tokens a lane. Lanes that
//     share a row add up, then the waves, through shared memory, each in a
//     place of its own, in a fixed order after one barrier.
//   * With a split input, workgroups write partial sums, and the last one to
//     finish a token's band (arrival counter, which it resets) adds them in a
//     fixed order. One wave per token applies the output transform and sv. No
//     floating-point atomics, no second launch.
//   * Every launch starts with an empty instruction cache, of which 8 KB are
//     filled in advance: larger kernels wait for their code.

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/projection_formats.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr int kWave = 32;
// One plan per matrix shape, the same at every token count: a launch's
// reduction order then does not depend on the batch, and a verify batch
// gives bit for bit the single-token results (speculative decoding never
// changes greedy output). A band's input is split only to reach about 80
// workgroups, which all run at once on gfx1151 at every token count (four per
// WGP), and not below 512 columns: each split costs a staging and a partial
// sum. Measured best or within 2% of it on every shape of Qwen4-35B-A3B at 1,
// 2, 4 and 8 tokens. Slices of up to 2,560 columns fit shared memory.
constexpr int kTargetWorkgroups = 80;
constexpr int kMinBlocks = 4;
constexpr int kMaxBlocks = 16;
constexpr int kMaxThreads = kMaxBlocks * kWave;
constexpr int kMaxTokens = static_cast<int>(kHtMaxTokens);
constexpr int kMaxGroup = kHtMaxGroup;
constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ float Dot2(half2_t a, half2_t b, float c) {
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

// 128-point Hadamard transform on one wave; lane l holds v[j] = x[l + 32 j].
// The lanes trade values through XorLane (kernels_common.hip.hpp): register
// moves, bitwise as __shfl_xor.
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
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = (a + c) * kInvSqrt128;
  v[2] = (a - c) * kInvSqrt128;
  v[1] = (b + d) * kInvSqrt128;
  v[3] = (b - d) * kInvSqrt128;
}

/// True in every lane of the last of `expected` waves to get here, which sees
/// what the others stored before, and resets the counter.
__device__ __forceinline__ bool LastArrival(unsigned* counter, int expected) {
  __threadfence();
  int before = 0;
  if ((threadIdx.x & (kWave - 1)) == 0) {
    before = static_cast<int>(atomicAdd(counter, 1u));
    if (before == expected - 1)
      atomicExch(counter, 0u);
  }
  const bool last = __builtin_amdgcn_readfirstlane(before) == expected - 1;
  if (last)
    __threadfence();
  return last;
}

/// Global memory (address space 1): through a generic pointer the compiler
/// emits flat loads, which shared-memory waits also wait for.
template<class T>
using Global = const __attribute__((address_space(1))) T;
typedef std::uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));
/// The same at any word.
typedef std::uint32_t u32x2a __attribute__((ext_vector_type(2), aligned(4)));
typedef std::uint32_t u32x4a __attribute__((ext_vector_type(4), aligned(4)));

/// Four values, one load or store of a lane.
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x32 __attribute__((ext_vector_type(32)));
typedef _Float16 half4 __attribute__((ext_vector_type(4)));

/// A register takes its value here: the compiler neither waits for it earlier
/// nor folds what made it into what follows.
template<class V>
__device__ __forceinline__ void Pin(V& v) {
  asm volatile("" : "+v"(v));
}

/// A barrier for shared memory alone: __syncthreads would also wait for every
/// global load in flight.
__device__ __forceinline__ void SyncShared() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/// Fwht128Wave, stage for stage, for a wave whose lane l holds values 4 l ..
/// 4 l + 3.
__device__ __forceinline__ void Fwht128Fours(f32x4& v) {
  const int lane = threadIdx.x & (kWave - 1);
  // Values that are products are rounded before the first sums.
  Pin(v);
  const float a = v.x + v.y, b = v.x - v.y;
  const float c = v.z + v.w, d = v.z - v.w;
  float r[4] = {a + c, b + d, a - c, b - d};
#pragma unroll
  for (int s = 1; s < kWave; s <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = XorLane(r[j], s);
      r[j] = (lane & s) ? (p - r[j]) : (r[j] + p);
    }
  }
  v = f32x4{r[0] * kInvSqrt128, r[1] * kInvSqrt128, r[2] * kInvSqrt128,
            r[3] * kInvSqrt128};
}

// Up to kMaxGroup matrices that read the same input share one launch; each
// owns a contiguous range of workgroups, its own split and scratch.
struct GroupPart {
  const std::uint8_t* codes;
  const float* su;
  const float* sv;
  float* out;
  float* partials;
  unsigned* counters;
  int begin;   // its first workgroup
  int splits;  // of the input
  int per;     // blocks of 128 inputs to a split
  int out_stride;
};
struct GroupPlan {
  GroupPart part[kMaxGroup];
  const float* x;
  int count;
  int cols;
  int x_stride;
};

/// Bytes of shared memory that a wave stages its codes in: a step's tiles,
/// each behind a copy of its last word, which the first lane reads before the
/// tile's first.
template<class F>
inline constexpr int kStagedCodes = 8 * (F::Lane::kWords + 1) * 4;

// Shared memory of one workgroup: the rotated inputs, f16, block by block and
// token by token, then a step's codes for each wave; when both are used, over
// them the sums of each pair of waves.
template<class F>
std::size_t SharedBytes(int tokens, int per, int waves) {
  return std::max<std::size_t>(
      static_cast<std::size_t>(tokens) * per * 128 * 2 +
          static_cast<std::size_t>(waves) * kStagedCodes<F>,
      static_cast<std::size_t>(waves / 2) * tokens * 128 * 4);
}

template<int T, class F>
__global__ __launch_bounds__(kMaxThreads) void HtGroupKernel(GroupPlan g) {
  extern __shared__ __align__(16) unsigned char shared[];
  using Lane = typename F::Lane;
  constexpr int kTileBytes = Lane::kWords * 4;
  constexpr int kColBytes = 8 * kTileBytes;  // a column of tiles of a band
  static_assert(F::kStepCols == 2 && kTileBytes == 160);
  const int lane = threadIdx.x & (kWave - 1);
  const int wave = threadIdx.x / kWave, waves = blockDim.x / kWave;

  int mi = 0;
  while (mi + 1 < g.count &&
         static_cast<int>(blockIdx.x) >= g.part[mi + 1].begin)
    ++mi;
  const GroupPart a = g.part[mi];
  const int block = static_cast<int>(blockIdx.x) - a.begin;
  const int band = block / a.splits, split = block % a.splits;
  const int first = split * a.per;
  const int nb = min(g.cols / 128, first + a.per) - first;

  // Everything the kernel reads is on its way before any of it is used: while
  // weights stream, a load waits a microsecond or more behind them. A wave
  // stages one block for every token, and finishes one token.
  const bool stages = wave < nb;
  f32x4 su, sv;
  f32x32 x;  // four values a token
  if (wave < T)
    sv = reinterpret_cast<const f32x4*>(a.sv + band * 128)[lane];
  if (stages) {
    const int at = (first + wave) * 128;
    su = reinterpret_cast<const f32x4*>(a.su + at)[lane];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const f32x4 v = reinterpret_cast<const f32x4*>(
          g.x + static_cast<std::size_t>(t) * g.x_stride + at)[lane];
      x[4 * t] = v.x;
      x[4 * t + 1] = v.y;
      x[4 * t + 2] = v.z;
      x[4 * t + 3] = v.w;
    }
  }

  // The codes of a step are two runs of four tiles, 640 bytes each, from
  // neighboring columns of tiles: whole lines, read past the caches, 40 bytes
  // a lane. Unit u of the step's 80 (16 bytes each) is lane u's in the first
  // load, lane u - 32's in the second; the third takes half units.
  const int pairs = nb * 4;      // of columns of tiles
  const int groups = waves / 2;  // of waves, one for each pair in turn
  const auto* codes =
      (Global<std::uint8_t>*)(a.codes) +
      (static_cast<std::size_t>(band) * (g.cols / 16) + first * 8) * kColBytes +
      (wave & 1) * (kColBytes / 2);
  const auto offset = [](int unit) {
    return static_cast<std::uint32_t>(unit * 16 + unit / 40 * (kColBytes / 2));
  };
  const std::uint32_t off0 = offset(lane), off1 = offset(32 + lane);
  const std::uint32_t off2 = offset(64) + lane * 8;
  u32x4 c0, c1;
  u32x2 c2;
  const auto load = [&](int pair) {
    const auto* p = codes + static_cast<std::size_t>(pair) * (2 * kColBytes);
    c0 = __builtin_nontemporal_load(reinterpret_cast<Global<u32x4>*>(p + off0));
    c1 = __builtin_nontemporal_load(reinterpret_cast<Global<u32x4>*>(p + off1));
    c2 = __builtin_nontemporal_load(reinterpret_cast<Global<u32x2>*>(p + off2));
  };
  load(min(wave / 2, pairs - 1));

  auto* xs = reinterpret_cast<_Float16*>(shared);
  if (stages) {
    Pin(su);
    Pin(x);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
      f32x4 v = {x[4 * t] * su.x, x[4 * t + 1] * su.y, x[4 * t + 2] * su.z,
                 x[4 * t + 3] * su.w};
      Fwht128Fours(v);
      reinterpret_cast<half4*>(xs + (wave * T + t) * 128)[lane] =
          half4{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
    }
  }
  SyncShared();

  // Places of the codes in the wave's shared memory. Word w of the step lies
  // at word w + w / kWords + 1.
  unsigned char* const staged =
      shared + T * 256 * a.per + wave * kStagedCodes<F>;
  const auto place = [&](int word) {
    return (word + word / Lane::kWords + 1) * 4;
  };
  // Where the last word of a part goes once more: before the tile that it
  // ends, or else to its own place.
  const auto again = [&](int word) {
    return (word + 1) % Lane::kWords == 0 ? place(word) - kTileBytes
                                          : place(word);
  };
  const int put0 = place(4 * lane), put1 = place(128 + 4 * lane);
  const int put2 = place(256 + 2 * lane);
  const int end0 = again(4 * lane + 3), end1 = again(131 + 4 * lane);
  const int end2 = again(257 + 2 * lane);
  const int window = Lane::Place(lane);
  const int shift = Lane::Shift(lane);
  const Mul1Operands mul1;

  // Eight sums a lane, over the pairs of the wave's group in their order.
  float acc[8][T];
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
      acc[r][t] = 0.0f;
#pragma unroll 1
  for (int pair = wave / 2; pair < pairs;) {
    Pin(c0);
    Pin(c1);
    Pin(c2);
    *reinterpret_cast<u32x4a*>(staged + put0) = c0;
    *reinterpret_cast<std::uint32_t*>(staged + end0) = c0.w;
    *reinterpret_cast<u32x4a*>(staged + put1) = c1;
    *reinterpret_cast<std::uint32_t*>(staged + end1) = c1.w;
    *reinterpret_cast<u32x2a*>(staged + put2) = c2;
    *reinterpret_cast<std::uint32_t*>(staged + end2) = c2.y;
    asm volatile("" ::: "memory");
    const half2_t* in = reinterpret_cast<const half2_t*>(
        xs + ((pair >> 2) * T * 128 + (pair & 3) * 32 + F::Column(lane)));
    pair += groups;
    if (pair < pairs)
      load(pair);

    half2_t xin[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        xin[t][k] = in[t * 64 + F::kPairStep * k];
    Lane words[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      words[i].Load(staged + window + i * (kTileBytes + 4));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      half2_t values[4];
      Mul1Pairs(words[i].Window(shift), mul1, values);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int row = F::Sum(i % 4, k), at = F::Input(i / 4, k);
#pragma unroll
        for (int t = 0; t < T; ++t)
          acc[row][t] = Dot2(values[k], xin[t][at], acc[row][t]);
      }
    }
  }
  SyncShared();

  // Lanes that share a row add up; then each pair of waves leaves its sums in
  // a place of its own, and after a barrier they add in the pairs' order, so
  // the result is deterministic.
  float* const sums = reinterpret_cast<float*>(shared);
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float* const s = sums + (wave / 2 * T + t) * 128 + (wave & 1) * 64 +
                     F::GatheredRow(lane);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      s[r * 16] = F::Gather(acc, r, t, lane);
  }
  SyncShared();

  // One wave a token.
  if (wave >= T)
    return;
  f32x4 out = {0.0f, 0.0f, 0.0f, 0.0f};
  const auto* own = reinterpret_cast<const f32x4*>(sums + wave * 128) + lane;
#pragma unroll 1
  for (int p = 0; p < groups; p += 4) {
    f32x4 part[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      part[i] = own[(p + i) * T * 32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out += part[i];
      Pin(out);
    }
  }
  if (a.splits > 1) {
    // The last workgroup to finish a token's band adds the splits' sums, in
    // their order.
    f32x4* const partials = reinterpret_cast<f32x4*>(a.partials) +
                            (band * T + wave) * a.splits * 32 + lane;
    partials[split * 32] = out;
    if (!LastArrival(a.counters + band * T + wave, a.splits))
      return;
    out = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int p = 0; p < a.splits; p += 4) {
      f32x4 part[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        part[i] = partials[min(p + i, a.splits - 1) * 32];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (p + i < a.splits)
          out += part[i];
        Pin(out);
      }
    }
  }
  Fwht128Fours(out);
  reinterpret_cast<f32x4*>(a.out +
                           static_cast<std::size_t>(wave) * a.out_stride +
                           band * 128)[lane] = out * sv;
}

struct Plan {
  int splits;
  int per;
  int waves;
};

Plan PlanFor(int rows, int cols) {
  const int nblk = cols / 128;
  const int splits =
      std::max({1, (nblk + kMaxBlocks - 1) / kMaxBlocks,
                std::min(kTargetWorkgroups / (rows / 128), nblk / kMinBlocks)});
  const int per = (nblk + splits - 1) / splits;
  int waves = 8;
  while (waves < per)
    waves *= 2;
  return {(nblk + per - 1) / per, per, waves};
}

// The full weights W = diag(sv) . Hn . M . Hn . diag(su) / 128 as f16,
// one workgroup per 128 x 128 block (band, column block). Each wave decodes
// one 16-column tile column (all 8 row tiles; the 16 word loads are issued
// before any decoding) and the block's codebook values (exact in f16) go to an
// f16 LDS tile. Each row then gets the column-side 128-point transform in
// f32 (rounded back to f16 in LDS), each column the row-side transform, and
// sv[r] * su[c] scales the result before the f16 store. The tile is 32 KiB
// (several workgroups per compute unit) and XOR-swizzled (column ^ row % 32
// on 2-byte elements, in pairs) against bank conflicts on both passes.
// kQ8 stores those f16 values as Q8_0 blocks instead: the eight lanes of a
// row's 32 columns share their largest magnitude, and each writes its four
// codes (the block's scale from its first lane).
template<class F>
__device__ __forceinline__ int Sw(int r, int c) {
  return r * 128 + (c ^ (F::Spread(r) << 1));
}

/// f16 -> f32 keeping subnormals, as the host's Q8_0 quantizer does:
/// v_cvt_f32_f16 flushes them under this file's fast-math denormal mode.
__device__ __forceinline__ float WidenExact(_Float16 h) {
  const std::uint16_t b = __builtin_bit_cast(std::uint16_t, h);
  if ((b & 0x7C00u) != 0)
    return static_cast<float>(h);
  const float m = static_cast<float>(b & 0x3FFu) * 0x1p-24f;
  return (b & 0x8000u) != 0 ? -m : m;
}

template<bool kQ8, class F>
__global__ __launch_bounds__(256) void HtDecodeRotatedKernel(
    const std::uint32_t* __restrict__ words, const float* __restrict__ su,
    const float* __restrict__ sv, int cols, void* __restrict__ out, int ld) {
  __shared__ _Float16 tile[128 * 128];  // 32 KiB
  const int nblk = cols / 128;
  const int band = blockIdx.x / nblk;
  const int cb = blockIdx.x % nblk;
  const int col_tiles = cols / 16;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  {
    using Lane = typename F::Lane;
    const int ct = cb * 8 + wave;
    const std::uint32_t* t0 =
        words +
        ((static_cast<std::size_t>(band) * col_tiles + ct) * 8) * Lane::kWords;
    Lane cur[8];
#pragma unroll
    for (int rt = 0; rt < 8; ++rt)
      cur[rt].Load(t0 + rt * Lane::kWords, lane);
    const int c0 = wave * 16 + F::Column(lane);
    const Mul1Operands mul1;
    const int shift = Lane::Shift(lane);
    TrellisWindow bits[8];
#pragma unroll
    for (int rt = 0; rt < 8; ++rt)
      bits[rt] = cur[rt].Window(shift);
#pragma unroll
    for (int rt = 0; rt < 8; ++rt) {
      half2_t pair[4];
      Mul1Pairs(bits[rt], mul1, pair);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rt * 16 + F::Row(lane, k);
        const int c = c0 + 2 * F::kPairStep * F::Input(0, k);
        *reinterpret_cast<half2_t*>(&tile[Sw<F>(r, c)]) = pair[k];
      }
    }
  }
  __syncthreads();
  // Column-side transform: each row's 128 values (f32 in registers).
#pragma unroll 1
  for (int r = wave; r < 128; r += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = static_cast<float>(tile[Sw<F>(r, lane + 32 * j)]);
    Fwht128Wave(v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      tile[Sw<F>(r, lane + 32 * j)] = static_cast<_Float16>(v[j]);
  }
  __syncthreads();
  // Row-side transform per column and the scales, back into the tile.
#pragma unroll 1
  for (int c = wave; c < 128; c += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = static_cast<float>(tile[Sw<F>(lane + 32 * j, c)]);
    Fwht128Wave(v);
    const float scol = su[cb * 128 + c];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = lane + 32 * j;
      tile[Sw<F>(r, c)] =
          static_cast<_Float16>(v[j] * sv[band * 128 + r] * scol);
    }
  }
  __syncthreads();
  // Coalesced stores: each wave writes whole rows (lane l: columns 4l..4l+3).
#pragma unroll 1
  for (int r = wave; r < 128; r += 8) {
    const half2_t a0 =
        *reinterpret_cast<const half2_t*>(&tile[Sw<F>(r, 4 * lane)]);
    const half2_t a1 =
        *reinterpret_cast<const half2_t*>(&tile[Sw<F>(r, 4 * lane + 2)]);
    if constexpr (kQ8) {
      // Rounded as ht_dense_ops_test's host reference rounds: d = amax / 127
      // (stored as f16), q = round(x / d), halves away from zero. The f16
      // values widen through WidenExact, so subnormals count as on the host.
      const float v[4] = {WidenExact(a0[0]), WidenExact(a0[1]),
                          WidenExact(a1[0]), WidenExact(a1[1])};
      float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                         fmaxf(fabsf(v[2]), fabsf(v[3])));
      amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 4, kWave));
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      std::uint32_t q[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // x * (1 / d) rounds to within one code; the correction decides
        // halves exactly: t = 127 x and k * amax are exact in f32 (f16
        // operands, |k| <= 127), so a tie such as x = amax / 2 (x / d = 63.5)
        // is not tipped by the rounding of 1 / d.
        int k = static_cast<int>(roundf(v[j] * id));
        const float t = v[j] * 127.0f;
        const float twice = 2.0f * (t - static_cast<float>(k) * amax);
        if (twice > amax || (twice == amax && t > 0.0f))
          ++k;
        else if (twice < -amax || (twice == -amax && t < 0.0f))
          --k;
        q[j] = static_cast<std::uint32_t>(k) & 0xFFu;
      }
      // Blocks are 34 bytes: 2-byte stores.
      std::uint8_t* blk =
          static_cast<std::uint8_t*>(out) +
          static_cast<std::size_t>(band * 128 + r) * (cols / 32) *
              kHtQ8BlockBytes +
          static_cast<std::size_t>(cb * 4 + lane / 8) * kHtQ8BlockBytes;
      if ((lane & 7) == 0)
        *reinterpret_cast<std::uint16_t*>(blk) =
            __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(d));
      auto* codes = reinterpret_cast<std::uint16_t*>(blk + 2 + 4 * (lane & 7));
      codes[0] = static_cast<std::uint16_t>(q[0] | (q[1] << 8));
      codes[1] = static_cast<std::uint16_t>(q[2] | (q[3] << 8));
    } else {
      _Float16* dst = static_cast<_Float16*>(out) +
                      static_cast<std::size_t>(band * 128 + r) * ld + cb * 128 +
                      4 * lane;
      *reinterpret_cast<half2_t*>(dst) = a0;
      *reinterpret_cast<half2_t*>(dst + 2) = a1;
    }
  }
}

__global__ __launch_bounds__(256) void HtNarrowKernel(
    const float* __restrict__ x, _Float16* __restrict__ out, std::size_t cols,
    std::size_t stride, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count)
    out[(i / cols) * stride + i % cols] = static_cast<_Float16>(x[i]);
}

template<class F, int T = 1>
void LaunchGroup(const GroupPlan& g, int tokens, int workgroups, int waves,
                 std::size_t shared, hipStream_t stream) {
  if constexpr (T <= kMaxTokens) {
    if (tokens == T)
      HtGroupKernel<T, F>
          <<<static_cast<unsigned>(workgroups),
             static_cast<unsigned>(waves * kWave), shared, stream>>>(g);
    else
      LaunchGroup<F, T + 1>(g, tokens, workgroups, waves, shared, stream);
  }
}

}  // namespace

std::size_t HtInputStride(std::size_t m, std::size_t k, std::size_t rows) {
  return rows >= 1024 && IsSsmOutShape(m, k) ? k + 32 : 0;
}

void HtNarrowRows(const float* x, void* out, std::size_t rows, std::size_t cols,
                  std::size_t stride, hipStream_t stream) {
  const std::size_t count = rows * cols;
  HtNarrowKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                   stream>>>(x, static_cast<_Float16*>(out), cols,
                             stride == 0 ? cols : stride, count);
}

std::size_t HtDensePartialFloats(int rows, int cols) {
  const Plan p = PlanFor(rows, cols);
  return p.splits > 1 ? static_cast<std::size_t>(rows / 128) * p.splits *
                            kMaxTokens * 128
                      : 0;
}

bool HtDenseGroup(const HtGroupArgs& a, hipStream_t stream) {
  if (a.count < 1 || a.count > kMaxGroup || a.cols <= 0 || a.cols % 128 != 0 ||
      a.n_tokens < 1 || a.n_tokens > kMaxTokens)
    return false;
  GroupPlan g{};
  g.x = a.x;
  g.count = a.count;
  g.cols = a.cols;
  g.x_stride = a.x_stride;
  std::size_t partials = 0;
  std::size_t counters = 0;
  int workgroups = 0, waves = 0, per = 0;
  for (int i = 0; i < a.count; ++i) {
    const HtMatrix& m = a.m[i];
    if (m.rows <= 0 || m.rows % 128 != 0 || m.codes == nullptr)
      return false;
    const Plan p = PlanFor(m.rows, a.cols);
    g.part[i] = {m.codes,
                 m.su,
                 m.sv,
                 m.out,
                 a.partials + partials,
                 a.counters + counters,
                 workgroups,
                 p.splits,
                 p.per,
                 m.out_stride};
    workgroups += m.rows / 128 * p.splits;
    waves = std::max(waves, p.waves);
    per = std::max(per, p.per);
    partials += HtDensePartialFloats(m.rows, a.cols);
    counters += HtDenseCounters(m.rows);
  }
  if (partials > a.partial_capacity || counters > a.counter_capacity ||
      (partials > 0 && a.partials == nullptr) || a.counters == nullptr)
    return false;
  bool fits = false;
  return WithProjectionFormat(ProjectionFormats{}, a.format,
                              [&]<class F>() {
                                const std::size_t shared =
                                    SharedBytes<F>(a.n_tokens, per, waves);
                                fits = shared <= 64 * 1024;
                                if (fits)
                                  LaunchGroup<F>(g, a.n_tokens, workgroups,
                                                 waves, shared, stream);
                              }) &&
         fits && hipGetLastError() == hipSuccess;
}

bool HtDecodeRotatedF16(const std::uint8_t* codes, const float* su,
                        const float* sv, int rows, int cols, void* out, int ld,
                        hipStream_t stream, std::uint32_t format) {
  if (rows <= 0 || cols <= 0 || rows % 128 != 0 || cols % 128 != 0 ||
      ld < cols || ld % 4 != 0)
    return false;
  const unsigned grid =
      static_cast<unsigned>(rows / 128) * static_cast<unsigned>(cols / 128);
  const auto* words = reinterpret_cast<const std::uint32_t*>(codes);
  return WithProjectionFormat(ProjectionFormats{}, format,
                              [&]<class F>() {
                                HtDecodeRotatedKernel<false, F>
                                    <<<grid, 256, 0, stream>>>(words, su, sv,
                                                               cols, out, ld);
                              }) &&
         hipGetLastError() == hipSuccess;
}

bool HtDecodeRotatedQ8(const std::uint8_t* codes, const float* su,
                       const float* sv, int rows, int cols, void* out,
                       hipStream_t stream, std::uint32_t format) {
  if (rows <= 0 || cols <= 0 || rows % 128 != 0 || cols % 128 != 0)
    return false;
  const unsigned grid =
      static_cast<unsigned>(rows / 128) * static_cast<unsigned>(cols / 128);
  const auto* words = reinterpret_cast<const std::uint32_t*>(codes);
  return WithProjectionFormat(ProjectionFormats{}, format,
                              [&]<class F>() {
                                HtDecodeRotatedKernel<true, F>
                                    <<<grid, 256, 0, stream>>>(words, su, sv,
                                                               cols, out, 0);
                              }) &&
         hipGetLastError() == hipSuccess;
}

namespace {

/// Bytes of a stored row of `cols` weights in format F.
template<class F>
constexpr std::size_t RowBytes(std::size_t cols) {
  return cols / 8 * F::Lane::kWords / 8;
}

}  // namespace

std::size_t HtCodeBytes(std::uint32_t format, std::size_t rows,
                        std::size_t cols) {
  std::size_t bytes = 0;
  WithProjectionFormat(ProjectionFormats{}, format,
                       [&]<class F>() { bytes = rows * RowBytes<F>(cols); });
  return bytes;
}

bool HtArrangeRows(std::uint32_t format, const std::uint8_t* stored,
                   std::size_t cols, std::size_t matrix_rows,
                   std::size_t first_row, std::size_t rows, std::uint8_t* out) {
  return WithProjectionFormat(ProjectionFormats{}, format, [&]<class F>() {
    if constexpr (std::is_null_pointer_v<decltype(F::kArrange)>) {
      const std::size_t row_bytes = RowBytes<F>(cols);
      std::memcpy(out, stored + first_row * row_bytes, rows * row_bytes);
    } else {
      F::kArrange(stored, cols, matrix_rows, first_row, rows, out);
    }
  });
}

}  // namespace gufo::models::qwen4exp::rocm
