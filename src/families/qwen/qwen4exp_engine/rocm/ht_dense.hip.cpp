// Matrix-vector products for trellis-coded weights, read in place (see
// ht_dense.hpp). The kernels are templates over a format, which says how a
// tile's bits and values are laid out (projection_formats.hip.hpp). The notes
// below give the numbers of HT4, the 4-bit format they were written for
// (since removed); EXL3's places are in exl3_projection_format.hip.hpp.
//
// Format (public hgn-spec v1.1.0, STORAGE.md "ht"): 16 x 16 tiles of 128
// bytes, 32 little-endian words read from the most significant bit as one
// circular bitstream; value i of a tile has the 16-bit state made of stream
// bits 4(i+1)-16 .. 4(i+1)-1 and sits at tile row (i/8) mod 16, tile column
// 8(i/128) + i mod 8. Its stored number is codebook 1 of the state. Tiles
// are ordered band (128 rows), column tile, row tile.
//
// Work split (from the clean-room ht dense decode spec):
//   * 256-lane workgroups (8 waves of 32). One workgroup owns one 128-row
//     band and a contiguous slice of the input, in 128-column blocks; the
//     host picks the split per matrix.
//   * The workgroup stages its slice: x * su, a 128-point Hadamard transform
//     in registers (one wave per block), 1/sqrt(128), rounded to f16 into
//     shared memory. While weights stream, a load waits a microsecond or more
//     behind them, whatever its size: a wave issues all its input loads
//     before it uses one, and right behind them its first codes.
//   * Each wave takes column tiles of the slice in turn. Lane l loads word l
//     and word l-1 (mod 32) of each of the 8 row tiles of its column tile:
//     every load instruction covers one whole 128-byte tile. The two words
//     hold the lane's eight 16-bit states (values 8l..8l+7: tile row l mod 16,
//     columns 8(l/16)..+7). The next column tile's words are loaded before
//     the current one is decoded.
//   * The codebook is computed in registers: x = s * 0x83DCD12D, a = byte sum
//     of x (one v_sad_u8), then (1024 + a) as f16 bits (0x6400 | a) and one
//     packed f16 FMA with the spec constants gives two stored numbers.
//   * Packed f16 dot products accumulate into f32; each lane keeps 8 rows x
//     T tokens of sums. Lanes l and l+16 share a row (one cross-lane add),
//     the 8 waves add through shared memory, each in a place of its own, in a
//     fixed order after one barrier.
//   * With a split input, workgroups write partial sums and the last one to
//     finish a band (arrival counter, reset by that workgroup) adds them in
//     a fixed order, applies the output Hadamard transform, 1/sqrt(128) and
//     sv, and writes the band: one wave per token, which requests all it
//     reads at once. No floating-point atomics, no second launch.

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

constexpr int kHtThreads = 256;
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
constexpr int kMaxBlocks = 20;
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

__device__ __forceinline__ bool LastArrival(unsigned* counter,
                                            unsigned expected) {
  __shared__ unsigned last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = atomicAdd(counter, 1u);
    last = (old == expected - 1u) ? 1u : 0u;
    if (last)
      atomicExch(counter, 0u);
  }
  __syncthreads();
  const bool is_last = last != 0u;
  if (is_last)
    __threadfence();
  return is_last;
}

__device__ __forceinline__ float LoadPartial(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// One matrix of a group launch, as one workgroup sees it.
struct HtDenseArgs {
  const std::uint8_t* codes;
  const float* su;
  const float* sv;
  const float* x;
  float* out;
  float* partials;
  unsigned* counters;
  int rows;
  int cols;
  int n_tokens;
  int x_stride;
  int out_stride;
};

// One workgroup's work for matrix `a`: band and input slice from `block`.
template<int T, class F>
__device__ __forceinline__ void HtBody(const HtDenseArgs& a, int splits,
                                       int per, int block) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int nblk = a.cols / 128;
  const int band = block / splits;
  const int split = block % splits;
  const int b0 = split * per;
  const int nb = min(nblk, b0 + per) - b0;
  const int lane = threadIdx.x & (kWave - 1);
  const int wave = threadIdx.x / kWave;
  const int xw = per * 128;  // staged values per token
  _Float16* xs = reinterpret_cast<_Float16*>(smem);
  float* sums = reinterpret_cast<float*>(smem + T * xw * 2);

  const std::size_t col_tiles = static_cast<std::size_t>(a.cols) / 16;
  const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(a.codes);
  const int ntile = nb * 8;
  using Lane = typename F::Lane;
  Lane cur[8], next[8];
  // A wave takes 8 tiles a step and keeps 8 sums a lane in both tile orders:
  // kStepRows row tiles from `rt0` of kStepCols column tiles from `first`.
  constexpr int kStepCols = F::kStepCols;
  constexpr int kStepRows = 8 / kStepCols;
  const int rt0 = kStepRows * (wave % kStepCols);
  const int first = wave / kStepCols * kStepCols;
  const auto load = [&](int ctl, Lane(&c)[8]) {
#pragma unroll
    for (int s = 0; s < kStepCols; ++s) {
      const std::uint32_t* t0 =
          words +
          ((static_cast<std::size_t>(band) * col_tiles + b0 * 8 + ctl + s) * 8 +
           rt0) *
              Lane::kWords;
#pragma unroll
      for (int rt = 0; rt < kStepRows; ++rt)
        c[s * kStepRows + rt].Load(t0 + rt * Lane::kWords, lane);
    }
  };

  // Stage the slice: (x * su) rotated, f16. The (block, token) pairs are
  // dealt out across the 8 waves, so a workgroup with few blocks still
  // stages its tokens in parallel; up to 16 blocks take one pass.
  constexpr int kPass = 2 * T;
  const int jobs = nb * T;
  for (int j0 = wave; j0 == wave || j0 < jobs; j0 += 8 * kPass) {
    float v[kPass][4], su[kPass][4];
#pragma unroll
    for (int c = 0; c < kPass; ++c) {
      const int job = j0 + 8 * c;
      if (job < jobs) {
        const int at = (b0 + job / T) * 128 + lane;
        const int t = min(job % T, a.n_tokens - 1);
        const float* x = a.x + static_cast<std::size_t>(t) * a.x_stride + at;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[c][j] = x[32 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          su[c][j] = a.su[at + 32 * j];
      }
    }
    // The first step's codes, behind the last of the inputs.
    if (j0 + 8 * kPass >= jobs)
      load(first, cur);
#pragma unroll
    for (int c = 0; c < kPass; ++c) {
      const int job = j0 + 8 * c;
      if (job < jobs) {
        const int t = job % T;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[c][j] = t < a.n_tokens ? v[c][j] * su[c][j] : 0.0f;
        Fwht128Wave(v[c]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          xs[t * xw + job / T * 128 + lane + 32 * j] =
              static_cast<_Float16>(v[c][j]);
      }
    }
  }
  __syncthreads();

  float acc[8][T];
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
      acc[r][t] = 0.0f;

  const Mul1Operands mul1;
  const int shift = Lane::Shift(lane);
  // One step: the next step's codes go into `ahead` while `now` is decoded.
  // The loop alternates the two buffers instead of copying one into the other.
  const auto step = [&](int c, const Lane(&now)[8], Lane(&ahead)[8]) {
    if (c + 8 < ntile)
      load(c + 8, ahead);
    const int xo = c * 16 + F::Column(lane);
    // The step's input pairs.
    half2_t xin[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const half2_t* p = reinterpret_cast<const half2_t*>(xs + t * xw + xo);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        xin[t][k] = p[F::kPairStep * k];
    }
    TrellisWindow bits[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bits[i] = now[i].Window(shift);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      half2_t pair[4];
      Mul1Pairs(bits[i], mul1, pair);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int row = F::Sum(i % kStepRows, k);
        const int in = F::Input(i / kStepRows, k);
#pragma unroll
        for (int t = 0; t < T; ++t)
          acc[row][t] = Dot2(pair[k], xin[t][in], acc[row][t]);
      }
    }
  };
  for (int ctl = first; ctl < ntile; ctl += 16) {
    step(ctl, cur, next);
    if (ctl + 8 >= ntile)
      break;
    step(ctl + 8, next, cur);
  }

  // Lanes that share a row add up; then each wave pair leaves its sums in a
  // place of its own, and after one barrier they add in the pairs' order, so
  // the result is deterministic.
#pragma unroll
  for (int r = 0; r < kStepRows; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
      acc[r][t] = F::Gather(acc, r, t, lane);
  if (F::Gathers(lane)) {
    float* s =
        sums + wave / kStepCols * T * 128 + rt0 * 16 + F::GatheredRow(lane);
#pragma unroll
    for (int r = 0; r < kStepRows; ++r)
#pragma unroll
      for (int t = 0; t < T; ++t)
        s[t * 128 + r * 16] = acc[r][t];
  }
  __syncthreads();
  const auto summed = [&](int t, int r) {
    float s = sums[t * 128 + r];
#pragma unroll
    for (int g = 1; g < 8 / kStepCols; ++g)
      s += sums[(g * T + t) * 128 + r];
    return s;
  };

  // Output side, one wave per token: Hadamard transform across the band's 128
  // rows, 1/sqrt(128), sv.
  const bool outputs = wave < T && wave < a.n_tokens;
  float out[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sv[4];
  const auto load_sv = [&] {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sv[j] = a.sv[band * 128 + lane + 32 * j];
  };
  const auto finish = [&] {
    Fwht128Wave(out);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a.out[static_cast<std::size_t>(wave) * a.out_stride + band * 128 + lane +
            32 * j] = out[j] * sv[j];
  };
  if (splits == 1) {
    if (outputs) {
      load_sv();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        out[j] = summed(wave, lane + 32 * j);
      finish();
    }
    return;
  }

  float* partials =
      a.partials + static_cast<std::size_t>(band) * splits * kMaxTokens * 128;
#pragma unroll
  for (int i = threadIdx.x; i < T * 128; i += kHtThreads)
    partials[(split * kMaxTokens + i / 128) * 128 + i % 128] =
        summed(i / 128, i % 128);
  if (!LastArrival(a.counters + band, static_cast<unsigned>(splits)) ||
      !outputs)
    return;
  load_sv();
  constexpr int kAtOnce = 8;
  for (int p0 = 0; p0 < splits; p0 += kAtOnce) {
    float part[kAtOnce][4];
#pragma unroll
    for (int p = 0; p < kAtOnce; ++p)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        part[p][j] = LoadPartial(
            partials + (min(p0 + p, splits - 1) * kMaxTokens + wave) * 128 +
            lane + 32 * j);
#pragma unroll
    for (int p = 0; p < kAtOnce; ++p)
      if (p0 + p < splits)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          out[j] += part[p][j];
  }
  finish();
}

// Up to kMaxGroup matrices that read the same input share one launch; each
// owns a contiguous range of workgroups, its own split and scratch.
struct GroupPlan {
  HtMatrix m[kMaxGroup];
  int splits[kMaxGroup];
  int per[kMaxGroup];
  int wg_begin[kMaxGroup + 1];
  int partial_off[kMaxGroup];
  int counter_off[kMaxGroup];
  int count;
  const float* x;
  int cols;
  int n_tokens;
  int x_stride;
  float* partials;
  unsigned* counters;
};

template<int T, class F>
__global__ __launch_bounds__(kHtThreads) void HtGroupKernel(GroupPlan g) {
  int mi = 0;
  while (mi + 1 < g.count && static_cast<int>(blockIdx.x) >= g.wg_begin[mi + 1])
    ++mi;
  const HtDenseArgs a{g.m[mi].codes,
                      g.m[mi].su,
                      g.m[mi].sv,
                      g.x,
                      g.m[mi].out,
                      g.partials + g.partial_off[mi],
                      g.counters + g.counter_off[mi],
                      g.m[mi].rows,
                      g.cols,
                      g.n_tokens,
                      g.x_stride,
                      g.m[mi].out_stride};
  HtBody<T, F>(a, g.splits[mi], g.per[mi],
               static_cast<int>(blockIdx.x) - g.wg_begin[mi]);
}

struct Plan {
  int splits;
  int per;
};

Plan PlanFor(int rows, int cols) {
  const int nblk = cols / 128;
  const int splits =
      std::max({1, (nblk + kMaxBlocks - 1) / kMaxBlocks,
                std::min(kTargetWorkgroups / (rows / 128), nblk / kMinBlocks)});
  const int per = (nblk + splits - 1) / splits;
  return {(nblk + per - 1) / per, per};
}

// Shared memory of one workgroup: the staged input slice, then the eight
// waves' sums ([4 wave pairs][T][128]).
constexpr std::size_t SharedBytes(int tokens, int per) {
  return static_cast<std::size_t>(tokens) * (per * 128 * 2 + 4 * 128 * 4);
}

// The full ht weights W = diag(sv) . Hn . M . Hn . diag(su) / 128 as f16,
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

template<class F>
void LaunchGroup(const GroupPlan& g, int tokens, std::size_t lds,
                 hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(g.wg_begin[g.count]));
  switch (tokens) {
    case 1:
      HtGroupKernel<1, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 2:
      HtGroupKernel<2, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 4:
      HtGroupKernel<4, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 5:
      HtGroupKernel<5, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 6:
      HtGroupKernel<6, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    default:
      HtGroupKernel<8, F><<<grid, kHtThreads, lds, stream>>>(g);
      break;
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
  g.count = a.count;
  g.x = a.x;
  g.cols = a.cols;
  g.n_tokens = a.n_tokens;
  g.x_stride = a.x_stride;
  g.partials = a.partials;
  g.counters = a.counters;
  // Builds for 1, 2, 4, 5, 6 and 8 tokens; 3 runs in the 4-token build,
  // 7 in the 8-token build.
  const int T = a.n_tokens == 1   ? 1
                : a.n_tokens == 2 ? 2
                : a.n_tokens <= 4 ? 4
                : a.n_tokens == 5 ? 5
                : a.n_tokens == 6 ? 6
                                  : 8;
  std::size_t lds = 0;
  std::size_t partials = 0;
  std::size_t counters = 0;
  int wg = 0;
  for (int i = 0; i < a.count; ++i) {
    const HtMatrix& m = a.m[i];
    if (m.rows <= 0 || m.rows % 128 != 0 || m.codes == nullptr)
      return false;
    const Plan p = PlanFor(m.rows, a.cols);
    g.m[i] = m;
    g.splits[i] = p.splits;
    g.per[i] = p.per;
    g.wg_begin[i] = wg;
    g.partial_off[i] = static_cast<int>(partials);
    g.counter_off[i] = static_cast<int>(counters);
    wg += (m.rows / 128) * p.splits;
    partials += HtDensePartialFloats(m.rows, a.cols);
    counters += HtDenseCounters(m.rows);
    lds = std::max(lds, SharedBytes(T, p.per));
  }
  g.wg_begin[a.count] = wg;
  // Below 64 KiB: the kernel has a few bytes of its own besides.
  if (lds >= 64 * 1024 || partials > a.partial_capacity ||
      counters > a.counter_capacity ||
      (partials > 0 && a.partials == nullptr) || a.counters == nullptr)
    return false;
  return WithProjectionFormat(
             ProjectionFormats{}, a.format,
             [&]<class F>() { LaunchGroup<F>(g, T, lds, stream); }) &&
         hipGetLastError() == hipSuccess;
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
