// Matrix-vector products for ht weights of 4 or 5 bits, read in place (see
// ht_dense.hpp). The notes below give HT4's numbers. The 5-bit tiles are 40
// words, a lane's eight states span three of them (TileLane), and their values
// sit where EXL3 puts them: value i of a tile, with t = i / 8 and j = i % 8, at
// row t / 4 + 8 (j / 4) and column 2 (t % 4) + j % 2 + 8 (j / 2 % 2). A lane's
// values then belong to two rows, and a wave takes 4 row tiles of 2 column
// tiles at a time.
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
//     shared memory.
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
//     the 8 waves add through shared memory.
//   * With a split input, workgroups write partial sums and the last one to
//     finish a band (arrival counter, reset by that workgroup) adds them in
//     a fixed order, applies the output Hadamard transform, 1/sqrt(128) and
//     sv, and writes the band. No floating-point atomics, no second launch.

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// The 5-bit format is EXL3's, which places the values of a tile differently.
template<int B>
constexpr bool kExl3Tile = B == 5;

constexpr int kHtThreads = 256;
constexpr int kWave = 32;
constexpr int kTargetWorkgroups = 640;
// One plan per matrix shape, the same at every token count: a launch's
// reduction order then does not depend on the batch, and a verify batch
// gives bit for bit the single-token results (speculative decoding never
// changes greedy output). Each workgroup takes at least kMinBlocks 128-column
// blocks (fewer input splits, cheaper partial sums at verify batch sizes),
// keeping at least 96 workgroups. 7 decodes as fast as the 640-workgroup plan
// at one token on gfx1151 (v2 weights) and was the fastest tried with MTP
// (0, 5 and 7).
constexpr int kMinBlocks = 7;
constexpr int kMinWorkgroups = 96;
constexpr int kMaxTokens = static_cast<int>(kHtMaxTokens);
constexpr int kMaxGroup = kHtMaxGroup;
constexpr float kInvSqrt128 = 0.08838834764831845f;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

__device__ __forceinline__ float Dot2(half2_t a, half2_t b, float c) {
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

// 128-point Hadamard transform on one wave; lane l holds v[j] = x[l + 32 j].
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
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = (a + c) * kInvSqrt128;
  v[2] = (a - c) * kInvSqrt128;
  v[1] = (b + d) * kInvSqrt128;
  v[3] = (b - d) * kInvSqrt128;
}

// Two stored numbers from two 16-bit states (STORAGE.md "Codebook"): the
// single f16 FMA (1024 + a) * 0x1EEE + 0xC931 of the spec.
__device__ __forceinline__ half2_t Codebook2(std::uint32_t s0,
                                             std::uint32_t s1) {
  const std::uint32_t a0 = __builtin_amdgcn_sad_u8(s0 * 0x83DCD12Du, 0u, 0u);
  const std::uint32_t a1 = __builtin_amdgcn_sad_u8(s1 * 0x83DCD12Du, 0u, 0u);
  const half2_t h = AsHalf2((0x6400u | a0) | ((0x6400u | a1) << 16));
  return __builtin_elementwise_fma(h, AsHalf2(0x1EEE1EEEu),
                                   AsHalf2(0xC931C931u));
}

/// The words of an ht tile that hold lane l's values 8 l .. 8 l + 7.
template<int B>
struct TileLane;

template<>
struct TileLane<4> {
  std::uint32_t cur, prv;
  __device__ __forceinline__ void Load(const std::uint32_t* tile, int lane) {
    cur = __builtin_nontemporal_load(tile + lane);
    prv = tile[(lane + kWave - 1) & (kWave - 1)];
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
struct TileLane<5> {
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
template<int T, int B>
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
  const int region = max(T * xw * 2, T * 128 * 4);
  float* fin = reinterpret_cast<float*>(smem + region);

  // Stage the slice: (x * su) rotated, f16. The (block, token) pairs are
  // dealt out across the 8 waves, so a workgroup with few blocks still
  // stages its tokens in parallel; each pair is transformed as before.
  for (int job = wave; job < nb * T; job += 8) {
    const int k = job / T, t = job % T;
    const int c0 = (b0 + k) * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = t < a.n_tokens ? a.x[static_cast<std::size_t>(t) * a.x_stride +
                                  c0 + lane + 32 * j] *
                                  a.su[c0 + lane + 32 * j]
                            : 0.0f;
    Fwht128Wave(v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      xs[t * xw + k * 128 + lane + 32 * j] = static_cast<_Float16>(v[j]);
  }
  __syncthreads();

  float acc[8][T];
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
      acc[r][t] = 0.0f;

  const std::size_t col_tiles = static_cast<std::size_t>(a.cols) / 16;
  const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(a.codes);
  const int ntile = nb * 8;
  TileLane<B> cur[8], next[8];
  // A wave takes 8 tiles a step and keeps 8 sums a lane in both tile orders:
  // kStepRows row tiles from `rt0` of kStepCols column tiles from `first`.
  constexpr int kStepCols = kExl3Tile<B> ? 2 : 1;
  constexpr int kStepRows = 8 / kStepCols;
  const int rt0 = kStepRows * (wave % kStepCols);
  const int first = wave / kStepCols * kStepCols;
  const auto load = [&](int ctl, TileLane<B>(&c)[8]) {
#pragma unroll
    for (int s = 0; s < kStepCols; ++s) {
      const std::uint32_t* t0 =
          words +
          ((static_cast<std::size_t>(band) * col_tiles + b0 * 8 + ctl + s) * 8 +
           rt0) *
              (8 * B);
#pragma unroll
      for (int rt = 0; rt < kStepRows; ++rt)
        c[s * kStepRows + rt].Load(t0 + rt * (8 * B), lane);
    }
  };
  int ctl = first;
  if (ctl < ntile)
    load(ctl, cur);
  for (; ctl < ntile; ctl += 8) {
    const bool more = ctl + 8 < ntile;
    if (more)
      load(ctl + 8, next);
    const int xo = ctl * 16 + (kExl3Tile<B> ? 2 * (lane & 3) : 8 * (lane >> 4));
    // Input pairs of the step: k of ours, or pair k % 2 of column tile k / 2.
    half2_t xin[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const half2_t* p = reinterpret_cast<const half2_t*>(xs + t * xw + xo);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        xin[t][k] = p[kExl3Tile<B> ? 4 * k : k];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint64_t v = cur[i].Bits(lane);
      const int rt = i % kStepRows;
      const int col = i / kStepRows;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // Values 2k and 2k + 1 of the lane.
        const std::uint32_t s0 = TileLane<B>::State(v, 2 * k);
        const std::uint32_t s1 = TileLane<B>::State(v, 2 * k + 1);
        const half2_t w2 = Codebook2(s0, s1);
        const int row = kExl3Tile<B> ? rt * 2 + (k >> 1) : rt;
        const int in = kExl3Tile<B> ? col * 2 + (k & 1) : k;
#pragma unroll
        for (int t = 0; t < T; ++t)
          acc[row][t] = Dot2(w2, xin[t][in], acc[row][t]);
      }
    }
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        cur[i] = next[i];
    }
  }

  // Lanes l and l+16 share a row; then the 8 waves add through shared memory
  // (reusing the staging area).
#pragma unroll
  for (int r = 0; r < kStepRows; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if constexpr (kExl3Tile<B>) {
        // Lanes 4c..4c+3 share output rows c and c + 8: even lanes gather the
        // first, odd lanes the second.
        const bool odd = (lane & 1) != 0;
        const float lo = acc[2 * r][t];
        const float hi = acc[2 * r + 1][t];
        const float s = (odd ? hi : lo) + __shfl_xor(odd ? lo : hi, 1, kWave);
        acc[r][t] = s + __shfl_xor(s, 2, kWave);
      } else {
        acc[r][t] += __shfl_xor(acc[r][t], 16, kWave);
      }
    }
  // The 8 waves add into one [T][128] buffer in turn (fixed order, so the
  // result is deterministic); a per-wave buffer would cost 32 KiB of LDS at
  // 8 tokens and cap occupancy.
  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
  for (int w = 0; w < 8 / kStepCols; ++w) {
    if (wave / kStepCols == w && (kExl3Tile<B> ? (lane & 2) == 0 : lane < 16)) {
      const int row = kExl3Tile<B> ? (lane >> 2) + 8 * (lane & 1) : lane;
#pragma unroll
      for (int r = 0; r < kStepRows; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
          float& slot = red[t * 128 + (rt0 + r) * 16 + row];
          slot = (w == 0) ? acc[r][t] : slot + acc[r][t];
        }
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < T * 128; i += kHtThreads) {
    const int t = i / 128, r = i % 128;
    const float s = red[t * 128 + r];
    if (splits == 1)
      fin[i] = s;
    else
      a.partials[((static_cast<std::size_t>(band) * splits + split) *
                      kMaxTokens +
                  t) *
                     128 +
                 r] = s;
  }
  if (splits > 1) {
    if (!LastArrival(a.counters + band, static_cast<unsigned>(splits)))
      return;
    for (int i = threadIdx.x; i < T * 128; i += kHtThreads) {
      const int t = i / 128, r = i % 128;
      float s = 0.0f;
      for (int p = 0; p < splits; ++p)
        s += LoadPartial(
            a.partials +
            ((static_cast<std::size_t>(band) * splits + p) * kMaxTokens + t) *
                128 +
            r);
      fin[i] = s;
    }
  }
  __syncthreads();
  // Output side: Hadamard transform across the band's 128 rows, 1/sqrt(128),
  // sv. One wave per token.
  if (wave < T && wave < a.n_tokens) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = fin[wave * 128 + lane + 32 * j];
    Fwht128Wave(v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = band * 128 + lane + 32 * j;
      a.out[static_cast<std::size_t>(wave) * a.out_stride + row] =
          v[j] * a.sv[row];
    }
  }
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

template<int T, int B>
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
  HtBody<T, B>(a, g.splits[mi], g.per[mi],
               static_cast<int>(blockIdx.x) - g.wg_begin[mi]);
}

struct Plan {
  int splits;
  int per;
};

Plan PlanFor(int rows, int cols) {
  const int bands = rows / 128;
  const int nblk = cols / 128;
  int splits =
      std::min(nblk, std::max(1, (kTargetWorkgroups + bands - 1) / bands));
  {
    const int by_per = (nblk + kMinBlocks - 1) / kMinBlocks;
    const int floor = (kMinWorkgroups + bands - 1) / bands;
    splits = std::min(splits, std::max(by_per, std::min(floor, nblk)));
  }
  const int per = (nblk + splits - 1) / splits;
  splits = (nblk + per - 1) / per;
  return {splits, per};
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
template<int B>
__device__ __forceinline__ int Sw(int r, int c) {
  // EXL3's tiles put lane l at row l / 4, pair l % 4: spread those apart.
  const int spread = kExl3Tile<B> ? ((r & 7) << 2) | ((r >> 3) & 3) : r & 31;
  return r * 128 + (c ^ (spread << 1));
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

template<bool kQ8, int B>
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
    const int ct = cb * 8 + wave;
    const std::uint32_t* t0 =
        words +
        ((static_cast<std::size_t>(band) * col_tiles + ct) * 8) * (8 * B);
    TileLane<B> cur[8];
#pragma unroll
    for (int rt = 0; rt < 8; ++rt)
      cur[rt].Load(t0 + rt * (8 * B), lane);
    const int c0 =
        wave * 16 + (kExl3Tile<B> ? 2 * (lane & 3) : 8 * (lane >> 4));
#pragma unroll
    for (int rt = 0; rt < 8; ++rt) {
      const std::uint64_t v = cur[rt].Bits(lane);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const std::uint32_t s0 = TileLane<B>::State(v, 2 * k);
        const std::uint32_t s1 = TileLane<B>::State(v, 2 * k + 1);
        const int r =
            rt * 16 + (kExl3Tile<B> ? (lane >> 2) + 8 * (k >> 1) : (lane & 15));
        const int c = c0 + (kExl3Tile<B> ? 8 * (k & 1) : 2 * k);
        *reinterpret_cast<half2_t*>(&tile[Sw<B>(r, c)]) = Codebook2(s0, s1);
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
      v[j] = static_cast<float>(tile[Sw<B>(r, lane + 32 * j)]);
    Fwht128Wave(v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      tile[Sw<B>(r, lane + 32 * j)] = static_cast<_Float16>(v[j]);
  }
  __syncthreads();
  // Row-side transform per column and the scales, back into the tile.
#pragma unroll 1
  for (int c = wave; c < 128; c += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = static_cast<float>(tile[Sw<B>(lane + 32 * j, c)]);
    Fwht128Wave(v);
    const float scol = su[cb * 128 + c];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = lane + 32 * j;
      tile[Sw<B>(r, c)] =
          static_cast<_Float16>(v[j] * sv[band * 128 + r] * scol);
    }
  }
  __syncthreads();
  // Coalesced stores: each wave writes whole rows (lane l: columns 4l..4l+3).
#pragma unroll 1
  for (int r = wave; r < 128; r += 8) {
    const half2_t a0 =
        *reinterpret_cast<const half2_t*>(&tile[Sw<B>(r, 4 * lane)]);
    const half2_t a1 =
        *reinterpret_cast<const half2_t*>(&tile[Sw<B>(r, 4 * lane + 2)]);
    if constexpr (kQ8) {
      // Rounded as gufo::quant::QuantizeHalfToQ8_0 rounds: d = amax / 127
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

template<int B>
void LaunchGroup(const GroupPlan& g, int tokens, std::size_t lds,
                 hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(g.wg_begin[g.count]));
  switch (tokens) {
    case 1:
      HtGroupKernel<1, B><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 2:
      HtGroupKernel<2, B><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 4:
      HtGroupKernel<4, B><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 5:
      HtGroupKernel<5, B><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    case 6:
      HtGroupKernel<6, B><<<grid, kHtThreads, lds, stream>>>(g);
      break;
    default:
      HtGroupKernel<8, B><<<grid, kHtThreads, lds, stream>>>(g);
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
      a.n_tokens < 1 || a.n_tokens > kMaxTokens || (a.bits != 4 && a.bits != 5))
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
    const int region = std::max(T * p.per * 128 * 2, T * 128 * 4);
    lds = std::max(lds, static_cast<std::size_t>(region) + T * 128 * 4);
  }
  g.wg_begin[a.count] = wg;
  if (lds > 64 * 1024 || partials > a.partial_capacity ||
      counters > a.counter_capacity ||
      (partials > 0 && a.partials == nullptr) || a.counters == nullptr)
    return false;
  if (a.bits == 5)
    LaunchGroup<5>(g, T, lds, stream);
  else
    LaunchGroup<4>(g, T, lds, stream);
  return hipGetLastError() == hipSuccess;
}

bool HtDecodeRotatedF16(const std::uint8_t* codes, const float* su,
                        const float* sv, int rows, int cols, void* out, int ld,
                        hipStream_t stream, unsigned bits) {
  if (rows <= 0 || cols <= 0 || rows % 128 != 0 || cols % 128 != 0 ||
      ld < cols || ld % 4 != 0 || (bits != 4 && bits != 5))
    return false;
  const unsigned grid =
      static_cast<unsigned>(rows / 128) * static_cast<unsigned>(cols / 128);
  const auto* words = reinterpret_cast<const std::uint32_t*>(codes);
  if (bits == 5)
    HtDecodeRotatedKernel<false, 5>
        <<<grid, 256, 0, stream>>>(words, su, sv, cols, out, ld);
  else
    HtDecodeRotatedKernel<false, 4>
        <<<grid, 256, 0, stream>>>(words, su, sv, cols, out, ld);
  return hipGetLastError() == hipSuccess;
}

bool HtDecodeRotatedQ8(const std::uint8_t* codes, const float* su,
                       const float* sv, int rows, int cols, void* out,
                       hipStream_t stream, unsigned bits) {
  if (rows <= 0 || cols <= 0 || rows % 128 != 0 || cols % 128 != 0 ||
      (bits != 4 && bits != 5))
    return false;
  const unsigned grid =
      static_cast<unsigned>(rows / 128) * static_cast<unsigned>(cols / 128);
  const auto* words = reinterpret_cast<const std::uint32_t*>(codes);
  if (bits == 5)
    HtDecodeRotatedKernel<true, 5>
        <<<grid, 256, 0, stream>>>(words, su, sv, cols, out, 0);
  else
    HtDecodeRotatedKernel<true, 4>
        <<<grid, 256, 0, stream>>>(words, su, sv, cols, out, 0);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm
