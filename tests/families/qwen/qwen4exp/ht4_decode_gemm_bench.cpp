// Scratch benchmark (not for upstream): is decoding HT4 tiles inside the
// wide F16 GEMM worth building? Times, at Flash-Next v2's HT4 dense shapes and
// 4,096 / 14,336 tokens, the parts of today's wide route (ht_stages.cpp Wide)
// and the extra work an in-GEMM decode would add.
//
// Today, per matrix of a wide pass (>= kHalfInputRows rows):
//   decode - HtDecodeRotatedF16: trellis decode plus both 128-point
//            rotations and su/sv folded in, to an f16 [rows][cols] scratch;
//   gemm   - the F16 GEMM ht_stages picks: DenseF16Gemm(kF16) on 12 KiB-pitch
//            padded rows for a lone 2560 x 6144 projection from 1,024 rows
//            (HtInputStride), UnquantizedF16Gemm otherwise;
//   seq    - both back to back, as ht_stages runs them (cache effects in).
//
// In-GEMM decode, as DenseF16Gemm(kQ8_0) dequantizes Q8_0 codes per LDS
// stage. Folding the rotations into every tile read would cost about
// decode x reuse (printed as "folded"), so the realistic variant moves them to
// the activations: y = sv * H(M H(su * x)), where M is the trellis codebook
// values (exact in f16). The GEMM then only adds the trellis decode per tile
// read, and each matrix adds its own input rotation (su is per matrix, so
// matrices that read the same input still need one rotated copy each) and an
// output rotation over [tokens][rows]:
//   trellisR - ALU-only trellis decode of every 16 x 16 tile, `reuse` times
//              (the GEMM re-reads each weight tile once per token tile:
//              ceil(tokens / BN), BN = 128 on these routes, 64 for
//              UnquantizedF16Gemm's m <= 640 tiles). The lane layout matches
//              a GEMM K block: lane l of a tile gets row l mod 16, eight
//              consecutive columns, i.e. one 16-byte LDS chunk. Standalone,
//              so it does not overlap matrix-core work: an upper bound on the
//              extra time inside a GEMM.
//   narrow / rot_in - today's f32 -> f16 input conversion vs the same with
//              su and the input-side 128-point transform;
//   rot_out  - output-side transform and sv over [tokens][rows], in place,
//              as a standalone pass. A fused GEMM's workgroup holds whole
//              128-row bands x BN tokens, so its epilogue could apply it
//              instead (taken as free: "epilogue"); the standalone pass is
//              the worst case.
//   q8 / f16 - DenseF16Gemm on Q8_0 codes vs F16 rows, same tile plan: the
//              measured cost of the existing in-LDS decode of a cheaper
//              format, a calibration for "trellisR".
// The input rotation's extra cost depends on whether it replaces a narrow
// step: "in-narrow" charges rot_in - narrow (the rotation folds into today's
// conversion), "in" charges all of rot_in (no narrow to fold into: ssm_out
// and often attn_out read a producer's f16 rows today, and the second and
// later matrices of a group reuse the first one's narrowed rows).
// Bounds on what in-GEMM decode could save per matrix:
//   no_ovl  = decode - trellisR - in_extra - out_extra
//   overlap = decode - in_extra - out_extra
// with out_extra = 0 (epilogue) or rot_out (standalone, worst case).
//
// Weights are random payloads: the trellis decode and the transforms are
// branch-free, so their cost does not depend on the values; the decoded
// weights have realistic magnitudes (su = +-1, |sv| in 0.005..0.03).
// Every timed launch follows a 256 MiB scrub (outside the timed window), so
// weights and activations start cold, as in a real prefill layer.
//
// Totals weight each shape by its matrices in the model (Flash-Next v2's
// HT4 tensors, as listed in its GGUF: 36 GDN and 12 attention layers, the
// shared expert in all 48).
//
// ht4_decode_gemm_bench [reps] [tokens]
//   defaults: 12, both 4096 and 14336
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

constexpr int kWave = 32;
constexpr float kInvSqrt128 = 0.08838834764831845f;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

void CheckOk(bool ok, const char* operation) {
  if (!ok)
    throw std::runtime_error(std::string(operation) + " refused");
}

// ---- device helpers (copies of ht_dense.hip.cpp's, which are file-local) ----

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

__device__ __forceinline__ half2_t Codebook2(std::uint32_t s0,
                                             std::uint32_t s1) {
  const std::uint32_t a0 = __builtin_amdgcn_sad_u8(s0 * 0x83DCD12Du, 0u, 0u);
  const std::uint32_t a1 = __builtin_amdgcn_sad_u8(s1 * 0x83DCD12Du, 0u, 0u);
  const half2_t h = AsHalf2((0x6400u | a0) | ((0x6400u | a1) << 16));
  return __builtin_elementwise_fma(h, AsHalf2(0x1EEE1EEEu),
                                   AsHalf2(0xC931C931u));
}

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

__device__ __forceinline__ std::uint32_t Hash(std::uint64_t i,
                                              std::uint32_t seed) {
  std::uint32_t h = static_cast<std::uint32_t>(i) * 0x9E3779B1u ^
                    static_cast<std::uint32_t>(i >> 32) * 0x85EBCA77u ^ seed;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

// ---- fills ----

__global__ void FillWords(std::uint32_t* p, std::size_t n, std::uint32_t seed) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n)
    p[i] = Hash(i, seed);
}

__global__ void FillHalf(_Float16* p, std::size_t n, std::uint32_t seed) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n)
    p[i] = static_cast<_Float16>(
        static_cast<float>(static_cast<int>(Hash(i, seed) % 2001u) - 1000) /
        1000.0F);
}

__global__ void FillFloat(float* p, std::size_t n, std::uint32_t seed) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n)
    p[i] = static_cast<float>(static_cast<int>(Hash(i, seed) % 2001u) - 1000) /
           1000.0F;
}

// su = +-1, sv = +-(0.005 .. 0.03).
__global__ void FillScales(float* p, std::size_t n, std::uint32_t seed,
                           int magnitude) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  const std::uint32_t h = Hash(i, seed);
  const float sign = (h & 1u) != 0u ? 1.0F : -1.0F;
  p[i] = magnitude != 0
             ? sign * (0.005F + 0.025F * static_cast<float>(h >> 8) / 16777216.0F)
             : sign;
}

// Q8_0 blocks: F16 scale 1/256 (0x1C00) over random codes already filled.
__global__ void SetQ8Scales(std::uint8_t* p, std::size_t blocks) {
  const std::size_t b = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (b < blocks)
    *reinterpret_cast<std::uint16_t*>(p + b * 34) = 0x1C00u;
}

// ---- the in-GEMM decode's extra work ----

// One workgroup per 128 x 128 block, one wave per 16-column tile column (8
// row tiles), as HtDecodeRotatedKernel's first phase: lane l loads word l and
// word l-1 of each row tile and decodes its eight values per tile. Repeated
// `reuse` times; `zero` (0 at run time) keeps the compiler from hoisting the
// loads out of the loop. The values are folded into one word per lane so the
// decode is not removed; nothing goes to LDS (a GEMM already stages its F16
// rows through LDS, so that store is not extra).
__global__ __launch_bounds__(256) void TrellisRepeatKernel(
    const std::uint32_t* __restrict__ words, int cols, int reuse, int zero,
    std::uint32_t* __restrict__ sink) {
  const int nblk = cols / 128;
  const int band = blockIdx.x / nblk;
  const int cb = blockIdx.x % nblk;
  const int col_tiles = cols / 16;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int ct = cb * 8 + wave;
  const std::uint32_t* t0 =
      words + ((static_cast<std::size_t>(band) * col_tiles + ct) * 8) * 32;
  std::uint32_t acc = 0;
#pragma unroll 1
  for (int it = 0; it < reuse; ++it) {
    const std::uint32_t* t = t0 + it * zero;
    std::uint32_t cur[8], prv[8];
#pragma unroll
    for (int rt = 0; rt < 8; ++rt) {
      cur[rt] = t[rt * 32 + lane];
      prv[rt] = t[rt * 32 + ((lane + kWave - 1) & (kWave - 1))];
    }
#pragma unroll
    for (int rt = 0; rt < 8; ++rt) {
      const std::uint64_t v =
          (static_cast<std::uint64_t>(prv[rt]) << 32) | cur[rt];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const std::uint32_t s0 =
            static_cast<std::uint32_t>(v >> (28 - 8 * k)) & 0xFFFFu;
        const std::uint32_t s1 =
            static_cast<std::uint32_t>(v >> (24 - 8 * k)) & 0xFFFFu;
        acc ^= __builtin_bit_cast(std::uint32_t, Codebook2(s0, s1));
      }
    }
  }
  sink[blockIdx.x * 256 + threadIdx.x] = acc;
}

// Input side: f16(H(su * x) / sqrt(128)) per 128-column block, rows `stride`
// values apart. One wave per block of one row.
__global__ __launch_bounds__(256) void RotateInKernel(
    const float* __restrict__ x, const float* __restrict__ su,
    _Float16* __restrict__ out, int cols, std::size_t stride,
    std::size_t chunks) {
  const std::size_t id = blockIdx.x * std::size_t{8} + threadIdx.x / kWave;
  if (id >= chunks)
    return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nblk = cols / 128;
  const std::size_t row = id / nblk;
  const int c0 = static_cast<int>(id % nblk) * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = x[row * cols + c0 + lane + 32 * j] * su[c0 + lane + 32 * j];
  Fwht128Wave(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    out[row * stride + c0 + lane + 32 * j] = static_cast<_Float16>(v[j]);
}

// Output side, in place: sv * H(y) / sqrt(128) per 128-row band of each token.
__global__ __launch_bounds__(256) void RotateOutKernel(
    float* __restrict__ y, const float* __restrict__ sv, int rows,
    std::size_t chunks) {
  const std::size_t id = blockIdx.x * std::size_t{8} + threadIdx.x / kWave;
  if (id >= chunks)
    return;
  const int lane = threadIdx.x & (kWave - 1);
  const int nblk = rows / 128;
  const std::size_t token = id / nblk;
  const int r0 = static_cast<int>(id % nblk) * 128;
  float* p = y + token * rows + r0;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = p[lane + 32 * j];
  Fwht128Wave(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    p[lane + 32 * j] = v[j] * sv[r0 + lane + 32 * j];
}

// ---- host ----

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + 255) / 256);
}

void* Alloc(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes + 256), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes + 256), "hipMemset");
  return p;
}

struct Timer {
  void* scrub{nullptr};
  std::size_t scrub_bytes{std::size_t{256} << 20};
  int reps{12};
  hipEvent_t start{};
  hipEvent_t stop{};

  Timer() {
    scrub = Alloc(scrub_bytes);
    CheckHip(hipEventCreate(&start), "hipEventCreate");
    CheckHip(hipEventCreate(&stop), "hipEventCreate");
  }

  // Median of `reps` timed launches, each after a cache scrub.
  double Ms(const std::function<void()>& launch) {
    for (int i = 0; i < 2; ++i)
      launch();
    std::vector<float> ms(reps);
    for (int i = 0; i < reps; ++i) {
      CheckHip(hipMemsetAsync(scrub, i & 0xFF, scrub_bytes, nullptr),
               "scrub");
      CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
      launch();
      CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
      CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
      CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
    }
    CheckHip(hipGetLastError(), "launch");
    std::sort(ms.begin(), ms.end());
    return ms[reps / 2];
  }
};

struct Shape {
  const char* name;
  int rows;
  int cols;
  int count;  // matrices of this shape in the model
};

struct Row {
  std::string name;
  std::uint32_t tokens;
  double decode, gemm, seq, trellis, narrow, rot_in, rot_out, q8, f16;
  int reuse;
  int count;
};

// Save bounds: in-narrow / in input charge, epilogue / standalone rot_out.
struct Saves {
  double no_ovl[2][2];  // [standalone rot_out][no narrow to fold into]
  double ovl[2][2];
};

Saves SavesOf(double decode, double trellis, double narrow, double rot_in,
              double rot_out) {
  Saves s{};
  for (int out = 0; out < 2; ++out)
    for (int in = 0; in < 2; ++in) {
      const double extra =
          (in != 0 ? rot_in : rot_in - narrow) + (out != 0 ? rot_out : 0.0);
      s.ovl[out][in] = decode - extra;
      s.no_ovl[out][in] = decode - trellis - extra;
    }
  return s;
}

void PrintSaves(const Saves& s, double sum) {
  const char* const label[2] = {"epilogue rot_out          ",
                                "standalone rot_out (worst)"};
  std::printf("  %-26s  %17s %17s | %17s %17s\n", "save, ms (% of sum)",
              "in-narrow no_ovl", "in-narrow overlap", "in no_ovl",
              "in overlap");
  for (int out = 0; out < 2; ++out)
    std::printf("  %s  %+9.3f (%+5.1f) %+9.3f (%+5.1f) | %+9.3f (%+5.1f) "
                "%+9.3f (%+5.1f)\n",
                label[out], s.no_ovl[out][0], 100.0 * s.no_ovl[out][0] / sum,
                s.ovl[out][0], 100.0 * s.ovl[out][0] / sum, s.no_ovl[out][1],
                100.0 * s.no_ovl[out][1] / sum, s.ovl[out][1],
                100.0 * s.ovl[out][1] / sum);
}

}  // namespace

int main(int argc, char** argv) try {
  Timer timer;
  timer.reps = argc > 1 ? std::max(3, std::atoi(argv[1])) : 12;
  std::vector<std::uint32_t> token_counts = {4096, 14336};
  if (argc > 2)
    token_counts = {static_cast<std::uint32_t>(std::atoi(argv[2]))};

  // Flash-Next v2 HT4 dense shapes, rows x cols, with their matrices in the
  // model (ht_stages' kDense; shapes from the v2 tensor list). Matrices of
  // one shape share a row: 2560 x 6144 is ssm_out (36) and attn_output (12),
  // timed on ssm_out's lone strided route; 512 x 2560 is attn_k, attn_v and
  // indexer q (12 each); 640 x 2560 is the shared-expert gate and up (48
  // each). The 248320 x 2560 head is not on the wide route (ht_stages keeps
  // it on the matrix-vector kernels).
  const Shape shapes[] = {
      {"ssm_qkv", 10240, 2560, 36},  {"attn_q", 12288, 2560, 12},
      {"ssm_gate", 6144, 2560, 36},  {"out_proj", 2560, 6144, 48},
      {"kv_idxq", 512, 2560, 36},    {"idx_k", 128, 2560, 12},
      {"shexp_gu", 640, 2560, 96},   {"shexp_down", 2560, 640, 48}};

  std::vector<Row> rows;
  std::printf("reps %d (median), all times ms per launch\n", timer.reps);
  for (const Shape& sh : shapes) {
    const std::size_t m = sh.rows;
    const std::size_t k = sh.cols;
    const std::size_t codes_bytes = m * k / 2;
    auto* codes = static_cast<std::uint32_t*>(Alloc(codes_bytes));
    FillWords<<<Blocks(codes_bytes / 4), 256>>>(codes, codes_bytes / 4, 1u);
    auto* su = static_cast<float*>(Alloc(k * 4));
    auto* sv = static_cast<float*>(Alloc(m * 4));
    FillScales<<<Blocks(k), 256>>>(su, k, 2u, 0);
    FillScales<<<Blocks(m), 256>>>(sv, m, 3u, 1);
    void* w16 = Alloc(m * k * 2);
    const std::size_t q8_bytes = m * (k / 32) * 34;
    auto* wq8 = static_cast<std::uint8_t*>(Alloc(q8_bytes));
    FillWords<<<Blocks(q8_bytes / 4), 256>>>(
        reinterpret_cast<std::uint32_t*>(wq8), q8_bytes / 4, 4u);
    SetQ8Scales<<<Blocks(m * (k / 32)), 256>>>(wq8, m * (k / 32));
    const unsigned decode_blocks = static_cast<unsigned>((m / 128) * (k / 128));
    auto* sink = static_cast<std::uint32_t*>(Alloc(decode_blocks * 256 * 4));
    CheckHip(hipDeviceSynchronize(), "fill");

    const double decode = timer.Ms([&] {
      CheckOk(q::HtDecodeRotatedF16(reinterpret_cast<const std::uint8_t*>(codes),
                                    su, sv, sh.rows, sh.cols, w16, sh.cols,
                                    nullptr),
              "HtDecodeRotatedF16");
    });

    for (const std::uint32_t tokens : token_counts) {
      const std::size_t stride = q::HtInputStride(m, k, tokens);
      const std::size_t pitch = stride != 0 ? stride : k;
      auto* x32 = static_cast<float*>(Alloc(std::size_t{tokens} * k * 4));
      FillFloat<<<Blocks(std::size_t{tokens} * k), 256>>>(
          x32, std::size_t{tokens} * k, 5u);
      auto* x16 = static_cast<__half*>(Alloc(std::size_t{tokens} * pitch * 2));
      FillHalf<<<Blocks(std::size_t{tokens} * pitch), 256>>>(
          reinterpret_cast<_Float16*>(x16), std::size_t{tokens} * pitch, 6u);
      auto* out = static_cast<float*>(Alloc(std::size_t{tokens} * m * 4));
      CheckHip(hipDeviceSynchronize(), "fill");

      // ht_stages' GEMM choice for a lone matrix (paired matrices never
      // take the strided route; only 2560 x 6144 does, alone).
      const auto gemm = [&] {
        CheckOk(stride != 0
                    ? q::DenseF16Gemm(q::DenseWeights::kF16, w16, x16, out,
                                      tokens, m, k, nullptr, stride)
                    : q::UnquantizedF16Gemm(w16, x16, out, tokens, m, k,
                                            nullptr),
                "wide GEMM");
      };
      const int bn = stride != 0 ? 128 : (tokens >= 256 && m > 640 ? 128 : 64);
      const int reuse = static_cast<int>((tokens + bn - 1) / bn);

      Row r{};
      r.name = sh.name;
      r.tokens = tokens;
      r.reuse = reuse;
      r.count = sh.count;
      r.decode = decode;
      r.gemm = timer.Ms(gemm);
      r.seq = timer.Ms([&] {
        CheckOk(q::HtDecodeRotatedF16(
                    reinterpret_cast<const std::uint8_t*>(codes), su, sv,
                    sh.rows, sh.cols, w16, sh.cols, nullptr),
                "HtDecodeRotatedF16");
        gemm();
      });
      r.trellis = timer.Ms([&] {
        TrellisRepeatKernel<<<decode_blocks, 256>>>(codes, sh.cols, reuse, 0,
                                                    sink);
      });
      r.narrow = timer.Ms([&] {
        if (stride != 0)
          q::HtNarrowRows(x32, x16, tokens, k, stride, nullptr);
        else
          q::NarrowActivations(x32, x16, false, std::size_t{tokens} * k,
                               nullptr);
      });
      const std::size_t in_chunks = std::size_t{tokens} * (k / 128);
      r.rot_in = timer.Ms([&] {
        RotateInKernel<<<static_cast<unsigned>((in_chunks + 7) / 8), 256>>>(
            x32, su, reinterpret_cast<_Float16*>(x16), sh.cols, pitch,
            in_chunks);
      });
      const std::size_t out_chunks = std::size_t{tokens} * (m / 128);
      r.rot_out = timer.Ms([&] {
        RotateOutKernel<<<static_cast<unsigned>((out_chunks + 7) / 8), 256>>>(
            out, sv, sh.rows, out_chunks);
      });
      r.q8 = timer.Ms([&] {
        CheckOk(q::DenseF16Gemm(q::DenseWeights::kQ8_0, wq8, x16, out, tokens,
                                m, k, nullptr, stride),
                "DenseF16Gemm Q8_0");
      });
      r.f16 = timer.Ms([&] {
        CheckOk(q::DenseF16Gemm(q::DenseWeights::kF16, w16, x16, out, tokens,
                                m, k, nullptr, stride),
                "DenseF16Gemm F16");
      });
      rows.push_back(r);

      const double sum = r.decode + r.gemm;
      std::printf(
          "%-10s %5dx%-5d x%-2d tokens %5u route %s reuse %d\n"
          "  decode %8.3f  gemm %8.3f  sum %8.3f  seq %8.3f  decode share "
          "%5.1f %%\n"
          "  trellisR %8.3f  folded(decode x reuse) %9.3f\n"
          "  narrow %8.3f  rot_in %8.3f  rot_out %8.3f\n"
          "  dense q8 %8.3f  dense f16 %8.3f  (in-LDS Q8_0 decode %+8.3f)\n",
          sh.name, sh.rows, sh.cols, sh.count, tokens,
          stride != 0 ? "DenseF16Gemm(kF16,strided)" : "UnquantizedF16Gemm",
          reuse, r.decode, r.gemm, sum, r.seq, 100.0 * r.decode / sum,
          r.trellis, r.decode * reuse, r.narrow, r.rot_in, r.rot_out, r.q8,
          r.f16, r.q8 - r.f16);
      PrintSaves(SavesOf(r.decode, r.trellis, r.narrow, r.rot_in, r.rot_out),
                 sum);
      std::fflush(stdout);
      CheckHip(hipFree(x32), "hipFree");
      CheckHip(hipFree(x16), "hipFree");
      CheckHip(hipFree(out), "hipFree");
    }
    CheckHip(hipFree(codes), "hipFree");
    CheckHip(hipFree(su), "hipFree");
    CheckHip(hipFree(sv), "hipFree");
    CheckHip(hipFree(w16), "hipFree");
    CheckHip(hipFree(wq8), "hipFree");
    CheckHip(hipFree(sink), "hipFree");
  }

  // Whole model: each shape times its matrices in the model.
  for (const std::uint32_t tokens : token_counts) {
    double d = 0, g = 0, s = 0, t = 0, n = 0, ri = 0, ro = 0;
    for (const Row& r : rows) {
      if (r.tokens != tokens)
        continue;
      d += r.count * r.decode;
      g += r.count * r.gemm;
      s += r.count * r.seq;
      t += r.count * r.trellis;
      n += r.count * r.narrow;
      ri += r.count * r.rot_in;
      ro += r.count * r.rot_out;
    }
    std::printf(
        "\nmodel total (all HT4 wide matrices), tokens %u, ms\n"
        "  decode %8.3f  gemm %8.3f  sum %8.3f  seq %8.3f  decode share "
        "%5.1f %%\n"
        "  trellisR %8.3f  narrow %8.3f  rot_in %8.3f  rot_out %8.3f\n",
        tokens, d, g, d + g, s, 100.0 * d / (d + g), t, n, ri, ro);
    PrintSaves(SavesOf(d, t, n, ri, ro), d + g);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
