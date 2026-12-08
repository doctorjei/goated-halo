// q6g64 matrix-vector kernel (see q6g64_dense.hpp).
//
// L lanes share a row (32 for long rows, 8 for short ones) and run over the
// whole row, so no input split or partial sums are needed. Each lane takes
// 64-value groups g = sub, sub + L, ... of its row: it loads the group's 32
// bytes of low nibbles, 16 bytes of high bit pairs and its 4-byte record,
// forms each code with shifts and masks, and accumulates sum(code * x) and
// sum(x) in f32; the group's scale and bias are applied once per group. The L
// lanes of a row are summed with cross-lane exchanges.
//
// One kernel for every token count, and each token's arithmetic is the same
// as for a single token (the same products, in the same order, and the same
// lane reduction), so a verify batch gives bit for bit the single-token
// results: speculative decoding then never changes greedy output.

#include "src/families/qwen/qwen4exp_engine/rocm/q6g64_dense.hpp"

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;

typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float HalfBits(std::uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(bits)));
}

template<int T, int L>
__global__ __launch_bounds__(kThreads) void Q6g64RowKernel(Q6g64Args a) {
  // Fast-math may otherwise sum each token slot in its own order, so a
  // token's bits would depend on its place in a verify batch.
#pragma clang fp reassociate(off) contract(on)
  constexpr int kRowsPerWg = kThreads / L;
  const int lane = threadIdx.x & (kWave - 1);
  const int sub = lane & (L - 1);
  const int row = blockIdx.x * kRowsPerWg + static_cast<int>(threadIdx.x) / L;
  const int K = a.cols;
  const int G = K / 64;
  const std::size_t S = (static_cast<std::size_t>(13) * K / 16 + 15) / 16 * 16;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t)
    acc[t] = 0.0f;
  if (row < a.rows) {
    const std::uint8_t* p = a.w + static_cast<std::size_t>(row) * S;
    for (int g = sub; g < G; g += L) {
      const u32x4 lo0 = *reinterpret_cast<const u32x4*>(p + 32 * g);
      const u32x4 lo1 = *reinterpret_cast<const u32x4*>(p + 32 * g + 16);
      const u32x4 hi = *reinterpret_cast<const u32x4*>(p + K / 2 + 16 * g);
      const std::uint32_t rec =
          *reinterpret_cast<const std::uint32_t*>(p + 3 * K / 4 + 4 * g);
      const float scale = HalfBits(rec & 0xFFFFu);
      const float bias = HalfBits(rec >> 16);
      const std::uint32_t lw[8] = {lo0[0], lo0[1], lo0[2], lo0[3],
                                   lo1[0], lo1[1], lo1[2], lo1[3]};
      const std::uint32_t hw[4] = {hi[0], hi[1], hi[2], hi[3]};
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t >= a.n_tokens)
          break;
        const float4* xv = reinterpret_cast<const float4*>(
            a.x + static_cast<std::size_t>(t) * a.x_stride + 64 * g);
        float dot = 0.0f, sx = 0.0f;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const float4 x4 = xv[q];
          const float xs[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int m = 4 * q + e;  // value index in the group
            const std::uint32_t code =
                ((lw[m >> 3] >> (4 * (m & 7))) & 0xFu) |
                (((hw[m >> 4] >> (2 * (m & 15))) & 0x3u) << 4);
            dot += static_cast<float>(code) * xs[e];
            sx += xs[e];
          }
        }
        acc[t] += scale * dot + bias * sx;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int s = L / 2; s > 0; s >>= 1)
      acc[t] += __shfl_xor(acc[t], s, kWave);
  if (row < a.rows && sub == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (t < a.n_tokens)
        a.out[static_cast<std::size_t>(t) * a.out_stride + row] = acc[t];
  }
}

template<int T>
bool Launch(const Q6g64Args& a, hipStream_t stream) {
  if (a.cols / 64 >= 32) {
    constexpr int L = 32;
    Q6g64RowKernel<T, L><<<dim3((a.rows + kThreads / L - 1) / (kThreads / L)),
                           kThreads, 0, stream>>>(a);
  } else {
    constexpr int L = 8;
    Q6g64RowKernel<T, L><<<dim3((a.rows + kThreads / L - 1) / (kThreads / L)),
                           kThreads, 0, stream>>>(a);
  }
  return hipGetLastError() == hipSuccess;
}

// One thread per (row, 64-value group); writes the group's 64 values.
__global__ __launch_bounds__(256) void Q6g64DecodeF16Kernel(
    const std::uint8_t* __restrict__ w, int rows, int cols,
    _Float16* __restrict__ out) {
  const int G = cols / 64;
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * G)
    return;
  const std::size_t r = i / G;
  const int g = static_cast<int>(i % G);
  const std::size_t S =
      (static_cast<std::size_t>(13) * cols / 16 + 15) / 16 * 16;
  const std::uint8_t* p = w + r * S;
  const u32x4 lo0 = *reinterpret_cast<const u32x4*>(p + 32 * g);
  const u32x4 lo1 = *reinterpret_cast<const u32x4*>(p + 32 * g + 16);
  const u32x4 hi = *reinterpret_cast<const u32x4*>(p + cols / 2 + 16 * g);
  const std::uint32_t rec =
      *reinterpret_cast<const std::uint32_t*>(p + 3 * cols / 4 + 4 * g);
  const float scale = HalfBits(rec & 0xFFFFu);
  const float bias = HalfBits(rec >> 16);
  const std::uint32_t lw[8] = {lo0[0], lo0[1], lo0[2], lo0[3],
                               lo1[0], lo1[1], lo1[2], lo1[3]};
  const std::uint32_t hw[4] = {hi[0], hi[1], hi[2], hi[3]};
  _Float16* dst = out + r * cols + 64 * g;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    std::uint32_t o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      std::uint32_t pair = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = 8 * q + 2 * e + h;
        const std::uint32_t code =
            ((lw[m >> 3] >> (4 * (m & 7))) & 0xFu) |
            (((hw[m >> 4] >> (2 * (m & 15))) & 0x3u) << 4);
        const _Float16 val =
            static_cast<_Float16>(static_cast<float>(code) * scale + bias);
        pair |=
            static_cast<std::uint32_t>(__builtin_bit_cast(std::uint16_t, val))
            << (16 * h);
      }
      o[e] = pair;
    }
    *reinterpret_cast<u32x4*>(dst + 8 * q) = u32x4{o[0], o[1], o[2], o[3]};
  }
}

}  // namespace

bool Q6g64Dense(const Q6g64Args& a, hipStream_t stream) {
  if (a.rows <= 0 || a.cols <= 0 || a.cols % 64 != 0 || a.n_tokens < 1 ||
      a.n_tokens > static_cast<int>(kQ6g64MaxTokens))
    return false;
  switch (a.n_tokens) {
    case 1:
      return Launch<1>(a, stream);
    case 2:
      return Launch<2>(a, stream);
    case 3:
    case 4:
      return Launch<4>(a, stream);
    default:
      return Launch<8>(a, stream);
  }
}

bool Q6g64DecodeF16(const std::uint8_t* w, int rows, int cols, void* out,
                    hipStream_t stream) {
  if (rows <= 0 || cols <= 0 || cols % 64 != 0)
    return false;
  const std::size_t n = static_cast<std::size_t>(rows) * (cols / 64);
  Q6g64DecodeF16Kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                         stream>>>(w, rows, cols, static_cast<_Float16*>(out));
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm
