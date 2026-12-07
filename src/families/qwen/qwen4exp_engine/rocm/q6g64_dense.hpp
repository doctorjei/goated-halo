#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_Q6G64_DENSE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_Q6G64_DENSE_HPP_

// Projections of q6g64 weights (GgmlType::kQ6G64, src/runtime/quant/
// q6g64_store.hpp), read in place. Each row is pad(13 K / 16, 16) bytes: K/2
// bytes of low nibbles, K/4 bytes of high bit pairs, then K/64 records (f16
// scale, f16 bias); value = code * scale + bias, code 0..63.
//
// y[t][r] = sum_g scale_g * (sum_k code_k x_k) + bias_g * (sum_k x_k), in
// f32, up to 8 token rows a launch; each token's arithmetic is the same as
// for a single token, so verify batches give bit for bit the single-token
// results. Wider passes decode the matrix to f16 (Q6g64DecodeF16) for an F16
// GEMM.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// Token rows one Q6g64Dense launch takes.
inline constexpr std::uint32_t kQ6g64MaxTokens = 8;

struct Q6g64Args {
  const std::uint8_t* w;  ///< kQ6G64 payload, rows x cols
  const float* x;         ///< [n_tokens][x_stride]
  float* out;             ///< [n_tokens][out_stride]
  int rows;
  int cols;      ///< multiple of 64
  int n_tokens;  ///< 1..kQ6g64MaxTokens
  int x_stride;
  int out_stride;
};

/// y = W x for args.n_tokens rows. False on a bad shape.
bool Q6g64Dense(const Q6g64Args& args, hipStream_t stream);

/// The matrix (rows x cols, cols a multiple of 64) as row-major f16.
bool Q6g64DecodeF16(const std::uint8_t* w, int rows, int cols, void* out,
                    hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_Q6G64_DENSE_HPP_
