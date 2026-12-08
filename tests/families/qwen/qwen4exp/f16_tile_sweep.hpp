#ifndef GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_F16_TILE_SWEEP_HPP_
#define GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_F16_TILE_SWEEP_HPP_

// Scratch (not for upstream): F16-weight instantiations of the fused SSM
// input and attention QKV projections over alternative tile plans, for
// f16_tile_sweep_bench.cpp. Defined in f16_tile_sweep_kernels.hip.cpp.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen4exp::rocm::f16_tile_sweep {

/// One tile plan: K blocks per LDS stage and row tiles per raster group.
/// BM 256, BN 128, WM 8, WN 1 are fixed by both fused epilogues.
struct Variant {
  int bk;
  int row_group;
  bool current;  ///< the plan the kF16 route runs today
};

int AttentionVariantCount();
Variant AttentionVariant(int index);
/// Returns false when the plan's row group does not divide the row tiles.
bool AttentionF16Variant(int index, const void* weights, const __half* input,
                         const float* q_gamma, const float* k_gamma,
                         float* query, float* gate, __half* keys,
                         __half* values, std::uint32_t n_tokens,
                         const std::uint32_t* position, float theta, float eps,
                         std::uint32_t heads, std::uint32_t hidden,
                         hipStream_t stream);

int SsmVariantCount();
Variant SsmVariant(int index);
/// split: QKV tiles then Z tiles as two launches (the production z_stream
/// route, here on one stream); otherwise one launch over all rows.
bool SsmF16Variant(int index, bool split, const void* w, const __half* x,
                   const float* conv_w, const float* history, float* qkvz,
                   float* convolved, std::uint32_t n_tokens, std::uint32_t m,
                   std::uint32_t k, std::uint32_t channels,
                   hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm::f16_tile_sweep

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_F16_TILE_SWEEP_HPP_
