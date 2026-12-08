#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_

// Projections of 4-bit ht weights (GgmlType::kHT4, src/runtime/quant/
// ht4_store.hpp), read in place: W = diag(sv) Hn M Hn diag(su), with M the
// trellis-coded numbers.
//
// Decode and verify passes (up to 8 token rows a launch) take HtDenseGroup:
// one launch for up to four matrices that read the same input, the input
// rotation fused into the shared-memory staging, the trellis decoded in
// registers, and the cross-workgroup sum finished by the last workgroup of
// each 128-row band, which also applies the output rotation and sv.
// Wider passes decode the matrix to f16 with both rotations folded in
// (HtDecodeRotatedF16) for an F16 GEMM.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace gufo::models::qwen4exp::rocm {

/// Matrices that read the same input share one launch, up to this many.
inline constexpr int kHtMaxGroup = 4;
/// Token rows one HtDenseGroup launch takes.
inline constexpr std::uint32_t kHtMaxTokens = 8;

struct HtMatrix {
  const std::uint8_t* codes;  ///< kHT4 payload, rows x cols
  const float* su;            ///< [cols] input-side vector
  const float* sv;            ///< [rows] output-side vector
  float* out;                 ///< [n_tokens][out_stride]
  int rows;
  int out_stride;
};

struct HtGroupArgs {
  HtMatrix m[kHtMaxGroup];
  int count;  ///< 1..kHtMaxGroup
  const float* x;
  int cols;      ///< shared input width
  int n_tokens;  ///< 1..kHtMaxTokens
  int x_stride;
  float* partials;               ///< scratch shared by the group
  unsigned* counters;            ///< zeroed; each use resets them
  std::size_t partial_capacity;  ///< floats available at partials
  std::size_t counter_capacity;  ///< counters available
};

/// y_i = W_i x for every matrix of the group, in one launch. False on a bad
/// shape or too little scratch. Each matrix shape has one split plan at every
/// token count, so a verify batch gives bit for bit the single-token results.
bool HtDenseGroup(const HtGroupArgs& args, hipStream_t stream);

/// Scratch one matrix of `rows` x `cols` needs in a group.
std::size_t HtDensePartialFloats(int rows, int cols);
inline std::size_t HtDenseCounters(int rows) {
  return static_cast<std::size_t>(rows / 128);
}

/// W = diag(sv) Hn M Hn diag(su) of a kHT4 matrix as row-major f16, rows
/// `ld` values apart (ld >= cols, a multiple of 4). One workgroup per 128 x
/// 128 block.
bool HtDecodeRotatedF16(const std::uint8_t* codes, const float* su,
                        const float* sv, int rows, int cols, void* out, int ld,
                        hipStream_t stream);

/// The row stride (f16 values) of a wide pass's input rows for an m x k
/// matrix: the output projections' 12 KiB rows are padded from 1,024 rows,
/// as the GDN epilogue pads them for DenseF16Gemm; 0 = unpadded.
std::size_t HtInputStride(std::size_t m, std::size_t k, std::size_t rows);
/// x ([rows][cols] F32) as F16 rows `stride` values apart (0: cols).
void HtNarrowRows(const float* x, void* out, std::size_t rows, std::size_t cols,
                  std::size_t stride, hipStream_t stream);

/// SCRATCH (calibration): adds X^T X of `rows` input rows (F32 `x`, else F16
/// `xh` `stride` values apart) to the upper 16 x 16 tiles of `g` [cols][cols].
void HtGram(const float* x, const void* xh, std::size_t stride,
            std::uint32_t rows, std::uint32_t cols, float* g,
            hipStream_t stream);

/// SCRATCH (calibration): adds X^T X of `rows` input rows (as HtGram) to
/// Gram record `key` of the file that environment variable `file_env`
/// names, allocated on first use, and merges `names` (the tensors reading
/// this input) into its name list. Each file is written at exit as records
/// of [u32 name count]{[u32 length][name]}[u32 cols][u64 rows][upper
/// triangle of X^T X / rows, f32 row-major] (tools/ht4/quantize.py
/// read_hessians). Aborts without device memory for a record.
void RecordGram(const char* file_env, const std::string& key,
                std::span<const std::string> names, const float* x,
                const void* xh, std::size_t stride, std::uint32_t rows,
                std::uint32_t cols, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_
