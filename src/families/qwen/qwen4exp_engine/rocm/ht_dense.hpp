#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_

// Projections of trellis-coded weights (the formats listed in
// projection_formats.hip.hpp: EXL3), read in place: W = diag(sv) Hn M Hn
// diag(su), with M the coded numbers.
//
// Decode and verify passes (up to 8 token rows a launch) take HtDenseGroup:
// one launch for up to four matrices that read the same input, the input
// rotation fused into the shared-memory staging, the trellis decoded in
// registers, and the cross-workgroup sum finished by the last workgroup of
// each 128-row band, which also applies the output rotation and sv.
// Wider passes decode the matrix with both rotations folded in: to f16
// (HtDecodeRotatedF16) for the HT stage's own F16 GEMM, or to Q8_0 blocks
// (HtDecodeRotatedQ8) for the executor's Q8_0 routes, over the rows of a
// mixer's input projections stacked in one matrix.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// Matrices that read the same input share one launch, up to this many.
inline constexpr int kHtMaxGroup = 4;
/// Token rows one HtDenseGroup launch takes.
inline constexpr std::uint32_t kHtMaxTokens = 8;

struct HtMatrix {
  const std::uint8_t* codes;  ///< ht payload, rows x cols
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
  std::uint32_t format;          ///< GGUF tensor type of every matrix
};

/// y_i = W_i x for every matrix of the group, in one launch. False on a bad
/// shape, a format without kernels or too little scratch. Each matrix shape has
/// one split plan at every token count, so a verify batch gives bit for bit the
/// single-token results.
bool HtDenseGroup(const HtGroupArgs& args, hipStream_t stream);

/// Copies rows [first_row, first_row + rows), whole groups of 128, of a stored
/// matrix of `matrix_rows` x `cols` in the order the kernels read. False for a
/// format without kernels.
bool HtArrangeRows(std::uint32_t format, const std::uint8_t* stored,
                   std::size_t cols, std::size_t matrix_rows,
                   std::size_t first_row, std::size_t rows, std::uint8_t* out);

/// Bytes of a stored matrix of `rows` x `cols` in `format`, or zero for a
/// format without kernels.
std::size_t HtCodeBytes(std::uint32_t format, std::size_t rows,
                        std::size_t cols);

/// Scratch one matrix of `rows` x `cols` needs in a group.
std::size_t HtDensePartialFloats(int rows, int cols);
inline std::size_t HtDenseCounters(int rows) {
  return static_cast<std::size_t>(rows / 128) * kHtMaxTokens;
}

/// W = diag(sv) Hn M Hn diag(su) of an ht matrix as row-major f16, rows
/// `ld` values apart (ld >= cols, a multiple of 4). One workgroup per 128 x
/// 128 block.
bool HtDecodeRotatedF16(const std::uint8_t* codes, const float* su,
                        const float* sv, int rows, int cols, void* out, int ld,
                        hipStream_t stream, std::uint32_t format);

/// Bytes of a Q8_0 block (GGUF block_q8_0: f16 scale, 32 int8 codes).
inline constexpr std::size_t kHtQ8BlockBytes = 34;
/// Bytes of `rows` x `cols` (a multiple of 32) as Q8_0 blocks.
inline constexpr std::size_t HtQ8Bytes(std::size_t rows, std::size_t cols) {
  return rows * (cols / 32) * kHtQ8BlockBytes;
}
/// The f16 values HtDecodeRotatedF16 computes, as row-major Q8_0 blocks
/// (cols / 32 a row, rows packed) in the layout of an uploaded Q8_0 tensor,
/// rounded as the host's reference in ht_dense_ops_test rounds: d = amax /
/// 127, stored as f16; q = 127 x / amax, halves away from zero, decided
/// exactly (f16 subnormals included). One workgroup per 128 x 128 block.
bool HtDecodeRotatedQ8(const std::uint8_t* codes, const float* su,
                       const float* sv, int rows, int cols, void* out,
                       hipStream_t stream, std::uint32_t format);

/// The row stride (f16 values) of a wide pass's input rows for an m x k
/// matrix: the output projections' 12 KiB rows are padded from 1,024 rows,
/// as the GDN epilogue pads them for DenseF16Gemm; 0 = unpadded.
std::size_t HtInputStride(std::size_t m, std::size_t k, std::size_t rows);
/// x ([rows][cols] F32) as F16 rows `stride` values apart (0: cols).
void HtNarrowRows(const float* x, void* out, std::size_t rows, std::size_t cols,
                  std::size_t stride, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT_DENSE_HPP_
