#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_PROJECTION_FORMATS_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_PROJECTION_FORMATS_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/exl3_projection_format.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/ht4_projection_format.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

// The formats the projection kernels (ht_dense.hip.cpp) run: matrices rotated
// on both sides in blocks of 128, of trellis-coded 16 x 16 tiles in the mul1
// codebook. The kernels read the 8 tiles of 128 rows together, by 128 rows,
// then 16 columns. A new format is a struct with the members below and a line
// in ProjectionFormats, plus one in kProjectionFormats (weights.hpp) when it is
// a registered one. All decode at compile time: a kernel is built per format.
//
//   kType            the GGUF tensor type
//   Lane             a lane's part of a tile's bitstream
//   (trellis_tiles.hip.hpp)
//
// Where the four value pairs k of a lane belong in their tile:
//   Column(lane)     the first column of the lane's pairs
//   Row(lane, k)     the row of pair k; its column is Column(lane) + 2 *
//                    kPairStep * Input(0, k)
//
// A wave takes 8 tiles a step, 8 / kStepCols of each of kStepCols columns of
// tiles, and keeps 8 sums a lane:
//   Sum(tile, k)     the sum that pair k of the step's row tile `tile` adds to
//   Input(col, k)    its input, of the lane's four: pairs kPairStep apart from
//                    Column(lane) on
//   Gather(acc, tile, t, lane)
//                    adds the sums of the lanes that share a row of a tile, for
//                    token t. The lanes for which Gathers(lane) then hold the
//                    sum of row GatheredRow(lane)
//
//   Spread(row)      a permutation of 0..31 that keeps a wave's stores to a
//                    decoded block on different memory banks
//   kArrange         puts rows [first_row, first_row + rows) of the stored
//                    tiles in the kernels' order at upload; null when they are
//                    stored so
//
// Kernels share a format's members. Where a measurement shows that one kernel
// needs its own, derive from the format, replace that member and launch the
// kernel with the derived struct; the format and the other kernels stay as is.

template<class... Formats>
struct ProjectionFormatList {};

using ProjectionFormats = ProjectionFormatList<Ht4, Exl3<quant::kExl3b5>>;

/// Calls fn.operator()<Format>() for the listed format of type `type`. False
/// when the list has none.
template<class Fn, class... Formats>
bool WithProjectionFormat(ProjectionFormatList<Formats...>, std::uint32_t type,
                          Fn&& fn) {
  return (
      (type == Formats::kType && (fn.template operator()<Formats>(), true)) ||
      ...);
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_PROJECTION_FORMATS_HIP_HPP_
