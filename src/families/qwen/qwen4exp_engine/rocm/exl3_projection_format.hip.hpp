#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXL3_PROJECTION_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXL3_PROJECTION_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/trellis_tiles.hip.hpp"
#include "src/runtime/quant/exl3_format.hpp"

namespace gufo::models::qwen4exp::rocm {

/// EXL3 projections (exl3_format.hpp) for the kernels of ht_dense.hip.cpp (the
/// interface is in projection_formats.hip.hpp). The places of the values
/// (Exl3PlaceOf) give lanes 4 r .. 4 r + 3 rows r and r + 8.
template<std::uint32_t kId>
struct Exl3 {
  static constexpr std::uint32_t kType = kId;
  static constexpr int kBits = quant::FormatBits(kId);
  using Lane = TrellisLane<kBits>;

  static constexpr int kStepCols = 2;
  static constexpr int kPairStep = 4;
  static constexpr __forceinline__ int Column(int lane) {
    return 2 * (lane & 3);
  }
  static constexpr __forceinline__ int Row(int lane, int k) {
    return (lane >> 2) + 8 * (k >> 1);
  }
  __device__ static __forceinline__ int Sum(int tile, int k) {
    return tile * 2 + (k >> 1);
  }
  static constexpr __forceinline__ int Input(int col, int k) {
    return col * 2 + (k & 1);
  }

  // Even lanes gather the sums of the first of their two rows, odd lanes those
  // of the second.
  template<int T>
  __device__ static __forceinline__ float Gather(const float (&acc)[8][T],
                                                 int tile, int t, int lane) {
    const bool odd = (lane & 1) != 0;
    const float lo = acc[2 * tile][t];
    const float hi = acc[2 * tile + 1][t];
    const float s = (odd ? hi : lo) + __shfl_xor(odd ? lo : hi, 1, 32);
    return s + __shfl_xor(s, 2, 32);
  }
  __device__ static __forceinline__ bool Gathers(int lane) {
    return (lane & 2) == 0;
  }
  __device__ static __forceinline__ int GatheredRow(int lane) {
    return (lane >> 2) + 8 * (lane & 1);
  }

  __device__ static __forceinline__ int Spread(int row) {
    return ((row & 7) << 2) | ((row >> 3) & 3);
  }

  static constexpr auto kArrange =
      [](const std::uint8_t* stored, std::size_t cols, std::size_t matrix_rows,
         std::size_t first_row, std::size_t rows, std::uint8_t* out) {
        quant::Exl3TilesByBand(stored, kBits, cols, matrix_rows, first_row,
                               rows, out);
      };

  /// Whether the pairs of every lane are where the format puts their values.
  static constexpr bool PlacesValues() {
    for (int i = 0; i < 256; ++i) {
      const int lane = i / 8, k = i % 8 / 2;
      const quant::Exl3Place place = quant::Exl3PlaceOf(i);
      if (Row(lane, k) != place.output ||
          Column(lane) + 2 * kPairStep * Input(0, k) + i % 2 != place.input)
        return false;
    }
    return true;
  }
};
static_assert(Exl3<quant::kExl3b5>::PlacesValues());

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXL3_PROJECTION_FORMAT_HIP_HPP_
