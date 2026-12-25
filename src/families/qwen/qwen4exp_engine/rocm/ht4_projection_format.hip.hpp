#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT4_PROJECTION_FORMAT_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT4_PROJECTION_FORMAT_HIP_HPP_

#include "src/families/qwen/qwen4exp_engine/rocm/trellis_tiles.hip.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::models::qwen4exp::rocm {

/// HT4 projections (ht4_store.hpp) for the kernels of ht_dense.hip.cpp (the
/// interface is in projection_formats.hip.hpp). Value i of a tile is at row
/// i / 8 % 16 and column 8 (i / 128) + i % 8: lanes l and l + 16 share a row.
struct Ht4 {
  static constexpr std::uint32_t kType =
      static_cast<std::uint32_t>(core::GgmlType::kHT4);
  using Lane = TrellisLane<4>;

  static constexpr int kStepCols = 1;
  static constexpr int kPairStep = 1;
  __device__ static __forceinline__ int Column(int lane) {
    return 8 * (lane >> 4);
  }
  __device__ static __forceinline__ int Row(int lane, int) { return lane & 15; }
  __device__ static __forceinline__ int Sum(int tile, int) { return tile; }
  __device__ static __forceinline__ int Input(int, int k) { return k; }

  template<int T>
  __device__ static __forceinline__ float Gather(const float (&acc)[8][T],
                                                 int tile, int t, int) {
    return acc[tile][t] + __shfl_xor(acc[tile][t], 16, 32);
  }
  __device__ static __forceinline__ bool Gathers(int lane) { return lane < 16; }
  __device__ static __forceinline__ int GatheredRow(int lane) { return lane; }

  __device__ static __forceinline__ int Spread(int row) { return row & 31; }

  static constexpr std::nullptr_t kArrange = nullptr;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HT4_PROJECTION_FORMAT_HIP_HPP_
