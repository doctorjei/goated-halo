#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_

#include <cstddef>
#include <span>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// Uploads a projection kept in place (format_state: its EncodedDense): the
/// codes in the order its kernels read, the rotation vectors widened to f32.
Tensor UploadHtDense(const TensorRef& tensor, UploadContext& upload);

/// The encoded projections of the stages, in one of kProjectionFormats.
/// The format_state of every dense projection that has one is an EncodedDense
/// (expert states sit only on routed experts, which the stages' MoeFfn runs
/// itself). Up to
/// kWideRows - 1 token rows run on the matrix-vector kernels, 8 rows a
/// launch; wider passes decode each matrix to f16, rotations folded in, for
/// the F16 GEMM. Wide prompt passes take Q8Rows instead wherever it serves
/// the tensors (HasQ8Rows): those f16 rows as Q8_0 blocks, stacked per mixer
/// input, run on the executor's Q8_0 routes.
class HtProjections {
public:
  /// From this many rows a matrix is decoded for a GEMM: below it the
  /// matrix-vector kernels win (a 32-token prompt ran at 110 tok/s decoded,
  /// 125 tok/s on the kernels).
  static constexpr std::uint32_t kWideRows = kHalfInputRows;

  /// Device scratch for the layers' and output head's encoded projections;
  /// zero when there are none.
  [[nodiscard]] std::size_t ScratchBytes(const Limits& limits);
  /// `scratch` holds ScratchBytes() zeroed bytes.
  void Attach(void* scratch) noexcept;
  /// The jobs, which all read `in`; every tensor must be encoded.
  bool Run(const StageContext& ctx, std::span<const LinearJob> jobs,
           const LinearInput& in) const;
  /// Whether Q8Rows serves `parts` (encoded or Q8_0) in `slot`: one width,
  /// whole 128-row bands, and room in the slot's region.
  [[nodiscard]] bool HasQ8Rows(std::span<const Tensor> parts,
                               DenseSlot slot) const;
  /// Stages::DenseQ8Rows: each encoded part decoded to Q8_0 blocks with both
  /// rotations folded in (rocm::HtDecodeRotatedQ8), each Q8_0 part copied, at
  /// its row offset of one stacked matrix. kMixerInput has its own region;
  /// kProjection shares Wide's.
  const void* Q8Rows(const StageContext& ctx, std::span<const Tensor> parts,
                     DenseSlot slot) const;

private:
  bool Narrow(const StageContext& ctx, std::span<const LinearJob> jobs,
              const LinearInput& in) const;
  bool Wide(const StageContext& ctx, std::span<const LinearJob> jobs,
            const LinearInput& in) const;
  /// The kMixerInput region: the largest stack as Q8_0 and its tail.
  [[nodiscard]] std::size_t StackBytes() const noexcept;

  std::size_t partial_floats_{0};
  std::size_t counters_{0};
  std::size_t w16_elems_{0};
  std::size_t x16_elems_{0};
  std::size_t stack_elems_{0};
  float* partials_{nullptr};
  unsigned* counter_words_{nullptr};
  void* w16_{nullptr};
  void* x16_{nullptr};
  void* stack_q8_{nullptr};
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_
