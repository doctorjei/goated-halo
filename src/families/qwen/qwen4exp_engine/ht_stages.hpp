#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_

#include <cstddef>
#include <span>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// Uploads an HT4 tensor kept in place (format_state: its EncodedDense): the
/// codes as they are, the rotation vectors widened to f32.
Tensor UploadHtDense(const TensorRef& tensor, UploadContext& upload);

/// The HT4 projections of the stages. Every dense projection with a
/// format_state is HT4 (I4R128 states sit only on routed experts, which the
/// stages' MoeFfn runs itself), so its format_state is an EncodedDense. Up to
/// kWideRows - 1 token rows run on the matrix-vector kernels, 8 rows a
/// launch; wider passes decode each matrix to f16, rotations folded in, for
/// the F16 GEMM.
class HtProjections {
public:
  /// From this many rows a matrix is decoded for a GEMM: below it the
  /// matrix-vector kernels win (a 32-token prompt ran at 110 tok/s decoded,
  /// 125 tok/s on the kernels).
  static constexpr std::uint32_t kWideRows = 33;

  /// Device scratch for the layers' and output head's HT4 projections;
  /// zero when there are none.
  [[nodiscard]] std::size_t ScratchBytes(const Limits& limits);
  /// `scratch` holds ScratchBytes() zeroed bytes.
  void Attach(void* scratch) noexcept;
  /// The jobs, which all read `in`; every tensor must be HT4.
  bool Run(const StageContext& ctx, std::span<const LinearJob> jobs,
           const LinearInput& in) const;

private:
  bool Narrow(const StageContext& ctx, std::span<const LinearJob> jobs,
              const LinearInput& in) const;
  bool Wide(const StageContext& ctx, std::span<const LinearJob> jobs,
            const LinearInput& in) const;

  std::size_t partial_floats_{0};
  std::size_t counters_{0};
  std::size_t w16_elems_{0};
  std::size_t x16_elems_{0};
  float* partials_{nullptr};
  unsigned* counter_words_{nullptr};
  void* w16_{nullptr};
  void* x16_{nullptr};
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_HT_STAGES_HPP_
