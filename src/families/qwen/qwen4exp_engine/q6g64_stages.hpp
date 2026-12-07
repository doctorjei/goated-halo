#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_Q6G64_STAGES_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_Q6G64_STAGES_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// Uploads a Q6G64 tensor kept in place: the rows as they are.
Tensor UploadQ6g64Dense(const TensorRef& tensor, UploadContext& upload);

/// The Q6G64 projections of the stages (the hyper-connection mixers' down
/// and up projections). Up to kWideRows - 1 token rows run on the
/// matrix-vector kernel, 8 rows a launch; wider passes decode the matrix to
/// f16 for the F16 GEMM.
class Q6g64Projections {
public:
  static constexpr std::uint32_t kWideRows = kHalfInputRows;

  /// Device scratch for decoding the widest Q6G64 matrix of the layers
  /// (`mixer_elems` values) and narrowing `max_batch` input rows; zero
  /// without any.
  [[nodiscard]] std::size_t ScratchBytes(std::size_t mixer_elems,
                                         std::size_t max_cols,
                                         std::uint32_t max_batch);
  void Attach(void* scratch) noexcept;
  bool Run(const StageContext& ctx, const LinearJob& job,
           const LinearInput& in) const;

private:
  std::size_t w16_elems_{0};
  std::size_t x16_elems_{0};
  void* w16_{nullptr};
  void* x16_{nullptr};
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_Q6G64_STAGES_HPP_
