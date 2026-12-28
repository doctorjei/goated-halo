#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's routes for dense projections stored in a stage's format
// (encoded): wide prompt passes run them on the Q8_0 routes over the Q8_0
// rows their stage decodes (Stages::DenseQ8Rows); other passes call the stage.

using ext::qwen::qwen4exp::DenseSlot;

bool Executor::EncodedQ8Route(std::initializer_list<const DeviceTensor*> parts,
                              std::uint32_t n_tokens, DenseSlot slot) const {
  // Wide prompt passes are never captured; the output head (few logit rows,
  // the largest matrix) keeps its stage's route.
  if (capturing_ || !WideProjections(n_tokens) || n_tokens < kEncodedQ8Rows ||
      parts.size() == 0 || parts.size() > kMaxEncodedQ8Parts)
    return false;
  ext::qwen::qwen4exp::Tensor tensors[kMaxEncodedQ8Parts];
  std::size_t count = 0;
  bool encoded = false;
  for (const DeviceTensor* w : parts) {
    encoded = encoded || w->format_state != nullptr;
    if (w->empty() ||
        (w->format_state == nullptr && w->type != GgmlType::kQ8_0) ||
        w->experts != 1 || w == &model_->output() ||
        w->cols > model_->q8_input_cols())
      return false;
    tensors[count++] = ToTensor(*w);
  }
  return encoded && stages_->HasDenseQ8Rows({tensors, count}, slot);
}

DeviceTensor Executor::EncodedQ8View(
    std::initializer_list<const DeviceTensor*> parts, std::uint32_t n_tokens,
    DenseSlot slot, std::string* error_msg) const {
  ext::qwen::qwen4exp::Tensor tensors[kMaxEncodedQ8Parts];
  std::size_t count = 0;
  DeviceTensor view;
  for (const DeviceTensor* w : parts) {
    if (count == kMaxEncodedQ8Parts) {
      AssignError(error_msg, "too many projections for one Q8_0 view");
      return {};
    }
    tensors[count++] = ToTensor(*w);
    view.rows += w->rows;
  }
  const void* rows = stages_->DenseQ8Rows(
      StageCtx(nullptr, n_tokens, error_msg), {tensors, count}, slot);
  if (rows == nullptr) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "stage Q8_0 rows failed";
    return {};
  }
  view.data = const_cast<void*>(rows);
  view.type = GgmlType::kQ8_0;
  view.cols = tensors[0].cols();
  return view;
}

DeviceTensor Executor::EncodedQ8Shape(const DeviceTensor& w,
                                      std::uint32_t n_tokens) const {
  if (!EncodedQ8Route({&w}, n_tokens, DenseSlot::kProjection))
    return w;
  DeviceTensor shape;
  shape.type = GgmlType::kQ8_0;
  shape.rows = w.rows;
  shape.cols = w.cols;
  return shape;
}

bool Executor::EncodedQ8Stack(std::initializer_list<const DeviceTensor*> parts,
                              std::uint32_t n_tokens, DeviceTensor* view,
                              std::string* error_msg) const {
  if (!EncodedQ8Route(parts, n_tokens, DenseSlot::kMixerInput))
    return true;
  *view = EncodedQ8View(parts, n_tokens, DenseSlot::kMixerInput, error_msg);
  return !view->empty();
}

DeviceTensor Executor::EncodedQ8Rows(const DeviceTensor& w,
                                     std::uint32_t n_tokens,
                                     std::string* error_msg) const {
  return w.format_state != nullptr
             ? EncodedQ8View({&w}, n_tokens, DenseSlot::kProjection, error_msg)
             : w;
}

std::optional<bool> Executor::EncodedDense(const DeviceTensor& w,
                                           const float* x, float* out,
                                           std::uint32_t n_tokens,
                                           std::string* error_msg) const {
  // Wide prompt passes: the Q8_0 routes over the stage's Q8_0 rows.
  if (!EncodedQ8Route({&w}, n_tokens, DenseSlot::kProjection))
    return std::nullopt;
  const DeviceTensor view =
      EncodedQ8View({&w}, n_tokens, DenseSlot::kProjection, error_msg);
  return !view.empty() && Dense(view, x, out, n_tokens, error_msg);
}

std::optional<bool> Executor::StagedGatedPair(const DeviceTensor& gate,
                                              const DeviceTensor& up,
                                              const float* x, float* out,
                                              std::uint32_t n_tokens,
                                              std::string* error_msg) const {
  // Encoded projections share one stage call, unless both take the Q8_0
  // routes over their stage's rows (Dense).
  if ((gate.format_state == nullptr && up.format_state == nullptr) ||
      (EncodedQ8Route({&gate}, n_tokens, DenseSlot::kProjection) &&
       EncodedQ8Route({&up}, n_tokens, DenseSlot::kProjection)))
    return std::nullopt;
  const ext::qwen::qwen4exp::LinearJob jobs[] = {{ToTensor(gate), out},
                                                 {ToTensor(up), s_.shexp_gate}};
  if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
    return false;
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

bool Executor::StagedHalfOutput(const DeviceTensor& w, __half* x_half,
                                std::uint32_t half_stride, float* out,
                                std::uint32_t n_tokens,
                                std::string* error_msg) const {
  if (EncodedQ8Route({&w}, n_tokens, DenseSlot::kProjection)) {
    // The Q8_0 projection's call over the stage's Q8_0 rows.
    const DeviceTensor q8 =
        EncodedQ8View({&w}, n_tokens, DenseSlot::kProjection, error_msg);
    if (q8.empty())
      return false;
    if (!DenseF16Gemm(WeightsOf(q8), q8.data, x_half, out, n_tokens, q8.rows,
                      q8.cols, stream_, half_stride)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  ext::qwen::qwen4exp::LinearInput in{nullptr, n_tokens, 1, nullptr};
  in.x_half = x_half;
  in.half_stride = half_stride;
  return StageLinear(w, in, out, n_tokens, error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
