#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/ht_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/q6g64_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

namespace rocm = ::gufo::models::qwen4exp::rocm;
using ::gufo::models::qwen4exp::EncodedDense;

const I4rExperts* State(const Tensor& t) {
  return static_cast<const I4rExperts*>(t.format_state());
}

class DefaultWithI4r final : public Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return kDefaultRecurrentState;
  }

  // The I4R128 region, then the HT4 and Q6G64 projections' (each 256-byte
  // aligned).
  std::size_t ScratchBytes(const Limits& limits) const override {
    const auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
    ht_offset_ = align(I4rScratchBytes(limits));
    q6_offset_ = ht_offset_ + align(ht_.ScratchBytes(limits));
    std::size_t elems = 0;
    std::size_t cols = 0;
    for (const Layer& l : limits.layers) {
      for (const TensorId id : {TensorId::kHcAttnDown, TensorId::kHcAttnUp,
                                TensorId::kHcFfnDown, TensorId::kHcFfnUp}) {
        const Tensor t = l.tensor(id);
        if (t.empty() || Format(t) != core::GgmlType::kQ6G64)
          continue;
        elems = std::max<std::size_t>(elems, std::size_t{t.rows()} * t.cols());
        cols = std::max<std::size_t>(cols, t.cols());
      }
    }
    return q6_offset_ + q6_.ScratchBytes(elems, cols, limits.max_batch);
  }

  // Every I4R128 layer, the MTP draft block's too (its config matches the
  // trunk's), has the same expert geometry: the first one sizes the region.
  std::size_t I4rScratchBytes(const Limits& limits) const {
    std::vector<Layer> layers(limits.layers.begin(), limits.layers.end());
    if (limits.mtp.valid())
      layers.push_back(limits.mtp);
    for (const Layer& layer : layers) {
      const Tensor gate = layer.tensor(TensorId::kFfnGateExps);
      if (State(gate) == nullptr)
        continue;
      const std::size_t slots =
          std::size_t{limits.max_batch} * State(gate)->used;
      const std::size_t experts = gate.experts();
      up_counters_ = slots * (gate.rows() / 128);
      // Counters, then the prompt-pass grouping (all 4-byte words) and the
      // rotated input (f16).
      std::size_t words =
          up_counters_ + std::size_t{limits.max_batch} * (gate.cols() / 128);
      offsets_.clear();
      for (const std::size_t n :
           {experts + 1, experts, slots,
            2 * std::size_t{rocm::I4rPromptItems(slots, experts)},
            std::size_t{1}}) {
        words = (words + 3) / 4 * 4;  // 16-byte aligned regions
        offsets_.push_back(words);
        words += n;
      }
      words = (words + 3) / 4 * 4;
      offsets_.push_back(words);
      return words * 4 + std::size_t{limits.max_batch} * gate.cols() * 2;
    }
    return 0;
  }

  bool Attach(const Attachment& attachment, std::string* error) override {
    counters_ = static_cast<unsigned*>(attachment.scratch);
    if (counters_ != nullptr) {
      auto* base = static_cast<std::uint8_t*>(attachment.scratch);
      ht_.Attach(base + ht_offset_);
      q6_.Attach(base + q6_offset_);
    }
    if (counters_ == nullptr ||
        (hipMemsetAsync(counters_, 0, attachment.scratch_bytes,
                        attachment.stream) == hipSuccess &&
         hipStreamSynchronize(attachment.stream) == hipSuccess))
      return true;
    *error = "I4R128 arrival counters could not be cleared";
    return false;
  }

  // Dense projections with a format_state: HT4 (ht_stages.hpp) or Q6G64
  // (q6g64_stages.hpp).
  bool Linear(const StageContext& ctx, const Tensor& w, const LinearInput& in,
              float* out) override {
    const LinearJob job{w, out};
    return Format(w) == core::GgmlType::kQ6G64 ? q6_.Run(ctx, job, in)
                                               : ht_.Run(ctx, {&job, 1}, in);
  }

  bool LinearGroup(const StageContext& ctx, std::span<const LinearJob> jobs,
                   const LinearInput& in) override {
    bool all = true;
    for (const LinearJob& job : jobs)
      all = all && Format(job.w) == core::GgmlType::kHT4;
    if (all)
      return ht_.Run(ctx, jobs, in);
    for (const LinearJob& job : jobs) {
      if (!(job.w.format_state() != nullptr
                ? Linear(ctx, job.w, in, job.out)
                : ctx.defaults.Linear(ctx, job.w, in, job.out)))
        return false;
    }
    return true;
  }

  // HT4 projections of wide prompt passes: their f16 rows for the
  // executor's F16 routes.
  bool HasDenseHalfRows(std::span<const Tensor> parts,
                        HalfSlot slot) const override {
    for (const Tensor& t : parts) {
      if (Format(t) != core::GgmlType::kHT4)
        return false;
    }
    return ht_.HasHalfRows(parts, slot);
  }

  const void* DenseHalfRows(const StageContext& ctx,
                            std::span<const Tensor> parts,
                            HalfSlot slot) override {
    if (HasDenseHalfRows(parts, slot))
      return ht_.HalfRows(ctx, parts, slot);
    return Stages::DenseHalfRows(ctx, parts, slot);
  }

  // I4R128 layers leave the epilogue to the combine when their prompt down
  // writes rotated f16 slot rows (rocm::I4rRotatedSlots).
  bool MoeDefersEpilogue(const StageContext& ctx) override {
    const Tensor gate = ctx.layer.tensor(TensorId::kFfnGateExps);
    if (State(gate) == nullptr)
      return ctx.defaults.MoeDefersEpilogue(ctx);
    return rocm::I4rRotatedSlots(ctx.n_tokens, State(gate)->used, gate.cols());
  }

  bool MoeFfn(const StageContext& ctx, const MoeRouting& routing,
              const float* x, float* out) override {
    const Tensor gate = ctx.layer.tensor(TensorId::kFfnGateExps);
    if (State(gate) == nullptr)
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    const Tensor up = ctx.layer.tensor(TensorId::kFfnUpExps);
    const Tensor down = ctx.layer.tensor(TensorId::kFfnDownExps);
    if (!ctx.defaults.SharedExpert(ctx, routing, x, routing.overlap))
      return false;
    const auto half = [](const void* p) {
      return static_cast<const __half*>(p);
    };
    // Prompt passes on the f16 route write rotated slot rows and leave the
    // epilogue to the combine; the mixer may then leave only F16 rows of x.
    const bool rotated =
        rocm::I4rRotatedSlots(ctx.n_tokens, routing.used, gate.cols());
    const rocm::I4rExpertArgs a{
        .gate = static_cast<const std::uint8_t*>(gate.data()),
        .up = static_cast<const std::uint8_t*>(up.data()),
        .down = static_cast<const std::uint8_t*>(down.data()),
        .n_experts = gate.experts(),
        .su_experts = half(State(gate)->in),
        .sv_gate = half(State(gate)->out),
        .sv_up = half(State(up)->out),
        .su_down = half(State(down)->in),
        .sv_down = half(State(down)->out),
        .x = x,
        .ids = routing.ids,
        .weights = routing.weights,
        .shared_out = routing.scratch.shared_out,
        .shared_gate = routing.router + routing.num_experts,
        .shared_gate_stride = routing.router_stride,
        .gate_part = routing.scratch.gate,
        .up_part = routing.scratch.up,
        .down_part = routing.scratch.down,
        .up_counters = counters_,
        .down_counters = counters_ + up_counters_,
        .out = out,
        .hidden = gate.cols(),
        .ff = gate.rows(),
        .used = routing.used,
        .n_tokens = ctx.n_tokens,
        .group_offsets = Words<std::int32_t>(0),
        .group_cursor = Words<std::int32_t>(1),
        .group_slots = Words<std::int32_t>(2),
        .group_items = Words<int2>(3),
        .group_n_items = Words<std::int32_t>(4),
        .xr = Words<__half>(5),
        .rotated_slots = rotated,
        .x_half = rotated ? static_cast<const __half*>(
                                ctx.defaults.HalfRows(ctx, x, gate.cols()))
                          : nullptr};
    if (rocm::I4rGateUp(a, ctx.stream) && ctx.defaults.JoinSide(ctx) &&
        rocm::I4rDown(a, ctx.stream)) {
      // Rotated f16 slot rows take the default epilogue, which the following
      // combine runs in its own pass.
      if (a.rotated_slots)
        ctx.defaults.MoeEpilogue(ctx, routing, out, true);
      return true;
    }
    if (ctx.error != nullptr && ctx.error->empty())
      *ctx.error = "I4R128 expert launch failed";
    return false;
  }

private:
  template<typename T>
  T* Words(std::size_t i) const {
    return reinterpret_cast<T*>(counters_ + offsets_[i]);
  }

  // The storage type of a dense projection's format_state (kI32: none).
  static core::GgmlType Format(const Tensor& t) {
    const auto* d = static_cast<const EncodedDense*>(t.format_state());
    return d != nullptr ? d->type : core::GgmlType::kI32;
  }

  // mutable: Stages::ScratchBytes is const, and it fixes the layout.
  mutable HtProjections ht_;
  mutable Q6g64Projections q6_;
  mutable std::size_t ht_offset_{0};
  mutable std::size_t q6_offset_{0};
  mutable std::size_t up_counters_{0};
  mutable std::vector<std::size_t> offsets_;
  unsigned* counters_{nullptr};
};

}  // namespace

bool TagI4rLayer(const Config& c, models::qwen4exp::LayerWeights& l,
                 std::deque<I4rExperts>& states, std::string* error) {
  const auto& r = l.rotation;
  if (!r.rotated)
    return true;
  if (!rocm::I4rExpertsSupported(c.hidden_size, c.expert_ff)) {
    *error = "no I4R128 expert kernels for hidden " +
             std::to_string(c.hidden_size) + ", expert width " +
             std::to_string(c.expert_ff);
    return false;
  }
  const std::uint32_t used = c.num_experts_used;
  l.ffn_gate_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_gate, used);
  l.ffn_up_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_up, used);
  l.ffn_down_exps.format_state =
      &states.emplace_back(r.su_down, r.sv_down, used);
  return true;
}

bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error) {
  for (auto& l : weights.layers) {
    if (!TagI4rLayer(weights.config, l, states, error))
      return false;
  }
  return true;
}

Tensor UploadI4rExperts(const TensorRef& t, UploadContext& upload) {
  auto& s = *static_cast<I4rExperts*>(const_cast<void*>(t.format_state));
  const std::size_t blocks = t.experts * t.rows * (t.cols / 128);
  void* data = nullptr;
  void* in = nullptr;
  void* out = nullptr;
  if (!upload.Allocate(&data, blocks * 66) ||
      !upload.Allocate(&in, s.in_signs.cols * 2) ||
      !upload.Allocate(&out, s.out_signs.cols * 2)) {
    upload.Fail("I4R128 expert allocation failed");
    return {};
  }
  if (upload.Measuring())
    return {};
  // Codes and scales are separated on the device, from a staged copy.
  void* staged = nullptr;
  const bool ok =
      hipMalloc(&staged, blocks * 66) == hipSuccess &&
      upload.CopyFromRegion(s.in_signs.shard, s.in_signs.file_offset,
                            s.in_signs.cols * 2, in) &&
      upload.CopyFromRegion(s.out_signs.shard, s.out_signs.file_offset,
                            s.out_signs.cols * 2, out) &&
      upload.CopyFromRegion(t.shard, t.file_offset, blocks * 66, staged) &&
      upload.Finish() && rocm::I4rRepack(staged, data, blocks, nullptr) &&
      hipDeviceSynchronize() == hipSuccess;
  (void)hipFree(staged);
  if (!ok) {
    upload.Fail("I4R128 expert upload failed");
    return {};
  }
  s.in = in;
  s.out = out;
  return Tensor(data, t.type, t.cols, t.rows, t.experts, &s);
}

std::unique_ptr<Stages> CreateI4rStages() {
  return std::make_unique<DefaultWithI4r>();
}

}  // namespace gufo::ext::qwen::qwen4exp
