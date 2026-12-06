#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

namespace rocm = ::gufo::models::qwen4exp::rocm;

const I4rExperts* State(const Tensor& t) {
  return static_cast<const I4rExperts*>(t.format_state());
}

class DefaultWithI4r final : public Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return kDefaultRecurrentState;
  }

  std::size_t ScratchBytes(const Limits& limits) const override {
    for (const Layer& layer : limits.layers) {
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
      // The fused shared expert (rocm::I4rFusesShared): counters and F32
      // rows for kMaxFusedTokens tokens, then (16-byte aligned) each I4R
      // layer's Q8_0 gate, up and down in I4rRepackQ8's layout.
      std::size_t bytes =
          words * 4 + std::size_t{limits.max_batch} * gate.cols() * 2;
      shared_ff_ = 0;
      shared_layers_.assign(limits.layers.size(), {});
      for (const Layer& l : limits.layers) {
        const Tensor sg = l.tensor(TensorId::kShexpGate);
        const Tensor su = l.tensor(TensorId::kShexpUp);
        const Tensor sd = l.tensor(TensorId::kShexpDown);
        const auto q8 = ::gufo::core::GgmlType::kQ8_0;
        if (State(l.tensor(TensorId::kFfnGateExps)) == nullptr ||
            sg.type() != q8 || su.type() != q8 || sd.type() != q8 ||
            sd.cols() % 128 != 0 || sd.rows() != gate.cols() ||
            sg.rows() != sd.cols() || su.rows() != sd.cols() ||
            sg.cols() != gate.cols() || su.cols() != gate.cols() ||
            (shared_ff_ != 0 && sd.cols() != shared_ff_) ||
            l.index() >= shared_layers_.size())
          continue;
        shared_ff_ = sd.cols();
        const std::size_t matrix = std::size_t{sd.rows()} * sd.cols() / 32 * 34;
        auto& off = shared_layers_[l.index()];
        for (std::size_t& o : off) {
          bytes = (bytes + 15) / 16 * 16;
          o = bytes;
          bytes += matrix;
        }
      }
      if (shared_ff_ != 0) {
        const std::size_t t = rocm::kMaxFusedTokens;
        const auto region = [&](std::size_t* at, std::size_t n) {
          bytes = (bytes + 15) / 16 * 16;
          *at = bytes;
          bytes += n;
        };
        region(&shared_counters_, t * (shared_ff_ / 128) * 4);
        region(&shared_gu_, t * 2 * shared_ff_ * 4);
        region(&shared_in_, t * shared_ff_ * 4);
        region(&shared_part_,
               t * (shared_ff_ / 128) * std::size_t{gate.cols()} * 4);
      }
      return bytes;
    }
    return 0;
  }

  bool Attach(const Attachment& attachment, std::string* error) override {
    counters_ = static_cast<unsigned*>(attachment.scratch);
    if (counters_ == nullptr)
      return true;
    bool ok = hipMemsetAsync(counters_, 0, attachment.scratch_bytes,
                             attachment.stream) == hipSuccess;
    for (const Layer& l : attachment.limits.layers) {
      if (!ok || l.index() >= shared_layers_.size() ||
          shared_layers_[l.index()][0] == 0)
        continue;
      const TensorId ids[3] = {TensorId::kShexpGate, TensorId::kShexpUp,
                               TensorId::kShexpDown};
      for (int i = 0; i < 3 && ok; ++i) {
        const Tensor t = l.tensor(ids[i]);
        ok = rocm::I4rRepackQ8(t.data(), Bytes(shared_layers_[l.index()][i]),
                               std::size_t{t.rows()} * t.cols() / 32,
                               attachment.stream);
      }
    }
    if (ok && hipStreamSynchronize(attachment.stream) == hipSuccess)
      return true;
    *error = "I4R128 scratch could not be prepared";
    return false;
  }

  bool MoeDefersEpilogue(const StageContext& ctx) override {
    return State(ctx.layer.tensor(TensorId::kFfnGateExps)) == nullptr &&
           ctx.defaults.MoeDefersEpilogue(ctx);
  }

  bool MoeFfn(const StageContext& ctx, const MoeRouting& routing,
              const float* x, float* out) override {
    const Tensor gate = ctx.layer.tensor(TensorId::kFfnGateExps);
    if (State(gate) == nullptr)
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    const Tensor up = ctx.layer.tensor(TensorId::kFfnUpExps);
    const Tensor down = ctx.layer.tensor(TensorId::kFfnDownExps);
    const auto half = [](const void* p) {
      return static_cast<const __half*>(p);
    };
    rocm::I4rExpertArgs a{.gate = static_cast<const std::uint8_t*>(gate.data()),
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
                          .xr = Words<__half>(5)};
    // Decode and verify batches run the whole shared expert as extra
    // workgroups of the two launches (GUFO_EXACT=1: the defaults' shared
    // expert on its own).
    const std::uint32_t li = ctx.layer.index();
    if (!rocm::ExactNumerics() && li < shared_layers_.size() &&
        shared_layers_[li][0] != 0) {
      const auto at = [&](std::size_t o) {
        return static_cast<std::uint8_t*>(Bytes(o));
      };
      a.shared_gate_w = at(shared_layers_[li][0]);
      a.shared_up_w = at(shared_layers_[li][1]);
      a.shared_down = at(shared_layers_[li][2]);
      a.shared_gu = reinterpret_cast<float*>(at(shared_gu_));
      a.shared_in = reinterpret_cast<float*>(at(shared_in_));
      a.shared_part = reinterpret_cast<float*>(at(shared_part_));
      a.shared_counters = reinterpret_cast<unsigned*>(at(shared_counters_));
      a.shared_ff = shared_ff_;
      if (!rocm::I4rFusesShared(a))
        a.shared_down = nullptr;
    }
    if (a.shared_down == nullptr &&
        !ctx.defaults.SharedExpert(ctx, routing, x, routing.overlap))
      return false;
    if (rocm::I4rGateUp(a, ctx.stream) && ctx.defaults.JoinSide(ctx) &&
        rocm::I4rDown(a, ctx.stream))
      return true;
    if (ctx.error != nullptr && ctx.error->empty())
      *ctx.error = "I4R128 expert launch failed";
    return false;
  }

private:
  template<typename T>
  T* Words(std::size_t i) const {
    return reinterpret_cast<T*>(counters_ + offsets_[i]);
  }

  void* Bytes(std::size_t offset) const {
    return reinterpret_cast<std::uint8_t*>(counters_) + offset;
  }

  mutable std::size_t up_counters_{0};
  /// Byte offsets in the scratch of the fused shared expert's regions, and
  /// per layer index its repacked gate, up and down (0: not fused).
  mutable std::uint32_t shared_ff_{0};
  mutable std::size_t shared_counters_{0};
  mutable std::size_t shared_gu_{0};
  mutable std::size_t shared_in_{0};
  mutable std::size_t shared_part_{0};
  mutable std::vector<std::array<std::size_t, 3>> shared_layers_;
  mutable std::vector<std::size_t> offsets_;
  unsigned* counters_{nullptr};
};

}  // namespace

bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error) {
  const auto& c = weights.config;
  for (auto& l : weights.layers) {
    const auto& r = l.rotation;
    if (!r.rotated)
      continue;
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
