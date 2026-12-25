#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <filesystem>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/ht_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/i4r_streaming.hpp"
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
  explicit DefaultWithI4r(bool streamed) : streamed_(streamed) {}

  [[nodiscard]] std::uint32_t Hooks() const override {
    return kDefaultRecurrentState | (streamed_ ? kNoDecodeGraphs : 0U);
  }

  // The I4R128 region, then the HT4 projections' (16-byte aligned).
  std::size_t ScratchBytes(const Limits& limits) const override {
    const std::size_t i4r = (I4rScratchBytes(limits) + 15) / 16 * 16;
    ht_offset_ = i4r;
    return i4r + ht_.ScratchBytes(limits);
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
    if (counters_ != nullptr)
      ht_.Attach(static_cast<std::uint8_t*>(attachment.scratch) + ht_offset_);
    if (counters_ == nullptr ||
        (hipMemsetAsync(counters_, 0, attachment.scratch_bytes,
                        attachment.stream) == hipSuccess &&
         hipStreamSynchronize(attachment.stream) == hipSuccess))
      return true;
    *error = "I4R128 arrival counters could not be cleared";
    return false;
  }

  // Dense projections with a format_state are HT4 (ht_stages.hpp).
  bool Linear(const StageContext& ctx, const Tensor& w, const LinearInput& in,
              float* out) override {
    const LinearJob job{w, out};
    return ht_.Run(ctx, {&job, 1}, in);
  }

  bool LinearGroup(const StageContext& ctx, std::span<const LinearJob> jobs,
                   const LinearInput& in) override {
    bool all = true;
    for (const LinearJob& job : jobs)
      all = all && job.w.format_state() != nullptr;
    if (all)
      return ht_.Run(ctx, jobs, in);
    for (const LinearJob& job : jobs) {
      if (!(job.w.format_state() != nullptr
                ? ht_.Run(ctx, {&job, 1}, in)
                : ctx.defaults.Linear(ctx, job.w, in, job.out)))
        return false;
    }
    return true;
  }

  // HT4 projections of wide prompt passes: their Q8_0 rows for the
  // executor's Q8_0 routes.
  bool HasDenseQ8Rows(std::span<const Tensor> parts,
                      DenseSlot slot) const override {
    for (const Tensor& t : parts) {
      if (Format(t) != core::GgmlType::kHT4)
        return false;
    }
    return ht_.HasQ8Rows(parts, slot);
  }

  const void* DenseQ8Rows(const StageContext& ctx,
                          std::span<const Tensor> parts,
                          DenseSlot slot) override {
    if (HasDenseQ8Rows(parts, slot))
      return ht_.Q8Rows(ctx, parts, slot);
    return Stages::DenseQ8Rows(ctx, parts, slot);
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
    const auto half = [](const void* p) {
      return static_cast<const __half*>(p);
    };
    // Prompt passes on the f16 route write rotated slot rows and leave the
    // epilogue to the combine; the mixer may then leave only F16 rows of x.
    // The shared expert may read the same F16 rows from its own stream, so
    // they are ready before it starts.
    const bool rotated =
        rocm::I4rRotatedSlots(ctx.n_tokens, routing.used, gate.cols());
    std::size_t x_half_stride = 0;
    const __half* x_half =
        rotated
            ? half(ctx.defaults.HalfRows(ctx, x, gate.cols(), &x_half_stride))
            : nullptr;
    if (!ctx.defaults.SharedExpert(ctx, routing, x, routing.overlap))
      return false;
    // Streamed experts: the store makes this layer's routed experts readable
    // and names each one's slab.
    std::array<const std::uint8_t* const*, 3> tables{};
    if (State(gate)->stream != nullptr &&
        !State(gate)->stream->Prepare(
            ctx.layer.index(), routing.ids, ctx.n_tokens, ctx.stream, &tables,
            routing.router, routing.router_stride, ctx.tokens, ctx.phase)) {
      if (ctx.error != nullptr && ctx.error->empty())
        *ctx.error = "streamed expert preparation failed";
      return false;
    }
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
        .x_half = x_half,
        .x_half_stride = x_half_stride,
        .gate_table = tables[0],
        .up_table = tables[1],
        .down_table = tables[2],
        .gate_type = State(gate)->type,
        .down_type = State(down)->type};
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

  // mutable: Stages::ScratchBytes is const, and it fixes the layout.
  static core::GgmlType Format(const Tensor& t) {
    const auto* d = static_cast<const EncodedDense*>(t.format_state());
    return d != nullptr ? d->type : core::GgmlType::kI32;
  }

  const bool streamed_;
  mutable HtProjections ht_;
  mutable std::size_t ht_offset_{0};
  mutable std::size_t up_counters_{0};
  mutable std::vector<std::size_t> offsets_;
  unsigned* counters_{nullptr};
};

/// Tags and uploads I4R128 experts in front of another source.
class I4rWeightSource final : public WeightSource {
public:
  explicit I4rWeightSource(std::unique_ptr<WeightSource> inner)
      : inner_(std::move(inner)) {}

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    return inner_->Probe(model_path);
  }
  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    return inner_->Open(model_path, mtp_path, error);
  }
  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    if (!inner_->BindTrunk(weights, error) ||
        !TagI4rExperts(*weights, i4r_, error))
      return false;
    trunk_states_ = i4r_.size();  // BindMtp tags the draft block after these
    return true;
  }
  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    return inner_->BindMtp(trunk, mtp, error) &&
           TagI4rLayer(mtp->config, mtp->block, i4r_, error);
  }
  std::unique_ptr<::gufo::tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    return inner_->Tokenizer(config, error);
  }
  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    return inner_->Ngram(weights, error);
  }
  [[nodiscard]] std::span<const ::gufo::core::GgufMappedRegion> Regions(
      bool mtp) const override {
    return inner_->Regions(mtp);
  }
  void UploadDone(bool measuring) override { inner_->UploadDone(measuring); }
  Tensor Upload(const TensorRef& tensor, const UploadHint& hint,
                UploadContext& upload) override {
    if (::gufo::models::qwen4exp::HtBitsOf(tensor) != 0)
      return UploadHtDense(tensor, upload);
    for (const I4rExperts& s : i4r_) {
      if (tensor.format_state == &s)
        return UploadI4rExperts(tensor, upload);
    }
    return inner_->Upload(tensor, hint, upload);
  }
  bool DraftHead(const Tensor& output, Tensor* head,
                 std::string* error) override {
    return inner_->DraftHead(output, head, error);
  }
  [[nodiscard]] std::string Identity() const override {
    return inner_->Identity();
  }
  [[nodiscard]] std::string DraftIdentity() const override {
    return inner_->DraftIdentity();
  }
  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& model_path) const override {
    return inner_->NativeContextLength(model_path);
  }
  [[nodiscard]] std::string MtpPath(
      const std::string& model_path,
      const std::string& requested) const override {
    return inner_->MtpPath(model_path, requested);
  }
  [[nodiscard]] std::string ModelName() const override {
    return inner_->ModelName();
  }
  [[nodiscard]] std::string VisionPath(
      const std::string& model_path) const override {
    return inner_->VisionPath(model_path);
  }
  [[nodiscard]] std::uint32_t PreferredPrefillChunk() const override {
    return inner_->PreferredPrefillChunk();
  }

  /// StreamI4rExperts's half: marks the trunk's experts streamed.
  void Stream() {
    for (std::size_t i = 0; i < trunk_states_; ++i)
      i4r_[i].streamed = true;
  }
  /// StartI4rStreaming's half: the stream, given to every streamed state.
  bool Start(const ModelWeights& weights, std::uint64_t cache_limit_bytes,
             double draft_recency, std::string* error) {
    stream_ = I4rExpertStream::Create(weights, Regions(false),
                                      cache_limit_bytes, draft_recency, error);
    if (!stream_)
      return false;
    for (I4rExperts& s : i4r_) {
      if (s.streamed)
        s.stream = stream_.get();
    }
    return true;
  }
  [[nodiscard]] ::gufo::expert_stream::Store* Store() const {
    return stream_ ? &stream_->store() : nullptr;
  }

private:
  std::unique_ptr<WeightSource> inner_;
  std::size_t trunk_states_{0};
  std::deque<I4rExperts> i4r_;
  std::unique_ptr<I4rExpertStream> stream_;
};

}  // namespace

bool TagI4rLayer(const Config& c, models::qwen4exp::LayerWeights& l,
                 std::deque<I4rExperts>& states, std::string* error) {
  const auto& r = l.rotation;
  const std::uint32_t used = c.num_experts_used;
  const auto supported = [&](std::uint32_t type) {
    return rocm::ExpertsSupported(type, c.hidden_size, c.expert_ff);
  };
  const auto stored = [](const TensorRef& t) {
    return t.converted->format->id;
  };
  if (r.stored && supported(stored(l.ffn_gate_exps)) &&
      supported(stored(l.ffn_down_exps))) {
    const auto tag = [&](TensorRef& t, const TensorRef& in,
                         const TensorRef& out) {
      t.format_state = &states.emplace_back(in, out, used, stored(t));
    };
    tag(l.ffn_gate_exps, r.su_experts, r.sv_gate);
    tag(l.ffn_up_exps, r.su_experts, r.sv_up);
    tag(l.ffn_down_exps, r.su_down, r.sv_down);
    return true;
  }
  if (!r.rotated)
    return true;
  if (!supported(::gufo::quant::kI4r7s)) {
    *error = "no I4R128 expert kernels for hidden " +
             std::to_string(c.hidden_size) + ", expert width " +
             std::to_string(c.expert_ff);
    return false;
  }
  l.ffn_gate_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_gate, used);
  l.ffn_up_exps.format_state =
      &states.emplace_back(r.su_experts, r.sv_up, used);
  l.ffn_down_exps.format_state =
      &states.emplace_back(r.su_down, r.sv_down, used);
  return true;
}

std::unique_ptr<WeightSource> WithI4rExperts(
    std::unique_ptr<WeightSource> inner) {
  return std::make_unique<I4rWeightSource>(std::move(inner));
}

ExpertSlabs ExpertSlabsOf(const TensorRef& t) {
  if (t.type == ::gufo::core::GgmlType::kI4R7S)
    return {t.shard, t.file_offset, t.SizeBytes()};
  if (t.converted && t.format_state != nullptr)
    return {t.converted->region, t.converted->offset, t.converted->data.size()};
  return {};
}

bool I4rExpertsStreamable(const ModelWeights& weights) {
  if (weights.layers.empty())
    return false;
  for (const auto& l : weights.layers) {
    for (const TensorRef* t :
         {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
      if (ExpertSlabsOf(*t).bytes == 0)
        return false;
    }
  }
  return true;
}

bool I4rExpertsNeedStreaming(const WeightSource& source,
                             const ModelWeights& weights, bool mtp,
                             const std::string& dflash_path,
                             std::uint64_t headroom_bytes) {
  if (!I4rExpertsStreamable(weights))
    return false;
  std::uint64_t files = 0;
  const auto trunk = source.Regions(false);
  for (const auto& r : trunk)
    files += r.size;
  if (mtp) {
    const auto draft = source.Regions(true);
    if (draft.data() != trunk.data())
      for (const auto& r : draft)
        files += r.size;
  }
  if (!dflash_path.empty()) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(dflash_path, ec);
    files += ec ? 0 : bytes;
  }
  const std::uint64_t needed = files + headroom_bytes;
  const std::uint64_t available = HostAvailableBytes();
  if (available == 0 || needed <= available)
    return false;
  ::gufo::server::Logger::Info(
      "loader", "event=stream_experts needed_bytes=" + std::to_string(needed) +
                    " weight_bytes=" + std::to_string(files) +
                    " headroom_bytes=" + std::to_string(headroom_bytes) +
                    " available_bytes=" + std::to_string(available) +
                    ": the model does not fit; streaming routed experts");
  return true;
}

bool StreamI4rExperts(WeightSource& source, std::string* error) {
  auto* i4r = dynamic_cast<I4rWeightSource*>(&source);
  if (i4r == nullptr) {
    if (error != nullptr)
      *error = "streamed experts need the I4R weight source";
    return false;
  }
  i4r->Stream();
  return true;
}

bool StartI4rStreaming(WeightSource& source, const ModelWeights& weights,
                       std::uint64_t cache_limit_bytes, double draft_recency,
                       std::string* error) {
  auto* i4r = dynamic_cast<I4rWeightSource*>(&source);
  if (i4r == nullptr) {
    if (error != nullptr)
      *error = "streamed experts need the I4R weight source";
    return false;
  }
  return i4r->Start(weights, cache_limit_bytes, draft_recency, error);
}

::gufo::expert_stream::Store* I4rExpertStore(const WeightSource& source) {
  const auto* i4r = dynamic_cast<const I4rWeightSource*>(&source);
  return i4r ? i4r->Store() : nullptr;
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
  const ExpertSlabs slabs = ExpertSlabsOf(t);
  const std::size_t bytes = slabs.bytes != 0 ? slabs.bytes : blocks * 66;
  const bool rotated = !s.in_signs.empty();
  void* data = nullptr;
  void* in = nullptr;
  void* out = nullptr;
  if (s.streamed && slabs.bytes == 0) {
    upload.Fail("streamed experts must be I4R7S (tools/i4r128/to_i4r7s.py)");
    return {};
  }
  // Streamed experts stay in their files: only the sign vectors upload.
  if (!(s.streamed || upload.Allocate(&data, bytes)) ||
      (rotated && (!upload.Allocate(&in, s.in_signs.cols * 2) ||
                   !upload.Allocate(&out, s.out_signs.cols * 2)))) {
    upload.Fail("I4R128 expert allocation failed");
    return {};
  }
  if (upload.Measuring())
    return {};
  const bool signs =
      !rotated ||
      (upload.CopyFromRegion(s.in_signs.shard, s.in_signs.file_offset,
                             s.in_signs.cols * 2, in) &&
       upload.CopyFromRegion(s.out_signs.shard, s.out_signs.file_offset,
                             s.out_signs.cols * 2, out));
  bool ok = false;
  if (s.streamed) {
    ok = signs;
  } else if (slabs.bytes != 0) {
    // Already per-expert slabs: copied as they are.
    ok = signs &&
         upload.CopyFromRegion(slabs.shard, slabs.file_offset, bytes, data);
  } else {
    // I4R128: blocks become per-expert slabs on the device, from a staged
    // copy.
    void* staged = nullptr;
    ok = signs && hipMalloc(&staged, blocks * 66) == hipSuccess &&
         upload.CopyFromRegion(t.shard, t.file_offset, blocks * 66, staged) &&
         upload.Finish() &&
         rocm::I4rRepack(staged, data, blocks, t.rows * (t.cols / 128),
                         nullptr) &&
         hipDeviceSynchronize() == hipSuccess;
    (void)hipFree(staged);
  }
  if (!ok) {
    upload.Fail("I4R128 expert upload failed");
    return {};
  }
  s.in = in;
  s.out = out;
  return Tensor(data, t.type, t.cols, t.rows, t.experts, &s);
}

std::unique_ptr<Stages> CreateI4rStages(bool streamed_experts) {
  return std::make_unique<DefaultWithI4r>(streamed_experts);
}

}  // namespace gufo::ext::qwen::qwen4exp
