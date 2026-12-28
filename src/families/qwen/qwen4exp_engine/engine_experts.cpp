// Streamed experts: the store whose cache the host sizes (Model::ExpertStore,
// Model::FitExpertCache), the stages encoded weights need, and DFlash2's
// model costs (Model::SetUpExperts, Model::StartExperts).

#include <gufo/ext/experimental/expert_stream.hpp>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

namespace gufo::models::qwen4exp {

std::unique_ptr<ext::qwen::qwen4exp::WeightSource> Model::DefaultWeightSource()
    const {
  return ext::qwen::qwen4exp::WithI4rExperts(
      ext::qwen::qwen4exp::CreateGgufWeightSource(
          std::string(options_.traits->display_name())));
}

bool Model::SetUpExperts(std::string* error_msg) {
  const auto& o = options_;
  streamed_experts_ = (o.stream_experts || o.expert_cache_bytes != 0) ||
                      ext::qwen::qwen4exp::I4rExpertsNeedStreaming(
                          *source_, *weights_, !o.mtp_model_path.empty(),
                          o.dflash_model_path, kExpertCacheHeadroomBytes);
  if (streamed_experts_ &&
      !ext::qwen::qwen4exp::StreamI4rExperts(*source_, error_msg))
    return false;
  // The default stages unless a layer (the MTP draft block too) has stored
  // experts or encoded dense projections are kept in place: the executor keeps
  // its deferred rollback only for those.
  if (!stages_) {
    const bool encoded = HasEncodedWeights(*weights_, mtp_weights_.get());
    stages_ = encoded ? ext::qwen::qwen4exp::CreateI4rStages(streamed_experts_)
                      : std::make_unique<ext::qwen::qwen4exp::Stages>();
  }
  return true;
}

bool Model::StartExperts(std::string* error_msg) {
  const auto& o = options_;
  if (streamed_experts_ && !ext::qwen::qwen4exp::StartI4rStreaming(
                               *source_, *weights_, o.expert_cache_bytes,
                               o.expert_draft_recency, error_msg))
    return false;
  d2_model_costs_ = Dflash2ModelCostsOf(*weights_);
  if (!o.dflash_model_path.empty() && !d2_model_costs_.Valid()) {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 costs: the model's weights or configuration give no valid "
          "quantities";
    return false;
  }
  return true;
}

expert_stream::Store* Model::ExpertStore() const noexcept {
  return source_ ? ext::qwen::qwen4exp::I4rExpertStore(*source_) : nullptr;
}

bool Model::FitExpertCache() {
  auto* store = ExpertStore();
  return store == nullptr ||
         expert_stream::FitAvailable(store, store->AvailableBytes(),
                                     kExpertCacheHeadroomBytes);
}

}  // namespace gufo::models::qwen4exp
