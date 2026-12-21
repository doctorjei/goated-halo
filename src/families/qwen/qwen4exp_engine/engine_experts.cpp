// Streamed experts: the store whose cache the host sizes (Model::ExpertStore,
// Model::FitExpertCache).

#include <gufo/ext/experimental/expert_stream.hpp>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"

namespace gufo::models::qwen4exp {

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
