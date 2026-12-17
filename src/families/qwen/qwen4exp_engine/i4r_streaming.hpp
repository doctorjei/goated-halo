#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_I4R_STREAMING_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_I4R_STREAMING_HPP_

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstdint>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>

#include "src/families/qwen/qwen4exp_engine/primitives.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// The trunk's I4R7S routed experts, streamed from their files into a bounded
/// device cache (expert_stream::Store) with the store's eviction rule. The
/// MTP block's experts stay resident.
class I4rExpertStream {
public:
  /// Null (with a message) unless every trunk layer's gate, up and down
  /// experts are I4R7S in a mapped file of `regions`.
  static std::unique_ptr<I4rExpertStream> Create(
      const ::gufo::models::qwen4exp::ModelWeights& weights,
      std::span<const ::gufo::core::GgufMappedRegion> regions,
      std::string* error);

  /// Sizes the cache to `cache_bytes` and fills it (expert_stream::Store::Fit).
  bool Fit(std::uint64_t cache_bytes);

  /// Makes layer `layer`'s routed experts readable for `n_tokens` rows of
  /// device `ids` ([n_tokens][used]); `tables` takes the gate, up and down
  /// device tables of every expert's slab, valid until the next call. Work
  /// queued on `stream` afterwards sees them.
  bool Prepare(std::uint32_t layer, const std::int32_t* ids,
               std::uint32_t n_tokens, Phase phase, hipStream_t stream,
               std::array<const std::uint8_t* const*, 3>* tables);

  [[nodiscard]] ::gufo::expert_stream::Store& store() { return *store_; }

  /// Logs the store's totals (Store::Log): route hits, reads, skipped picks,
  /// and how many reads were direct or buffered.
  ~I4rExpertStream();

private:
  std::unique_ptr<::gufo::expert_stream::Store> store_;
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_I4R_STREAMING_HPP_
