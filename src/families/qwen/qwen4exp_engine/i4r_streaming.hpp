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

/// The trunk's routed experts (Goat slabs), streamed from their files into a
/// bounded device cache (expert_stream::Store) with the store's eviction rule.
/// The MTP block's experts stay resident.
class I4rExpertStream {
public:
  /// Null (with a message) unless every trunk layer's gate, up and down
  /// experts are slabs in a mapped file of `regions`. `cache_limit_bytes`
  /// and `draft_recency`: expert_stream::Policy's (0 is unbounded, off).
  /// Nothing is cached until the host sizes the cache (Store::Fit).
  static std::unique_ptr<I4rExpertStream> Create(
      const ::gufo::models::qwen4exp::ModelWeights& weights,
      std::span<const ::gufo::core::GgufMappedRegion> regions,
      std::uint64_t cache_limit_bytes, double draft_recency,
      std::string* error);

  /// Makes layer `layer`'s routed experts readable for `n_tokens` rows of
  /// device `ids` ([n_tokens][used]); `tables` takes the gate, up and down
  /// device tables of every expert's slab, valid until the next call. Work
  /// queued on `stream` afterwards sees them.
  /// `router` (device [n_tokens][router_stride] logits, experts first):
  /// passes of at most kRankedRows rows also hand the store each row's
  /// router ranks top_k+1 .. 2 top_k (route_width = 2 top_k), which only
  /// refresh those experts' eviction ages. `tokens` (the rows' host token
  /// ids, or empty) and `phase` feed the store's draft recency.
  bool Prepare(std::uint32_t layer, const std::int32_t* ids,
               std::uint32_t n_tokens, hipStream_t stream,
               std::array<const std::uint8_t* const*, 3>* tables,
               const float* router = nullptr, std::uint32_t router_stride = 0,
               std::span<const std::int32_t> tokens = {},
               Phase phase = Phase::kPrompt);

  [[nodiscard]] ::gufo::expert_stream::Store& store() { return *store_; }

  /// Logs the store's totals (Store::Log): route hits, reads, skipped picks,
  /// and how many reads were direct or buffered.
  ~I4rExpertStream();

private:
  /// Policy::recent_rows: wider passes ignore ranks past top_k.
  static constexpr std::uint32_t kRankedRows = 16;
  std::unique_ptr<::gufo::expert_stream::Store> store_;
  std::uint32_t experts_ = 0;
  std::uint32_t top_k_ = 0;
  /// Device [kRankedRows][2 top_k] ranked routes and [kRankedRows][top_k]
  /// near misses.
  std::int32_t* ranked_ = nullptr;
  std::int32_t* near_ = nullptr;
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_I4R_STREAMING_HPP_
