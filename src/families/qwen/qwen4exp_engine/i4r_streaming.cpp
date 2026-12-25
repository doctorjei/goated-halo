#include "src/families/qwen/qwen4exp_engine/i4r_streaming.hpp"

#include <utility>

#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

namespace gufo::ext::qwen::qwen4exp {

namespace es = ::gufo::expert_stream;
namespace rocm = ::gufo::models::qwen4exp::rocm;
using ::gufo::models::qwen4exp::Config;
using ::gufo::models::qwen4exp::ModelWeights;
using ::gufo::models::qwen4exp::TensorRef;

std::unique_ptr<I4rExpertStream> I4rExpertStream::Create(
    const ModelWeights& weights,
    std::span<const ::gufo::core::GgufMappedRegion> regions,
    std::uint64_t cache_limit_bytes, double draft_recency, std::string* error) {
  const auto fail = [&](std::string why) {
    if (error != nullptr)
      *error = "streamed experts: " + std::move(why);
    return nullptr;
  };
  const Config& c = weights.config;
  es::Layout layout;
  layout.experts = c.num_experts;
  layout.top_k = c.num_experts_used;
  layout.pieces = 3;
  layout.max_batch_tokens = 64;
  // The model's files in one absolute offset space, for es::FindPiece.
  std::vector<es::Shard> shards;
  std::vector<std::uint64_t> shard_offsets;
  std::uint64_t next_offset = 0;
  for (const auto& region : regions) {
    shards.push_back({region.file_descriptor, next_offset, region.size});
    shard_offsets.push_back(next_offset);
    next_offset += region.size;
  }
  for (std::size_t il = 0; il < weights.layers.size(); ++il) {
    const auto& l = weights.layers[il];
    std::vector<es::Piece> pieces;
    for (const TensorRef* t :
         {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
      const ExpertSlabs slabs = ExpertSlabsOf(*t);
      if (slabs.bytes == 0)
        return fail("layer " + std::to_string(il) +
                    " experts are not I4R7S; convert the model with "
                    "tools/i4r128/to_i4r7s.py");
      // Store::Create refuses an invalid file handle.
      if (slabs.shard >= regions.size())
        return fail("layer " + std::to_string(il) +
                    " experts are not in a mapped file");
      // One expert's slab: its rows' codes, then their scales.
      es::Piece piece;
      if (!es::FindPiece(
              shards.data(), static_cast<std::uint32_t>(shards.size()),
              shard_offsets[slabs.shard] + slabs.file_offset, slabs.bytes,
              static_cast<std::uint32_t>(t->experts), &piece))
        return fail("layer " + std::to_string(il) +
                    " experts do not split into whole experts in one file");
      pieces.push_back(piece);
    }
    layout.layers.push_back(std::move(pieces));
  }
  es::Policy policy;
  policy.log_tag = "qwen4exp experts";
  policy.cache_limit_bytes = cache_limit_bytes;
  policy.draft_recency = draft_recency;
  auto s = std::unique_ptr<I4rExpertStream>(new I4rExpertStream());
  s->store_ = es::Store::Create(layout, policy);
  if (!s->store_)
    return fail("the expert store could not be created");
  s->experts_ = c.num_experts;
  s->top_k_ = c.num_experts_used;
  const std::size_t row = std::size_t{2} * s->top_k_ * sizeof(std::int32_t);
  if (hipMalloc(reinterpret_cast<void**>(&s->ranked_), kRankedRows * row) !=
          hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&s->near_), kRankedRows * row / 2) !=
          hipSuccess)
    return fail("no device memory for ranked routes");
  return s;
}

I4rExpertStream::~I4rExpertStream() {
  if (store_)
    store_->Log();
  if (ranked_)
    (void)hipFree(ranked_);
  if (near_)
    (void)hipFree(near_);
}

bool I4rExpertStream::Prepare(std::uint32_t layer, const std::int32_t* ids,
                              std::uint32_t n_tokens, hipStream_t stream,
                              std::array<const std::uint8_t* const*, 3>* tables,
                              const float* router, std::uint32_t router_stride,
                              std::span<const std::int32_t> tokens,
                              Phase phase) {
  if (tokens.size() == n_tokens)
    store_->SetRowTokens(tokens.data(), n_tokens, phase != Phase::kPrompt);
  const std::int32_t* routes = ids;
  std::uint32_t route_width = 0;
  // Decode-sized passes: each row's routed ids, then its router ranks
  // top_k+1 .. 2 top_k, best first (-1 for none), for eviction recency.
  if (n_tokens <= kRankedRows && router != nullptr &&
      router_stride >= experts_) {
    const std::size_t id = sizeof(std::int32_t);
    if (!rocm::RouterNearMisses(router, router_stride, n_tokens, experts_,
                                top_k_, top_k_, near_, stream) ||
        hipMemcpy2DAsync(ranked_, 2 * top_k_ * id, ids, top_k_ * id,
                         top_k_ * id, n_tokens, hipMemcpyDeviceToDevice,
                         stream) != hipSuccess ||
        hipMemcpy2DAsync(ranked_ + top_k_, 2 * top_k_ * id, near_, top_k_ * id,
                         top_k_ * id, n_tokens, hipMemcpyDeviceToDevice,
                         stream) != hipSuccess)
      return false;
    routes = ranked_;
    route_width = 2 * top_k_;
  }
  const void* t[3] = {};
  if (!store_->Prepare(layer, routes, n_tokens, t, nullptr, nullptr, nullptr,
                       stream, route_width))
    return false;
  for (int p = 0; p < 3; ++p)
    (*tables)[p] = static_cast<const std::uint8_t* const*>(t[p]);
  return true;
}

}  // namespace gufo::ext::qwen::qwen4exp
