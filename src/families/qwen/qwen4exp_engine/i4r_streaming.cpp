#include "src/families/qwen/qwen4exp_engine/i4r_streaming.hpp"

#include <utility>

namespace gufo::ext::qwen::qwen4exp {

namespace es = ::gufo::expert_stream;
using ::gufo::models::qwen4exp::Config;
using ::gufo::models::qwen4exp::ModelWeights;
using ::gufo::models::qwen4exp::TensorRef;
using ::gufo::core::GgmlType;

std::unique_ptr<I4rExpertStream> I4rExpertStream::Create(
    const ModelWeights& weights,
    std::span<const ::gufo::core::GgufMappedRegion> regions,
    std::string* error) {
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
      if (t->type != GgmlType::kI4R7S)
        return fail("layer " + std::to_string(il) +
                    " experts are not I4R7S; convert the model with "
                    "tools/i4r128/to_i4r7s.py");
      // Store::Create refuses an invalid file handle.
      if (t->shard >= regions.size())
        return fail("layer " + std::to_string(il) +
                    " experts are not in a mapped file");
      // One expert's slab: its rows' codes, then their scales.
      es::Piece piece;
      if (!es::FindPiece(shards.data(), static_cast<std::uint32_t>(shards.size()),
                         shard_offsets[t->shard] + t->file_offset,
                         t->SizeBytes(), static_cast<std::uint32_t>(t->experts),
                         &piece))
        return fail("layer " + std::to_string(il) +
                    " experts do not split into whole experts in one file");
      pieces.push_back(piece);
    }
    layout.layers.push_back(std::move(pieces));
  }
  es::Policy policy;
  policy.log_tag = "qwen4exp experts";
  auto s = std::unique_ptr<I4rExpertStream>(new I4rExpertStream());
  s->store_ = es::Store::Create(layout, policy);
  if (!s->store_)
    return fail("the expert store could not be created");
  return s;
}

I4rExpertStream::~I4rExpertStream() {
  if (store_)
    store_->Log();
}

bool I4rExpertStream::Fit(std::uint64_t cache_bytes) {
  return store_->Fit(cache_bytes);
}

bool I4rExpertStream::Prepare(
    std::uint32_t layer, const std::int32_t* ids, std::uint32_t n_tokens,
    Phase phase, hipStream_t stream,
    std::array<const std::uint8_t* const*, 3>* tables) {
  store_->SetPhase(phase == Phase::kPrompt ? es::Phase::kPrompt
                                           : es::Phase::kGenerated);
  const void* t[3] = {};
  if (!store_->Prepare(layer, ids, n_tokens, t, nullptr, nullptr, nullptr,
                       stream))
    return false;
  for (int p = 0; p < 3; ++p)
    (*tables)[p] = static_cast<const std::uint8_t* const*>(t[p]);
  return true;
}

}  // namespace gufo::ext::qwen::qwen4exp
