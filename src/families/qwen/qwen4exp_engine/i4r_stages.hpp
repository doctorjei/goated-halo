#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_

#include <cstdint>
#include <deque>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/quant/format_ids.hpp"

namespace gufo::ext::qwen::qwen4exp {

/// The format_state of an I4R128 expert tensor: its input and output sign
/// vectors, on the device once uploaded.
class I4rExpertStream;

struct I4rExperts {
  TensorRef in_signs;  ///< Both empty for a format stored unrotated.
  TensorRef out_signs;
  std::uint32_t used{0};
  /// The GGUF type the kernels read; I4R128 is repacked to I4R7S.
  std::uint32_t type{::gufo::quant::kI4r7s};
  const void* in{nullptr};   ///< device f16 [cols]
  const void* out{nullptr};  ///< device f16 [rows]
  /// A trunk layer's experts read from their files through `stream` (set by
  /// StartI4rStreaming) rather than uploaded.
  bool streamed{false};
  I4rExpertStream* stream{nullptr};
};

/// Gives the I4R128 expert tensors of layer `l` (a trunk layer or the MTP
/// draft block, of config `c`) a format_state kept in `states`, which must
/// outlive them; fails for a geometry the kernels are not built for.
bool TagI4rLayer(const Config& c, ::gufo::models::qwen4exp::LayerWeights& l,
                 std::deque<I4rExperts>& states, std::string* error);
/// TagI4rLayer for every trunk layer of `weights`.
bool TagI4rExperts(ModelWeights& weights, std::deque<I4rExperts>& states,
                   std::string* error);
/// Uploads a tensor TagI4rExperts tagged, in the layout the kernels read.
Tensor UploadI4rExperts(const TensorRef& tensor, UploadContext& upload);
/// `inner` with its I4R128 expert tensors tagged on BindTrunk and uploaded by
/// UploadI4rExperts; everything else is forwarded.
std::unique_ptr<WeightSource> WithI4rExperts(
    std::unique_ptr<WeightSource> inner);
/// The file bytes of expert tensor `t` when they are one slab per expert, as
/// the kernels read them (I4R7S, or Goat run as stored); else bytes is 0.
struct ExpertSlabs {
  std::uint32_t shard{0};
  std::uint64_t file_offset{0};
  std::size_t bytes{0};
};
[[nodiscard]] ExpertSlabs ExpertSlabsOf(const TensorRef& t);
/// Whether every trunk layer's routed experts are slabs, which can stream.
bool I4rExpertsStreamable(const ModelWeights& weights);
/// Whether the trunk's experts must stream for the model to fit: they are
/// I4R7S, and the model's files (the separate MTP file with `mtp`, the
/// DFlash2 file at `dflash_path`) plus `headroom_bytes` exceed the memory
/// available (HostAvailableBytes). Logs the choice when it streams.
bool I4rExpertsNeedStreaming(const WeightSource& source,
                             const ModelWeights& weights, bool mtp,
                             const std::string& dflash_path,
                             std::uint64_t headroom_bytes);
/// Between BindTrunk and the upload of a source WithI4rExperts made: the
/// trunk's experts are not uploaded; StartI4rStreaming serves them. False
/// (with a message) for another source.
bool StreamI4rExperts(WeightSource& source, std::string* error);
/// After that upload: creates the trunk's expert stream, its cache bounded
/// by `cache_limit_bytes` (0: by the host's grant alone) and with
/// `draft_recency` (expert_stream::Policy). Nothing is cached until the host
/// sizes the cache (I4rExpertStore, expert_stream::Store::Fit). False (with
/// a message) when the experts can't stream.
bool StartI4rStreaming(WeightSource& source, const ModelWeights& weights,
                       std::uint64_t cache_limit_bytes, double draft_recency,
                       std::string* error);
/// The store StartI4rStreaming created for `source`, or null.
::gufo::expert_stream::Store* I4rExpertStore(const WeightSource& source);
/// The GGUF stages, which also run the MoE FFN of I4R128 expert layers.
/// `streamed_experts`: some layers stream, so decode passes run without
/// HIP graphs (the store routes on the host per layer).
std::unique_ptr<Stages> CreateI4rStages(bool streamed_experts = false);

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_I4R_STAGES_HPP_
