#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <optional>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/ht_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/i4r_stages.hpp"
#include "src/families/qwen/qwen4exp_engine/q6g64_stages.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

using ::gufo::models::qwen4exp::EncodedDense;

/// The default source: a GGUF trunk (all its shards) and the optional MTP
/// sidecar, bound from their headers and uploaded from their mappings.
class GgufWeightSource final : public WeightSource {
public:
  explicit GgufWeightSource(std::string fallback_name)
      : fallback_name_(std::move(fallback_name)) {}

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    std::error_code ec;
    return std::filesystem::is_regular_file(model_path, ec);
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    reader_ = core::GgufReader::OpenFile(model_path, error);
    if (!reader_)
      return false;
    if (!mtp_path.empty()) {
      mtp_reader_ = core::GgufReader::OpenFile(mtp_path, error);
      if (!mtp_reader_)
        return false;
    }
    return true;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    auto bound = ModelWeights::Bind(*reader_, error);
    if (!bound)
      return false;
    *weights = std::move(*bound);
    return TagI4rExperts(*weights, i4r_, error);
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    if (!mtp_reader_)
      return false;
    auto bound = MtpWeights::Bind(*mtp_reader_, trunk, error);
    if (!bound)
      return false;
    *mtp = std::move(*bound);
    return TagI4rLayer(mtp->config, mtp->block, i4r_, error);
  }

  std::unique_ptr<tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    (void)config;
    return tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
  }

  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    const auto& t = weights.ple_table;
    const auto file = reader_->GetMappedRegions()[t.shard].file_descriptor;
    if (t.type == core::GgmlType::kFP8G) {
      // The scale follows the codes, padded to 64 bytes; the reader sized
      // the tensor to include it.
      float scale = 0.0F;
      std::memcpy(&scale,
                  static_cast<const std::uint8_t*>(t.data) +
                      (t.SizeBytes() + 63) / 64 * 64,
                  sizeof(scale));
      if (!std::isfinite(scale)) {
        if (error != nullptr)
          *error = "per_layer_token_embd.weight has a non-finite FP8G scale";
        return nullptr;
      }
      const std::uint32_t dim = weights.config.ple_head_dim;
      auto decode = models::qwen4exp::Fp8gRowDecoder(dim, scale);
      return NgramTable::OpenEncoded(file, t.file_offset, t.rows, dim, dim,
                                     std::move(decode), error);
    }
    return NgramTable::Open(file, t.file_offset, t.rows,
                            weights.config.ple_head_dim, t.type, error);
  }

  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions(
      bool mtp) const override {
    if (mtp)
      return mtp_reader_ ? mtp_reader_->GetMappedRegions()
                         : std::span<const core::GgufMappedRegion>{};
    return reader_->GetMappedRegions();
  }

  Tensor Upload(const TensorRef& tensor, const UploadHint& hint,
                UploadContext& upload) override {
    (void)hint;
    switch (tensor.type) {
      case core::GgmlType::kHT4:
        return UploadHtDense(tensor, upload);
      case core::GgmlType::kQ6G64:
        return UploadQ6g64Dense(tensor, upload);
      default:
        return UploadI4rExperts(tensor, upload);
    }
  }
  // An HT4 output head (format_state EncodedDense) keeps a Q8_0 copy for the
  // MTP draft tables.
  bool DraftHead(const Tensor& output, Tensor* head,
                 std::string* error) override {
    *head = {};
    const auto* state = static_cast<const EncodedDense*>(output.format_state());
    const auto* info = reader_->FindTensor("output.weight");
    if (state == nullptr || state->type != core::GgmlType::kHT4 ||
        info == nullptr)
      return true;
    if (!HtDraftHeadQ8(info->data, *state, output.rows(), output.cols(),
                       &draft_q8_, error))
      return false;
    *head =
        Tensor(draft_q8_, core::GgmlType::kQ8_0, output.cols(), output.rows());
    return true;
  }
  ~GgufWeightSource() override {
    if (draft_q8_ != nullptr)
      (void)hipFree(draft_q8_);
  }
  [[nodiscard]] std::string ModelName() const override {
    return std::string(
        reader_->GetMetadataString("general.name").value_or(fallback_name_));
  }

private:
  std::string fallback_name_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<core::GgufReader> mtp_reader_;
  std::deque<I4rExperts> i4r_;
  void* draft_q8_{nullptr};  ///< DraftHead's Q8_0 copy, device memory
};

}  // namespace

std::unique_ptr<WeightSource> CreateGgufWeightSource(
    std::string fallback_name) {
  return std::make_unique<GgufWeightSource>(std::move(fallback_name));
}

}  // namespace gufo::ext::qwen::qwen4exp
