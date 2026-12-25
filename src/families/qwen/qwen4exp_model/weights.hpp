#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <gufo/ext/experimental/tensor_format.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/runtime/quant/format_ids.hpp"

namespace gufo::models::qwen4exp {

/// Optional host destinations for independent predictor qualification.
/// Every populated span contains the final complete row of its stage.
struct MtpTrace {
  std::span<float> normalized_hidden;
  std::span<float> fused;
  std::span<float> attention;
  std::span<float> hidden;
  std::span<float> head;
  std::span<float> ffn_input;
  std::span<float> ffn_output;
  [[nodiscard]] bool Valid(std::size_t H, std::size_t D) const noexcept {
    for (const auto row : {normalized_hidden, fused, attention, hidden})
      if (!row.empty() && row.size() != D)
        return false;
    for (const auto row : {head, ffn_input, ffn_output})
      if (!row.empty() && row.size() != H)
        return false;
    return true;
  }
};

/// `TensorRef::shard` of a payload in host memory the weight source prepared
/// (a converted tensor), not in a mapped file region.
inline constexpr std::uint32_t kHostShard = 0xFFFFFFFFU;

/// Non-owning view of one GGUF tensor. `rows` x `cols` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension, and `experts` (ne[2]) stacks whole matrices.
/// A tensor in another encoding sets `format_state`, which its weight source
/// owns and uploads (WeightSource::Upload); the device stores it as kI32.
/// Only projections the stages run may carry it (ssm_qkv/gate/out,
/// attn_q/k/v/out, indexer_q/k, routed and shared experts, the output head,
/// nextn_fc_embedding/hidden); the upload rejects it on every other tensor,
/// which is stacked, split or read by raw kernels. `type` then only sizes
/// host-shard payloads.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t experts{1};
  std::uint64_t file_offset{0};  ///< Byte offset inside the owning shard.
  std::uint32_t shard{0};        ///< Mapped region index in the reader.
  std::string_view name;
  const void* format_state{nullptr};
  /// Set when the file stores the tensor in a format an extension registered.
  /// `type` is then the one the upload converts it to (Q8_0 or F32), which
  /// sizes it and picks its kernels; `data` is not in that type, so the shard
  /// is kHostShard and only ConvertRows reads it, from `converted_row` on.
  std::shared_ptr<const quant::FormattedTensor> converted;
  std::uint64_t converted_row{0};

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr && format_state == nullptr;
  }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows * experts;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * rows * experts;
  }
  /// Base address of one stacked expert matrix.
  [[nodiscard]] const std::uint8_t* Expert(std::uint64_t e) const noexcept {
    return static_cast<const std::uint8_t*>(data) + RowBytes() * rows * e;
  }
};

/// Two hyper-connection mixers per layer plus the output head mixer share
/// this shape; `inject` is absent on the head mixer.
struct HcMixer {
  TensorRef norm;    ///< [hc_dim] grouped RMSNorm gamma, (1 + w) folded.
  TensorRef down;    ///< [hc_dim -> low_rank]
  TensorRef up;      ///< [low_rank -> hc_dim]
  TensorRef inject;  ///< [hc_dim -> hc_count], empty on the head mixer.
};

/// Sign vectors of a layer whose experts are I4R128 (i4r_rotation.hpp); gate
/// and up share su_experts. I4R128 experts and HT4 tensors take their signs
/// from the file's rotation.* records (rotation_metadata.hpp): both sides,
/// block 128, signs in f16 tensors.
struct LayerRotation {
  bool rotated{false};
  TensorRef su_experts;  ///< [hidden]
  TensorRef sv_gate;     ///< [expert_ff]
  TensorRef sv_up;       ///< [expert_ff]
  TensorRef su_down;     ///< [expert_ff]
  TensorRef sv_down;     ///< [hidden]
  /// Experts in registered formats an engine may run as stored, if it has the
  /// kernels: all three rotated, with the signs bound, or none. Another engine
  /// converts them (TensorRef::converted), which undoes the rotation.
  bool stored{false};
};

/// Names the GGUF file, beside the model, that holds the n-gram table
/// (per_layer_token_embd.weight) instead of the model, so model variants
/// can share one copy of the table. The value is a plain file name: no
/// directory part, not "." or "..". It resolves in the directory of the
/// model's first shard; the side file's general.architecture equals the
/// model's.
inline constexpr std::string_view kPleTableFileKey = "qwen4exp.ple.table_file";

struct LayerWeights {
  bool linear{false};
  HcMixer hc_attn;
  HcMixer hc_ffn;

  // Gated DeltaNet (linear layers).
  TensorRef ssm_qkv;     ///< [hidden -> 2*key_dim + value_dim]
  TensorRef ssm_gate;    ///< [hidden -> value_dim], the z output gate.
  TensorRef ssm_conv1d;  ///< [conv_kernel, channels]
  TensorRef ssm_alpha;   ///< [hidden -> v_heads]
  TensorRef ssm_beta;    ///< [hidden -> v_heads]
  TensorRef ssm_dt;      ///< [v_heads] softplus bias
  TensorRef ssm_a;       ///< [v_heads] = -exp(A_log)
  TensorRef ssm_norm;    ///< [ssm_head_dim]
  TensorRef ssm_out;     ///< [value_dim -> hidden]

  // Gated GQA + QSA indexer (attention layers).
  TensorRef attn_q;       ///< [hidden -> heads * 2 * head_dim], q|gate per head
  TensorRef attn_k;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_v;       ///< [hidden -> kv_heads * head_dim]
  TensorRef attn_out;     ///< [heads * head_dim -> hidden]
  TensorRef attn_q_norm;  ///< [head_dim]
  TensorRef attn_k_norm;  ///< [head_dim]
  TensorRef indexer_q;    ///< [hidden -> indexer_heads * indexer_dim]
  TensorRef indexer_k;    ///< [hidden -> indexer_dim]
  TensorRef indexer_q_norm;
  TensorRef indexer_k_norm;

  // PLE n-gram injection (one linear layer).
  TensorRef ple_key;         ///< [ple_dim -> hc_dim]
  TensorRef ple_value;       ///< [ple_dim -> hidden]
  TensorRef ple_norm_key;    ///< [hc_dim]
  TensorRef ple_norm_query;  ///< [hc_dim]
  TensorRef ple_norm_conv;   ///< [hc_dim]
  TensorRef ple_conv1d;      ///< [conv_kernel, hc_dim]

  // Mixture of experts.
  TensorRef router;          ///< [hidden -> num_experts] F32
  TensorRef ffn_gate_exps;   ///< [hidden -> expert_ff] x experts
  TensorRef ffn_up_exps;     ///< [hidden -> expert_ff] x experts
  TensorRef ffn_down_exps;   ///< [expert_ff -> hidden] x experts
  LayerRotation rotation;    ///< When the three above are I4R128.
  TensorRef shexp_gate_inp;  ///< [hidden] -> scalar sigmoid gate
  TensorRef shexp_gate;      ///< [hidden -> shared_ff]
  TensorRef shexp_up;        ///< [hidden -> shared_ff]
  TensorRef shexp_down;      ///< [shared_ff -> hidden]

  // Speculative `nextn` block only.
  TensorRef nextn_enorm;  ///< [hidden]
  TensorRef nextn_hnorm;  ///< [hc_dim], one RMS denominator across all streams
  TensorRef nextn_eh_proj;  ///< GGUF rows: [fc_embedding | fc_hidden]
  /// The two halves of nextn_eh_proj, for sources that store them apart
  /// (nextn_eh_proj is then empty).
  TensorRef nextn_fc_embedding;
  TensorRef nextn_fc_hidden;
  HcMixer nextn_head;  ///< Output mixer of the draft block.
};

/// Registers the tensor formats (tensor_format.hpp) these weights may come in,
/// before a file is opened. Repeating it is harmless.
void RegisterWeightFormats();

[[nodiscard]] bool HasHadamardMetadata(const core::GgufReader& reader);
/// Check the artifact even if a custom binder did not inspect its basis.
[[nodiscard]] bool HadamardFoldedOrUnreadable(const std::string& path,
                                              bool& unreadable);
/// The format_state of a dense projection kept encoded for the stages: its
/// storage type and, for HT4 (W = diag(sv) Hn M Hn diag(su)), its rotation,
/// whose device copies (f32) are set when the tensor is uploaded.
struct EncodedDense {
  core::GgmlType type{core::GgmlType::kHT4};
  TensorRef su;  ///< f16 [cols]
  TensorRef sv;  ///< f16 [rows]
  const float* su_device{nullptr};
  const float* sv_device{nullptr};
  unsigned bits{4};  ///< Per value.
};

/// The registered formats the projections the stages run take as stored. The
/// other registered formats are converted there.
inline constexpr std::uint32_t kProjectionFormats[] = {quant::kExl3b5};

/// Bits per value of a projection kept in place for the stages (4 for HT4, else
/// those of its kProjectionFormats format), or zero for another tensor.
[[nodiscard]] unsigned HtBitsOf(const TensorRef& t) noexcept;

/// Rows [row0, row0 + n) of the two-dimensional tensor `whole`, as a view of
/// its payload. Rows are independent blocks in every format but HT4, which
/// codes and rotates them in 128-row bands (as EXL3 kept in place); such a view
/// with a state gets its own, kept in `states`: su as is, and rows [row0, row0
/// + n) of sv. Empty when the rows run past `whole`, split an HT4 band, or need
/// a state and `states` is null.
[[nodiscard]] TensorRef SliceRows(const TensorRef& whole, std::uint64_t row0,
                                  std::uint64_t n,
                                  std::deque<EncodedDense>* states);

struct ModelWeights {
  Config config;
  /// The artifact declares a Hadamard-rotated (Prism) basis, which request
  /// adapters cannot target.
  bool hadamard_folded{false};
  TensorRef token_embd;  ///< [hidden -> vocab]
  TensorRef output;      ///< [hidden -> vocab]
  HcMixer hc_head;       ///< Final mixer, doubles as the output norm.
  TensorRef ple_table;   ///< [ple_head_dim, ple_rows], read from disk only.
  /// The side file holding ple_table (kPleTableFileKey), whose regions its
  /// shard indexes; null when the table is in the trunk.
  std::shared_ptr<const core::GgufReader> ple_file;
  std::vector<LayerWeights> layers;
  /// f16 rows of the HT4 tensors decoded on the host while binding
  /// (their TensorRef::shard is kHostShard) so the f16 kernels run them.
  std::shared_ptr<std::deque<std::vector<std::uint16_t>>> host_payloads;
  /// The format_state of encoded tensors kept in place (stage-run
  /// projections).
  std::shared_ptr<std::deque<EncodedDense>> encoded_dense;

  /// Binds and validates the trunk artifact. Tensor payloads stay mapped and
  /// untouched, except HT4 ones outside the stage-run projections, decoded to
  /// f16 or f32 (host_payloads).
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr,
      std::string_view architecture = kGgufArchitecture);

  /// The regions ple_table.shard indexes: the side file's, else `trunk`
  /// (the trunk reader's or weight source's regions).
  [[nodiscard]] std::span<const core::GgufMappedRegion> PleTableRegions(
      std::span<const core::GgufMappedRegion> trunk) const noexcept {
    return ple_file ? ple_file->GetMappedRegions() : trunk;
  }
};

/// The file `trunk`'s kPleTableFileKey names, resolved beside its first
/// shard, or an empty path when the key is absent. False when the value is
/// not a plain file name or `trunk` was not opened from a file.
[[nodiscard]] bool PleTableFilePath(const core::GgufReader& trunk,
                                    std::filesystem::path* path,
                                    std::string* error_msg = nullptr);

/// Binds per_layer_token_embd.weight ([cols, rows >= min_rows]) from `trunk`,
/// or from the side file its kPleTableFileKey names, which `*file` then
/// holds (null otherwise). Refuses a side file that cannot be opened, has
/// another architecture or lacks the tensor, and a tensor in both files.
[[nodiscard]] bool BindPleTable(const core::GgufReader& trunk,
                                std::uint64_t cols, std::uint64_t min_rows,
                                TensorRef* table,
                                std::shared_ptr<const core::GgufReader>* file,
                                std::string* error_msg = nullptr);

/// Opens the n-gram reader over `w.ple_table` (a GGUF row format),
/// whose shard indexes w.PleTableRegions(trunk).
[[nodiscard]] std::unique_ptr<NgramTable> OpenPleTable(
    const ModelWeights& w, std::span<const core::GgufMappedRegion> trunk,
    std::string* error_msg = nullptr);

/// Binds the sign vectors of layer `il` when its expert tensors are I4R128.
[[nodiscard]] bool BindExpertRotation(const core::GgufReader& reader,
                                      std::uint32_t il, std::uint64_t hidden,
                                      std::uint64_t expert_ff, LayerWeights& l,
                                      std::string* error_msg = nullptr);

/// The MTP draft block from the `shared-*` sidecar: one attention layer with
/// its own hyper-connection mixers and experts; token embedding and LM head
/// are borrowed from the trunk.
struct MtpWeights {
  Config config;
  LayerWeights block;

  [[nodiscard]] static std::optional<MtpWeights> Bind(
      const core::GgufReader& reader, const Config& trunk,
      std::string* error_msg = nullptr);
};

/// True when the trunk (or the MTP block, if given) has I4R128 experts or
/// encoded dense projections kept in place: those load through a weight source
/// and run through the I4R stages.
[[nodiscard]] bool HasEncodedWeights(const ModelWeights& w,
                                     const MtpWeights* mtp = nullptr) noexcept;

/// Hyper-connection inject and GDN alpha/beta tensors of `layer` stored as
/// Q8_0. The official trunk GGUF keeps them in F32; the device expands Q8_0
/// copies to F32 at load, because their W8A8 route breaks copied identifiers.
[[nodiscard]] std::size_t ExpandedQ8_0Tensors(
    const LayerWeights& layer) noexcept;

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_HPP_
