#include "src/families/qwen/qwen4exp_model/weights.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <utility>

#include "src/families/qwen/config/hadamard_metadata.hpp"
#include "src/runtime/quant/exl3_format.hpp"
#include "src/runtime/quant/goat_format.hpp"
#include "src/runtime/quant/ht4_store.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/k_quant_formats.hpp"
#include "src/runtime/quant/nvfp4_format.hpp"
#include "src/runtime/quant/rotation_metadata.hpp"

namespace gufo::models::qwen4exp {
namespace {

using core::GgmlType;

/// Keys of the rotation metadata rotation.* replaced; files carrying them
/// need converting.
constexpr std::string_view kLegacyRotationKeys[] = {"qwen4exp.experts.rotation",
                                                    "qwen4exp.dense.rotation"};

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    case GgmlType::kI4R128:
    case GgmlType::kI4R7S:
      return {128, 66};
    case GgmlType::kHT4:
      return {128, 64};
    default:
      return {0, 0};
  }
}

[[nodiscard]] bool Lists(std::span<const std::uint32_t> formats,
                         std::uint32_t id) noexcept {
  return std::ranges::find(formats, id) != formats.end();
}

/// What a tensor's place in the model runs as stored: built-in types, and
/// registered formats. Any other registered format is converted.
struct Accepts {
  // Implicit: most places take built-in types only.
  Accepts(std::initializer_list<GgmlType> built_in,
          std::span<const std::uint32_t> as_stored = {})
      : types(built_in), stored(as_stored) {}
  std::initializer_list<GgmlType> types;
  std::span<const std::uint32_t> stored;
};

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};
  /// True while binding an MTP draft block, so a rejected tensor format can
  /// point at the --mtp-model sidecar fix instead of dead-ending.
  bool mtp_block{false};
  /// Where encoded tensors kept in place keep their state (null: refused).
  std::deque<EncodedDense>* encoded{nullptr};
  /// Where HT4 tensors are decoded to f16 (null: refused).
  std::deque<std::vector<std::uint16_t>>* host{nullptr};

  /// The file's rotation records, read on first use (null: refused).
  std::optional<quant::RotationRecords> rotations{};
  bool rotations_read{false};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// The rotation record of tensor `name`, or null when it has none or the
  /// file's rotation metadata is refused.
  const quant::RotationRecord* Rotation(std::string_view name) {
    if (!rotations_read) {
      rotations_read = true;
      for (const auto key : kLegacyRotationKeys) {
        if (reader.FindMetadata(key) != nullptr) {
          Fail("the file carries " + std::string(key) +
               ", which Gufo no longer reads; convert it to rotation.* "
               "metadata with the I4R7S converter");
          return nullptr;
        }
      }
      std::string why;
      rotations = quant::ReadRotationMetadata(reader, &why);
      if (!rotations.has_value())
        Fail(why);
    }
    if (!rotations.has_value())
      return nullptr;
    const auto it = rotations->find(name);
    return it == rotations->end() ? nullptr : &it->second;
  }

  void FailUnrotated(const std::string& name, std::string_view format) {
    Fail("tensor " + name + " has a rotation.* record, but its format " +
         std::string(format) + " runs unrotated");
  }

  /// The record of `name`, a `format` tensor, which must rotate both sides in
  /// blocks of 128 (i4r_rotation.hpp); null on failure.
  const quant::RotationRecord* Rotation128(const std::string& name,
                                           std::string_view format) {
    const auto* r = Rotation(name);
    if (!ok)
      return nullptr;
    if (r == nullptr) {
      Fail(std::string(format) + " tensor " + name +
           " has no rotation.* record");
      return nullptr;
    }
    if (r->input.block != quant::kI4rBlock ||
        r->output.block != quant::kI4rBlock) {
      Fail(std::string(format) + " tensor " + name +
           " needs rotation blocks of " + std::to_string(quant::kI4rBlock) +
           " on both sides, not input " + std::to_string(r->input.block) +
           " and output " + std::to_string(r->output.block));
      return nullptr;
    }
    return r;
  }

  /// The rotation of projection `name` (cols x rows), kept in place in
  /// `format`, or null on failure.
  const EncodedDense* BindDenseState(const std::string& name,
                                     std::uint64_t cols, std::uint64_t rows,
                                     std::string_view format, unsigned bits) {
    const auto* rotation = Rotation128(name, format);
    if (rotation == nullptr)
      return nullptr;
    const auto f16 = {GgmlType::kF16};
    EncodedDense r{.type = GgmlType::kHT4,
                   .su = Get(rotation->input.signs, cols, 1, 1, f16),
                   .sv = Get(rotation->output.signs, rows, 1, 1, f16),
                   .bits = bits};
    if (!ok || encoded == nullptr)
      return nullptr;
    return &encoded->emplace_back(r);
  }

  /// An HT4 tensor decoded on the host, for roles that do not run
  /// it in place: f16 rows, or f32 where the role takes no f16.
  TensorRef DecodeAtLoad(const core::GgufTensorInfo& info,
                         const std::string& name, std::uint64_t cols,
                         std::uint64_t rows, std::uint64_t experts,
                         std::initializer_list<GgmlType> types) {
    TensorRef t;
    const std::string store(core::ToString(info.type));
    // F16 where the role takes it, else F32 (the HC inject weights).
    bool f16 = false;
    bool f32 = false;
    for (auto type : types) {
      f16 = f16 || type == GgmlType::kF16;
      f32 = f32 || type == GgmlType::kF32;
    }
    if ((!f16 && !f32) || experts != 1 || host == nullptr) {
      Fail("tensor " + name + " is " + store +
           ", which this role does not take");
      return t;
    }
    // Two 16-bit words per F32 value; the allocation is aligned for float.
    std::vector<std::uint16_t> out(cols * rows * (f16 ? 1 : 2));
    auto* out32 = reinterpret_cast<float*>(out.data());
    std::string why;
    bool decoded = false;
    if (info.type == GgmlType::kHT4) {
      const auto* rotation = Rotation128(name, "HT4");
      if (rotation == nullptr)
        return t;
      const auto* su = reader.FindTensor(rotation->input.signs);
      const auto* sv = reader.FindTensor(rotation->output.signs);
      const auto vector_ok = [](const core::GgufTensorInfo* v,
                                std::uint64_t n) {
        return v != nullptr && v->type == GgmlType::kF16 &&
               v->dimensions.size() == 1 && v->dimensions[0] == n;
      };
      if (!vector_ok(su, cols) || !vector_ok(sv, rows)) {
        Fail("HT4 tensor " + name + " needs f16 " + rotation->input.signs +
             " [" + std::to_string(cols) + "] and " + rotation->output.signs +
             " [" + std::to_string(rows) + "]");
        return t;
      }
      const auto* su16 = static_cast<const std::uint16_t*>(su->data);
      const auto* sv16 = static_cast<const std::uint16_t*>(sv->data);
      decoded = f16 ? quant::DecodeHt4ToF16(info.data, cols, rows, su16, sv16,
                                            out.data(), &why)
                    : quant::DecodeHt4(info.data, cols, rows, su16, sv16, out32,
                                       &why);
    }
    if (!decoded) {
      Fail("tensor " + name + " (" + store + "): " + why);
      return t;
    }
    host->push_back(std::move(out));
    t.data = host->back().data();
    t.type = f16 ? GgmlType::kF16 : GgmlType::kF32;
    t.cols = cols;
    t.rows = rows;
    t.experts = 1;
    t.name = info.name;
    t.shard = kHostShard;
    return t;
  }

  /// Marks experts in registered formats that kernels could run as stored: gate
  /// and up in one format, and all three rotated or none. Rotated ones get
  /// their sign vectors bound, which gate and up must share on the input side.
  /// Others are converted.
  void BindStored(const std::string& p, std::uint64_t hidden, std::uint64_t ff,
                  LayerWeights& l) {
    if (!l.ffn_gate_exps.converted || !l.ffn_up_exps.converted ||
        !l.ffn_down_exps.converted)
      return;
    const quant::TensorFormat& format = *l.ffn_gate_exps.converted->format;
    if (l.ffn_up_exps.converted->format != &format ||
        l.ffn_down_exps.converted->format->rotation_block !=
            format.rotation_block)
      return;
    if (format.rotation_block == 0) {
      l.rotation.stored = true;
      return;
    }
    const auto* gate = Rotation(p + "ffn_gate_exps.weight");
    const auto* up = Rotation(p + "ffn_up_exps.weight");
    const auto* down = Rotation(p + "ffn_down_exps.weight");
    if (gate == nullptr || up == nullptr || down == nullptr ||
        gate->input.signs != up->input.signs)
      return;
    BindSigns(*gate, *up, *down, hidden, ff, l);
    l.rotation.stored = ok;
  }

  void BindSigns(const quant::RotationRecord& gate,
                 const quant::RotationRecord& up,
                 const quant::RotationRecord& down, std::uint64_t hidden,
                 std::uint64_t ff, LayerWeights& l) {
    const auto f16 = {GgmlType::kF16};
    l.rotation.su_experts = Get(gate.input.signs, hidden, 1, 1, f16);
    l.rotation.sv_gate = Get(gate.output.signs, ff, 1, 1, f16);
    l.rotation.sv_up = Get(up.output.signs, ff, 1, 1, f16);
    l.rotation.su_down = Get(down.input.signs, ff, 1, 1, f16);
    l.rotation.sv_down = Get(down.output.signs, hidden, 1, 1, f16);
  }

  /// Binds the sign vectors of layer `il` when its experts are I4R128.
  void BindRotation(std::uint32_t il, std::uint64_t hidden, std::uint64_t ff,
                    LayerWeights& l) {
    const auto i4r = [](GgmlType t) {
      return t == GgmlType::kI4R128 || t == GgmlType::kI4R7S;
    };
    const int rotated = i4r(l.ffn_gate_exps.type) + i4r(l.ffn_up_exps.type) +
                        i4r(l.ffn_down_exps.type);
    const std::string p = "blk." + std::to_string(il) + ".";
    if (rotated == 0)
      return BindStored(p, hidden, ff, l);
    if (rotated != 3 || l.ffn_up_exps.type != l.ffn_gate_exps.type ||
        l.ffn_down_exps.type != l.ffn_gate_exps.type)
      return Fail(p + "ffn_*_exps mix I4R128 or I4R7S with other formats");
    const auto* gate = Rotation128(p + "ffn_gate_exps.weight", "I4R128");
    const auto* up = Rotation128(p + "ffn_up_exps.weight", "I4R128");
    const auto* down = Rotation128(p + "ffn_down_exps.weight", "I4R128");
    if (gate == nullptr || up == nullptr || down == nullptr)
      return;
    // The kernels rotate the input of gate and up once.
    if (gate->input.signs != up->input.signs)
      return Fail(p + "ffn_gate_exps and " + p +
                  "ffn_up_exps must share their input signs");
    BindSigns(*gate, *up, *down, hidden, ff, l);
    l.rotation.rotated = ok;
  }

  /// Binds `name` with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, const Accepts& accepts,
                bool required = true) {
    const auto types = accepts.types;
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    const bool type_ok = std::ranges::find(types, info->type) != types.end();
    std::string format_error;
    if (auto stored =
            type_ok ? nullptr
                    : quant::BindFormattedTensor(reader, *info, format_error)) {
      const quant::TensorFormat& format = *stored->format;
      if (format.rotation_block != 0) {
        if (Rotation128(name, format.name) == nullptr)
          return t;
      } else if (Rotation(name) != nullptr) {
        FailUnrotated(name, format.name);
        return t;
      }
      t = Converted(std::move(stored), name, info->name, types);
      if (ok && Lists(accepts.stored, format.id))
        t.format_state = BindDenseState(name, cols, rows, format.name,
                                        quant::FormatBits(format.id));
      return t;
    }
    if (!format_error.empty()) {
      Fail(format_error);
      return t;
    }
    // Only I4R128 and HT4 run rotated; any other rotated tensor would load
    // as its rotated values.
    if (info->type != GgmlType::kI4R128 && info->type != GgmlType::kI4R7S &&
        info->type != GgmlType::kHT4 && Rotation(name) != nullptr) {
      FailUnrotated(name, core::ToString(info->type));
      return t;
    }
    // HT4 stays in place where the role runs it (a stage-run projection);
    // elsewhere it is decoded here.
    if (info->type == GgmlType::kHT4 && !type_ok)
      return DecodeAtLoad(*info, name, cols, rows, experts, types);
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      std::string message = "tensor " + name + " has unsupported format " +
                            std::string(core::ToString(info->type));
      if (mtp_block) {
        message +=
            " for the MTP draft block: gufo cannot run MTP drafts in "
            "this quantization. Pass --mtp-model with the model's "
            "Q8_0 MTP sidecar.";
      }
      Fail(message);
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    if (t.type == GgmlType::kHT4)
      t.format_state = BindDenseState(name, cols, rows, "HT4", 4);
    return t;
  }

  /// A tensor in a registered format, converted at upload to Q8_0, or to F32
  /// where Q8_0 is not accepted.
  TensorRef Converted(std::shared_ptr<const quant::FormattedTensor> stored,
                      const std::string& name, std::string_view name_in_file,
                      std::initializer_list<GgmlType> types) {
    for (const auto type : {GgmlType::kQ8_0, GgmlType::kF32}) {
      if (std::ranges::find(types, type) == types.end() ||
          stored->cols % FormatOf(type).block != 0) {
        continue;
      }
      TensorRef t;
      t.data = stored->data.data();
      t.type = type;
      t.cols = stored->cols;
      t.rows = stored->rows;
      t.experts = stored->matrices;
      t.shard = kHostShard;
      t.name = name_in_file;
      t.converted = std::move(stored);
      return t;
    }
    Fail("tensor " + name + " is stored as " + stored->format->name +
         ", and its place in the model takes neither Q8_0 nor F32");
    return {};
  }

  /// Rows [row0, row0 + n) of a bound two-dimensional tensor (SliceRows).
  TensorRef Slice(const TensorRef& whole, std::uint64_t row0, std::uint64_t n) {
    if (whole.empty()) {
      return whole;
    }
    const TensorRef t = SliceRows(whole, row0, n, encoded);
    if (t.empty()) {
      Fail("tensor " + std::string(whole.name) + " cannot be split at rows [" +
           std::to_string(row0) + ", " + std::to_string(row0 + n) + ")");
    }
    return t;
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    // Q5_K (the model file's own MTP block) is re-encoded as Q8_0 at upload, as
    // is a BF16 down projection (UD-Q8_K_XL's MTP block).
    const auto mixer_types = {GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kBF16,
                              GgmlType::kF16, GgmlType::kF32};
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    // Newer converters write [down | inject] as one weight, since both read
    // the same normalized streams.
    if (with_inject &&
        reader.FindTensor(prefix + "_down_inject.weight") != nullptr) {
      const TensorRef fused =
          Get(prefix + "_down_inject.weight", hc_dim,
              std::uint64_t{c.hc_low_rank} + c.hc_count, 1, mixer_types);
      m.down = Slice(fused, 0, c.hc_low_rank);
      m.inject = Slice(fused, c.hc_low_rank, c.hc_count);
    } else {
      m.down =
          Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1, mixer_types);
      if (with_inject) {
        m.inject = Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1,
                       {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kQ5_K,
                        GgmlType::kBF16});
      }
    }
    m.up = Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1, mixer_types);
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    const auto dense = {GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kBF16,
                        GgmlType::kF16, GgmlType::kF32};
    // Projections the stages run also take HT4 and some registered formats in
    // place.
    const auto staged_types = {GgmlType::kQ8_0, GgmlType::kQ5_K,
                               GgmlType::kBF16, GgmlType::kF16,
                               GgmlType::kF32,  GgmlType::kHT4};
    const Accepts staged(staged_types, kProjectionFormats);
    // BF16 routed experts (UD-Q8_K_XL ships them in its MTP block) are
    // re-encoded as Q8_0 at upload, in any layer.
    const auto experts = {GgmlType::kQ4_K,   GgmlType::kQ5_K, GgmlType::kQ6_K,
                          GgmlType::kQ5_1,   GgmlType::kQ8_0, GgmlType::kBF16,
                          GgmlType::kI4R128, GgmlType::kI4R7S};

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      // Newer converters write [qkv | gate] and [beta | alpha] as one weight
      // each, since both halves read the same hidden state.
      if (reader.FindTensor(p + "attn_qkv_gate.weight") != nullptr) {
        const TensorRef fused = Get(
            p + "attn_qkv_gate.weight", hidden,
            std::uint64_t{c.SsmConvChannels()} + c.SsmValueDim(), 1, staged);
        l.ssm_qkv = Slice(fused, 0, c.SsmConvChannels());
        l.ssm_gate = Slice(fused, c.SsmConvChannels(), c.SsmValueDim());
      } else {
        l.ssm_qkv =
            Get(p + "attn_qkv.weight", hidden, c.SsmConvChannels(), 1, staged);
        l.ssm_gate =
            Get(p + "attn_gate.weight", hidden, c.SsmValueDim(), 1, staged);
      }
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                         c.SsmConvChannels(), 1, {GgmlType::kF32});
      const auto gate_types = {GgmlType::kF32, GgmlType::kBF16,
                               GgmlType::kQ8_0};
      if (reader.FindTensor(p + "ssm_beta_alpha.weight") != nullptr) {
        const TensorRef fused =
            Get(p + "ssm_beta_alpha.weight", hidden,
                2 * std::uint64_t{c.ssm_num_v_heads}, 1, gate_types);
        l.ssm_beta = Slice(fused, 0, c.ssm_num_v_heads);
        l.ssm_alpha = Slice(fused, c.ssm_num_v_heads, c.ssm_num_v_heads);
      } else {
        l.ssm_alpha = Get(p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, 1,
                          gate_types);
        l.ssm_beta = Get(p + "ssm_beta.weight", hidden, c.ssm_num_v_heads, 1,
                         gate_types);
      }
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out = Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, staged);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, staged);
      l.attn_k =
          Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, staged);
      l.attn_v =
          Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, staged);
      l.attn_out =
          Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1, staged);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, staged);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, staged);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight", c.indexer_head_dim, 1,
                             1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16});
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32});
    l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts);
    l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                        c.num_experts, experts);
    l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                          c.num_experts, experts);
    BindRotation(il, hidden, c.expert_ff, l);
    l.shexp_gate_inp =
        Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1, {GgmlType::kF32});
    l.shexp_gate =
        Get(p + "ffn_gate_shexp.weight", hidden, c.shared_expert_ff, 1, staged);
    l.shexp_up =
        Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1, staged);
    l.shexp_down =
        Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden, 1, staged);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    return l;
  }
};

}  // namespace

bool BindExpertRotation(const core::GgufReader& reader, std::uint32_t il,
                        std::uint64_t hidden, std::uint64_t expert_ff,
                        LayerWeights& l, std::string* error_msg) {
  Binder b{reader, error_msg};
  b.BindRotation(il, hidden, expert_ff, l);
  return b.ok;
}

bool PleTableFilePath(const core::GgufReader& trunk,
                      std::filesystem::path* path, std::string* error_msg) {
  path->clear();
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  const std::string key(kPleTableFileKey);
  if (trunk.FindMetadata(key) == nullptr)
    return true;
  const auto value = trunk.GetMetadataString(key);
  if (!value.has_value())
    return fail(key + " must be a string");
  const std::string name(*value);
  // A plain name of a file beside the model: no directory part, so the
  // model cannot point the loader elsewhere.
  if (name.empty() || name == "." || name == ".." ||
      name.find_first_of(std::string_view("/\\\0", 3)) != std::string::npos ||
      std::filesystem::path(name).has_root_path())
    return fail(key + " must be a plain file name beside the model, not '" +
                name + "'");
  const auto regions = trunk.GetMappedRegions();
  if (regions.empty() || regions[0].source_path.empty())
    return fail(key + " names " + name +
                ", but the model was not opened from a file");
  *path = regions[0].source_path.parent_path() / name;
  return true;
}

bool BindPleTable(const core::GgufReader& trunk, std::uint64_t cols,
                  std::uint64_t min_rows, TensorRef* table,
                  std::shared_ptr<const core::GgufReader>* file,
                  std::string* error_msg) {
  constexpr std::string_view kName = "per_layer_token_embd.weight";
  *table = TensorRef{};
  file->reset();
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  std::filesystem::path path;
  if (!PleTableFilePath(trunk, &path, error_msg))
    return false;
  const core::GgufReader* source = &trunk;
  std::shared_ptr<const core::GgufReader> side;
  std::string where;
  if (!path.empty()) {
    where = " in the n-gram table file " + path.string();
    std::string open_error;
    side = core::GgufReader::OpenFile(path, &open_error);
    if (!side)
      return fail("cannot open the n-gram table file " + path.string() + " (" +
                  std::string(kPleTableFileKey) + "): " + open_error);
    const auto arch = trunk.GetMetadataString("general.architecture");
    const auto side_arch = side->GetMetadataString("general.architecture");
    if (side_arch != arch)
      return fail("the n-gram table file " + path.string() +
                  " has architecture '" + std::string(side_arch.value_or("")) +
                  "', the model '" + std::string(arch.value_or("")) + "'");
    if (trunk.FindTensor(kName) != nullptr)
      return fail(std::string(kName) + " is in both the model and" + where);
    if (side->FindTensor(kName) == nullptr)
      return fail(std::string(kName) + " is missing" + where);
    source = side.get();
  }
  // The converter may pad the table beyond the hashed range, so take the
  // row count from the file and only check that it covers every head.
  const auto* info = source->FindTensor(kName);
  const std::uint64_t rows =
      info != nullptr && info->dimensions.size() == 2 ? info->dimensions[1] : 0;
  if (rows < min_rows)
    return fail(std::string(kName) + " is missing or too short" + where);
  Binder b{*source, error_msg};
  *table = b.Get(
      std::string(kName), cols, rows, 1,
      {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kQ5_0});
  if (table->converted) {
    b.Fail(std::string(kName) + " is read from disk and cannot be " +
           table->converted->format->name);
  }
  if (!b.ok) {
    if (error_msg != nullptr)
      *error_msg += where;
    *table = TensorRef{};
    return false;
  }
  *file = std::move(side);
  return true;
}

std::unique_ptr<NgramTable> OpenPleTable(
    const ModelWeights& w, std::span<const core::GgufMappedRegion> trunk,
    std::string* error_msg) {
  const auto& t = w.ple_table;
  const auto regions = w.PleTableRegions(trunk);
  if (t.shard >= regions.size()) {
    if (error_msg != nullptr)
      *error_msg = "per_layer_token_embd.weight is not in a mapped file";
    return nullptr;
  }
  return NgramTable::Open(regions[t.shard].file_descriptor, t.file_offset,
                          t.rows, w.config.ple_head_dim, t.type, error_msg);
}

unsigned HtBitsOf(const TensorRef& t) noexcept {
  if (t.type == GgmlType::kHT4)
    return 4;
  if (t.format_state == nullptr || !t.converted ||
      !Lists(kProjectionFormats, t.converted->format->id))
    return 0;
  return quant::FormatBits(t.converted->format->id);
}

TensorRef SliceRows(const TensorRef& whole, std::uint64_t row0, std::uint64_t n,
                    std::deque<EncodedDense>* states) {
  constexpr std::uint64_t kHt4Band = 128;
  const bool ht = HtBitsOf(whole) != 0;
  // An I4R7S tensor keeps all scales after all codes: rows aren't contiguous.
  if (whole.experts != 1 || whole.type == GgmlType::kI4R7S ||
      row0 > whole.rows || n > whole.rows - row0 ||
      (ht && (row0 % kHt4Band != 0 || n % kHt4Band != 0)))
    return TensorRef{};
  TensorRef t = whole;
  if (whole.converted) {
    t.converted_row = whole.converted_row + row0;
  } else {
    const std::uint64_t offset = whole.RowBytes() * row0;
    t.data = static_cast<const std::uint8_t*>(whole.data) + offset;
    t.file_offset = whole.file_offset + offset;
  }
  t.rows = n;
  if (ht && whole.format_state != nullptr) {
    if (states == nullptr)
      return TensorRef{};
    // The rows' own rotation: their sv entries, uploaded with the view.
    EncodedDense s = *static_cast<const EncodedDense*>(whole.format_state);
    const std::uint64_t sv_offset = 2 * row0;  // f16 entries
    s.sv.data = static_cast<const std::uint8_t*>(s.sv.data) + sv_offset;
    s.sv.file_offset += sv_offset;
    s.sv.cols = n;
    s.su_device = nullptr;
    s.sv_device = nullptr;
    t.format_state = &states->emplace_back(s);
  }
  return t;
}

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

void RegisterWeightFormats() {
  quant::RegisterGoatFormats();
  quant::RegisterExl3Format();
  quant::RegisterNvfp4Format();
  quant::RegisterQ6KFormat();
}

bool HasHadamardMetadata(const core::GgufReader& reader) {
  return std::ranges::any_of(qwen::kHadamardMetadataKeys, [&](auto key) {
    return reader.FindMetadata(key) != nullptr;
  });
}

bool HadamardFoldedOrUnreadable(const std::string& path, bool& unreadable) {
  auto reader = core::GgufReader::OpenFile(path, nullptr,
                                           {.allow_unsized_tensors = true});
  unreadable = !reader;
  return unreadable || HasHadamardMetadata(*reader);
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg,
                                               std::string_view architecture) {
  auto config = Config::FromGguf(reader, true, error_msg, architecture);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.host_payloads = std::make_shared<std::deque<std::vector<std::uint16_t>>>();
  b.host = w.host_payloads.get();
  w.encoded_dense = std::make_shared<std::deque<EncodedDense>>();
  b.encoded = w.encoded_dense.get();
  w.config = *config;
  w.hadamard_folded = HasHadamardMetadata(reader);
  const Config& c = w.config;
  const auto dense = {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                      GgmlType::kF32};

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return std::nullopt;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
  }
  w.token_embd = b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
                       {GgmlType::kQ8_0, GgmlType::kIQ4_NL, GgmlType::kBF16,
                        GgmlType::kF16, GgmlType::kF32});
  w.output = b.Get("output.weight", c.hidden_size, c.vocab_size, 1,
                   Accepts({GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kBF16,
                            GgmlType::kF16, GgmlType::kF32, GgmlType::kHT4},
                           kProjectionFormats),
                   false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    std::string ple_error;
    if (!BindPleTable(reader, c.ple_head_dim, c.ple_rows, &w.ple_table,
                      &w.ple_file, &ple_error))
      b.Fail(ple_error);
  }
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& reader,
                                           const Config& trunk,
                                           std::string* error_msg) {
  auto config = Config::FromGguf(reader, false, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  b.mtp_block = true;
  if (!config->MtpMatches(trunk)) {
    b.Fail(
        "MTP sidecar architecture or inference constants differ from the "
        "trunk");
    return std::nullopt;
  }
  MtpWeights m;
  m.config = *config;
  m.config.vocab_size = trunk.vocab_size;
  // The draft block is a full-attention layer at index num_layers.
  m.block = b.Layer(m.config, m.config.num_layers, false, false, true);
  if (!b.ok) {
    return std::nullopt;
  }
  return m;
}

bool HasEncodedWeights(const ModelWeights& w, const MtpWeights* mtp) noexcept {
  return std::any_of(w.layers.begin(), w.layers.end(),
                     [](const auto& l) {
                       return l.rotation.rotated || l.rotation.stored;
                     }) ||
         (mtp != nullptr &&
          (mtp->block.rotation.rotated || mtp->block.rotation.stored)) ||
         (w.encoded_dense != nullptr && !w.encoded_dense->empty());
}

std::size_t ExpandedQ8_0Tensors(const LayerWeights& layer) noexcept {
  std::size_t count = 0;
  for (const TensorRef* t : {&layer.hc_attn.inject, &layer.hc_ffn.inject,
                             &layer.ssm_alpha, &layer.ssm_beta}) {
    count += !t->empty() && t->type == GgmlType::kQ8_0;
  }
  return count;
}

}  // namespace gufo::models::qwen4exp
