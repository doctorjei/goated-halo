#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/tensor_format.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

namespace fn = gufo::models::qwen4exp;
using gufo::core::GgmlType;

constexpr std::uint64_t kHidden = 256;
constexpr std::uint64_t kFf = 128;
constexpr auto kI4r128 = static_cast<std::uint32_t>(GgmlType::kI4R128);
constexpr std::uint32_t kRotatedA = 202;
constexpr std::uint32_t kRotatedB = 203;
constexpr std::uint32_t kPlain = 204;

void Expect(bool ok, std::string_view message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

std::uint32_t Hash(std::size_t i, std::uint32_t seed) {
  return static_cast<std::uint32_t>((i + 1) * 2654435761U ^ seed * 40503U) >> 7;
}

/// A layer-0 file with I4R128 experts, their sign tensors (+-1) and, unless
/// `records` is false, their rotation.* records.
struct ExpertFile {
  bool records{true};
  bool legacy{false};
  std::uint32_t block{128};
  std::string_view up_input{"blk.0.ffn_experts_rot.su"};
  int sign_tensors{5};
  /// Of gate, up and down: a built-in type, or one RegisterFormats registers.
  std::uint32_t types[3]{kI4r128, kI4r128, kI4r128};
  /// Whether registered formats can run as stored.
  bool stored{false};
};

/// Formats the engine has never heard of, laid out as I4R128: two stored
/// rotated and one not.
void RegisterFormats() {
  for (const std::uint32_t id : {kRotatedA, kRotatedB, kPlain}) {
    gufo::quant::RegisterTensorFormat(
        {.id = id,
         .name = "test-" + std::to_string(id),
         .block_cols = 128,
         .block_bytes = 66,
         .row_group = 0,
         .rotation_block = id == kPlain ? 0U : 128U,
         .decode = [](const gufo::quant::TensorFormatMatrix&, std::uint64_t,
                      std::uint64_t, float*) noexcept { return true; },
         .golden = {{}}});
  }
}

std::string BindExperts(const ExpertFile& f, bool mixed = false) {
  const std::string_view signs[] = {
      "blk.0.ffn_experts_rot.su", "blk.0.ffn_gate_exps_rot.sv",
      "blk.0.ffn_up_exps_rot.sv", "blk.0.ffn_down_exps_rot.su",
      "blk.0.ffn_down_exps_rot.sv"};
  const std::uint64_t sizes[] = {kHidden, kFf, kFf, kFf, kHidden};
  gufo::test_fixture::GgufBuilder builder;
  if (f.legacy)
    builder.AddMetadataString("qwen4exp.experts.rotation", "hadamard128");
  if (f.records) {
    builder.AddMetadataUint32("rotation.version", 1);
    builder.AddMetadataStringArray(
        "rotation.tensors",
        {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
         "blk.0.ffn_down_exps.weight"});
    builder.AddMetadataStringArray(
        "rotation.transform", std::vector<std::string_view>(
                                  3, "normalized-sylvester-walsh-hadamard"));
    const std::vector<std::uint32_t> blocks(3, f.block);
    builder.AddMetadataArray("rotation.input_block",
                             gufo::core::GgufValueType::kUint32, blocks);
    builder.AddMetadataArray("rotation.output_block",
                             gufo::core::GgufValueType::kUint32, blocks);
    builder.AddMetadataStringArray("rotation.input_signs",
                                   {signs[0], f.up_input, signs[3]});
    builder.AddMetadataStringArray("rotation.output_signs",
                                   {signs[1], signs[2], signs[4]});
  }
  for (const std::uint32_t id : {kRotatedA, kRotatedB, kPlain})
    builder.AddMetadataString("gufo.format." + std::to_string(id),
                              "test-" + std::to_string(id));
  constexpr std::uint64_t kExpertBytes = kHidden * kFf / 128 * 66;
  builder.AddTensor("blk.0.ffn_gate_exps.weight", {kHidden, kFf, 1},
                    static_cast<GgmlType>(f.types[0]), 0);
  builder.AddTensor("blk.0.ffn_up_exps.weight", {kHidden, kFf, 1},
                    static_cast<GgmlType>(f.types[1]), kExpertBytes);
  builder.AddTensor("blk.0.ffn_down_exps.weight", {kFf, kHidden, 1},
                    static_cast<GgmlType>(f.types[2]), 2 * kExpertBytes);
  for (int i = 0; i < f.sign_tensors; ++i)
    builder.AddTensor(signs[i], {sizes[i]}, GgmlType::kF16,
                      3 * kExpertBytes + i * 1024);
  auto binary = builder.Build();
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  // The builder fills payloads with 0xAB; the signs are +-1.
  for (int i = 0; i < f.sign_tensors; ++i) {
    const auto* info = reader->FindTensor(signs[i]);
    auto* data =
        const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(info->data));
    for (std::uint64_t j = 0; j < sizes[i]; ++j) {
      const std::uint16_t sign = Hash(j, i) % 2 ? 0xBC00 : 0x3C00;
      std::memcpy(data + 2 * j, &sign, sizeof(sign));
    }
  }
  fn::LayerWeights l;
  l.ffn_gate_exps.type = l.ffn_up_exps.type = GgmlType::kI4R128;
  l.ffn_down_exps.type = mixed ? GgmlType::kQ8_0 : GgmlType::kI4R128;
  if (f.types[0] != kI4r128) {
    fn::TensorRef* const tensors[] = {&l.ffn_gate_exps, &l.ffn_up_exps,
                                      &l.ffn_down_exps};
    const char* const names[] = {"blk.0.ffn_gate_exps.weight",
                                 "blk.0.ffn_up_exps.weight",
                                 "blk.0.ffn_down_exps.weight"};
    for (int i = 0; i < 3; ++i) {
      tensors[i]->type = GgmlType::kQ8_0;
      tensors[i]->converted = gufo::quant::BindFormattedTensor(
          *reader, *reader->FindTensor(names[i]), error);
      Expect(tensors[i]->converted != nullptr, "a registered tensor: " + error);
    }
  }
  error.clear();
  const bool ok = fn::BindExpertRotation(*reader, 0, kHidden, kFf, l, &error);
  const bool built_in = f.types[0] == kI4r128;
  Expect(ok == error.empty() && l.rotation.rotated == (ok && built_in) &&
             l.rotation.stored == f.stored,
         "rotation binding reports its result: " + error);
  if (f.types[0] == kPlain)
    Expect(l.rotation.su_experts.empty(), "unrotated formats have no signs");
  else if (l.rotation.rotated || l.rotation.stored)
    Expect(l.rotation.su_experts.name == signs[0] &&
               l.rotation.sv_gate.name == signs[1] &&
               l.rotation.sv_up.name == signs[2] &&
               l.rotation.su_down.name == signs[3] &&
               l.rotation.sv_down.name == signs[4],
           "each sign vector comes from its record");
  return error;
}

void ExpectBindError(const ExpertFile& f, std::string_view needle,
                     std::string_view what, bool mixed = false) {
  const std::string error = BindExperts(f, mixed);
  Expect(error.find(needle) != std::string::npos,
         std::string(what) + ": error '" + error + "' lacks '" +
             std::string(needle) + "'");
}

void TestBind() {
  Expect(BindExperts({}).empty(), "rotation.* records bind");
  ExpectBindError({}, "mix I4R128 or I4R7S with other formats", "mixed formats",
                  true);
  ExpectBindError({.records = false, .legacy = true}, "I4R7S converter",
                  "legacy key only");
  ExpectBindError({.legacy = true}, "I4R7S converter",
                  "legacy key beside records");
  ExpectBindError({.records = false}, "has no rotation.* record", "no records");
  ExpectBindError({.block = 64}, "blocks of 128", "block 64");
  ExpectBindError({.up_input = "blk.0.ffn_down_exps_rot.sv"},
                  "must share their input signs", "gate and up input signs");
  ExpectBindError({.sign_tensors = 4}, "not in the file",
                  "missing sign tensor");
}

// Registered formats bind by what they declare, whatever their names.
void TestBindRegistered() {
  const std::string bound =
      BindExperts({.types = {kRotatedA, kRotatedA, kRotatedB}, .stored = true});
  Expect(bound.empty(), "rotated formats bind their signs: " + bound);
  Expect(
      BindExperts(
          {.records = false, .types = {kPlain, kPlain, kPlain}, .stored = true})
          .empty(),
      "unrotated formats need no signs");
  for (const ExpertFile& f :
       {ExpertFile{.types = {kRotatedA, kRotatedB, kRotatedA}},
        ExpertFile{.types = {kRotatedA, kRotatedA, kPlain}},
        ExpertFile{.up_input = "blk.0.ffn_down_exps_rot.sv",
                   .types = {kRotatedA, kRotatedA, kRotatedA}}})
    Expect(BindExperts(f).empty(), "other mixes are left to conversion");
}

// A rotated tensor on a path that runs it unrotated is refused.
void TestUnrotatedPath() {
  constexpr std::uint64_t kCols = 64;
  constexpr std::uint64_t kRows = 4;
  for (const bool rotated : {false, true}) {
    gufo::test_fixture::GgufBuilder builder;
    if (rotated) {
      builder.AddMetadataUint32("rotation.version", 1);
      builder.AddMetadataStringArray("rotation.tensors",
                                     {"per_layer_token_embd.weight"});
      builder.AddMetadataStringArray("rotation.transform",
                                     {"normalized-sylvester-walsh-hadamard"});
      builder.AddMetadataArray("rotation.input_block",
                               gufo::core::GgufValueType::kUint32,
                               std::vector<std::uint32_t>{64});
      builder.AddMetadataArray("rotation.output_block",
                               gufo::core::GgufValueType::kUint32,
                               std::vector<std::uint32_t>{4});
      builder.AddMetadataStringArray("rotation.input_signs", {"t_rot.su"});
      builder.AddMetadataStringArray("rotation.output_signs", {"t_rot.sv"});
    }
    builder.AddTensor("per_layer_token_embd.weight", {kCols, kRows},
                      GgmlType::kQ8_0, 0);
    builder.AddTensor("t_rot.su", {kCols}, GgmlType::kF16, 1024);
    builder.AddTensor("t_rot.sv", {kRows}, GgmlType::kF16, 2048);
    auto binary = builder.Build();
    std::string error;
    auto reader = gufo::core::GgufReader::OpenMemory(binary.data(),
                                                     binary.size(), &error);
    Expect(reader != nullptr, error);
    for (const char* name : {"t_rot.su", "t_rot.sv"}) {
      const auto* info = reader->FindTensor(name);
      auto* data = const_cast<std::uint8_t*>(
          static_cast<const std::uint8_t*>(info->data));
      for (std::uint64_t j = 0; j < info->dimensions[0]; ++j) {
        const std::uint16_t one = 0x3C00;
        std::memcpy(data + 2 * j, &one, sizeof(one));
      }
    }
    fn::TensorRef table;
    std::shared_ptr<const gufo::core::GgufReader> file;
    const bool ok =
        fn::BindPleTable(*reader, kCols, kRows, &table, &file, &error);
    Expect(ok == !rotated, "Q8_0 table, rotated " + std::to_string(rotated));
    if (rotated)
      Expect(error.find("runs unrotated") != std::string::npos,
             "unrotated path error: " + error);
  }
}

fn::TensorRef Ref(const void* data, GgmlType type, std::uint64_t cols,
                  std::uint64_t rows = 1) {
  fn::TensorRef t;
  t.data = data;
  t.type = type;
  t.cols = cols;
  t.rows = rows;
  return t;
}

// The CPU reference applies each sign vector where the format puts it.
void TestReferenceMoe() {
  std::vector<float> m[3], s[5], x(kHidden);
  std::vector<std::uint8_t> packed[3];
  std::vector<std::uint16_t> half[5];
  for (int k = 0; k < 3; ++k) {
    m[k].resize(kHidden * kFf);
    for (std::size_t i = 0; i < m[k].size(); i += 128) {
      for (std::size_t j = 0; j < 128; ++j)
        m[k][i + j] = static_cast<float>(Hash(i + j, k) % 16) - 8.0F;
      for (std::size_t j = 0; j < 64; ++j)
        packed[k].push_back(static_cast<std::uint8_t>(
            static_cast<int>(m[k][i + j] + 8) |
            static_cast<int>(m[k][i + 64 + j] + 8) << 4));
      packed[k].insert(packed[k].end(), {0x00, 0x3C});  // scale 1.0
    }
  }
  for (int k = 0; k < 5; ++k) {
    for (std::size_t i = 0; i < (k == 0 || k == 4 ? kHidden : kFf); ++i) {
      s[k].push_back(Hash(i, 3 + k) % 2 ? -1.0F : 1.0F);
      half[k].push_back(s[k].back() < 0 ? 0xBC00 : 0x3C00);
    }
  }
  for (std::size_t i = 0; i < kHidden; ++i)
    x[i] = static_cast<float>(Hash(i, 8) % 64) * 0.002F - 0.064F;

  // y = W_down silu(W_gate x) W_up x, one expert, no shared expert.
  std::vector<float> g(kFf), u(kFf), want(kHidden), got(kHidden);
  gufo::quant::RotatedGemv(m[0].data(), kFf, kHidden, x.data(), s[0].data(),
                           s[1].data(), g.data());
  gufo::quant::RotatedGemv(m[1].data(), kFf, kHidden, x.data(), s[0].data(),
                           s[2].data(), u.data());
  for (std::size_t i = 0; i < kFf; ++i)
    g[i] = g[i] / (1.0F + std::exp(-g[i])) * u[i];
  gufo::quant::RotatedGemv(m[2].data(), kHidden, kFf, g.data(), s[3].data(),
                           s[4].data(), want.data());

  fn::ModelWeights w;
  w.config.hidden_size = kHidden;
  w.config.expert_ff = w.config.shared_expert_ff = kFf;
  w.config.num_experts = w.config.num_experts_used = 1;
  const std::vector<float> zeros(kHidden * kFf, 0.0F);
  fn::LayerWeights l;
  l.router = l.shexp_gate_inp = Ref(zeros.data(), GgmlType::kF32, kHidden);
  l.shexp_gate = l.shexp_up = Ref(zeros.data(), GgmlType::kF32, kHidden, kFf);
  l.shexp_down = Ref(zeros.data(), GgmlType::kF32, kFf, kHidden);
  l.ffn_gate_exps = Ref(packed[0].data(), GgmlType::kI4R128, kHidden, kFf);
  l.ffn_up_exps = Ref(packed[1].data(), GgmlType::kI4R128, kHidden, kFf);
  l.ffn_down_exps = Ref(packed[2].data(), GgmlType::kI4R128, kFf, kHidden);
  l.rotation = {true,
                Ref(half[0].data(), GgmlType::kF16, kHidden),
                Ref(half[1].data(), GgmlType::kF16, kFf),
                Ref(half[2].data(), GgmlType::kF16, kFf),
                Ref(half[3].data(), GgmlType::kF16, kFf),
                Ref(half[4].data(), GgmlType::kF16, kHidden)};
  fn::ReferenceModel(w, nullptr, 1).Moe(l, x, got);
  for (std::size_t i = 0; i < kHidden; ++i)
    Expect(std::abs(got[i] - want[i]) < 1.0e-3F * (1.0F + std::abs(want[i])),
           "rotated experts in the CPU reference");
}

}  // namespace

int main() {
  TestBind();
  RegisterFormats();
  TestBindRegistered();
  TestUnrotatedPath();
  TestReferenceMoe();
  return 0;
}
