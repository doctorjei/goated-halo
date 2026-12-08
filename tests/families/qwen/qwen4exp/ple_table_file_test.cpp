// The n-gram table (per_layer_token_embd.weight) bound from the model or from
// the side file its qwen4exp.ple.table_file names, and read back through
// OpenPleTable, on small synthetic GGUFs.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "tests/fixtures/gguf_builder.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

namespace q = gufo::models::qwen4exp;
using gufo::core::GgmlType;
using gufo::core::GgufReader;

constexpr std::string_view kTable = "per_layer_token_embd.weight";
constexpr std::uint32_t kDim = 64;
constexpr std::uint64_t kRows = 16;
constexpr float kScale = 0.5F;

int failures = 0;

void Check(bool ok, const std::string& message) {
  if (!ok) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

std::uint8_t Code(std::uint64_t row, std::uint32_t col) {
  return static_cast<std::uint8_t>((row * 37 + col * 11 + 3) % 0x77) |
         static_cast<std::uint8_t>(((row + col) & 1) << 7);
}

std::uint16_t Bf16(std::uint64_t row, std::uint32_t col) {
  const float f = static_cast<float>(row) - 0.25F * static_cast<float>(col);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

/// The table's payload in `type`: FP8G codes then the scale after 64-byte
/// padding, or BF16 rows.
std::vector<std::uint8_t> Payload(GgmlType type, std::uint64_t rows) {
  std::vector<std::uint8_t> out(
      gufo::core::EncodedSizeBytes(type, rows * kDim));
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < kDim; ++c) {
      if (type == GgmlType::kFP8G) {
        out[r * kDim + c] = Code(r, c);
      } else {
        const std::uint16_t v = Bf16(r, c);
        std::memcpy(&out[(r * kDim + c) * 2], &v, 2);
      }
    }
  }
  if (type == GgmlType::kFP8G)
    std::memcpy(&out[(rows * kDim + 63) / 64 * 64], &kScale, sizeof(kScale));
  return out;
}

struct TableSpec {
  GgmlType type{GgmlType::kFP8G};
  std::uint64_t rows{kRows};
};

/// A GGUF with `arch`, extra string metadata, a filler tensor and the table
/// when `table` is set; the table payload follows the filler.
std::vector<std::uint8_t> Gguf(
    std::optional<std::string_view> arch,
    const std::vector<std::pair<std::string, std::string>>& strings,
    std::optional<TableSpec> table, std::optional<std::uint32_t> key_u32 = {}) {
  gufo::test_fixture::GgufBuilder b;
  if (arch)
    b.AddMetadataString("general.architecture", *arch);
  for (const auto& [k, v] : strings)
    b.AddMetadataString(k, v);
  if (key_u32)
    b.AddMetadataUint32(q::kPleTableFileKey, *key_u32);
  b.AddTensor("filler.weight", {kDim}, GgmlType::kF32, 0);
  constexpr std::uint64_t kTableOffset = 256;  // past the filler, aligned
  std::vector<std::uint8_t> payload;
  if (table) {
    payload = Payload(table->type, table->rows);
    b.AddTensor(kTable, {kDim, table->rows}, table->type, kTableOffset);
  }
  const std::size_t bytes = kTableOffset + payload.size();
  auto out = b.Build(bytes);
  if (!payload.empty())
    std::memcpy(out.data() + (out.size() - bytes) + kTableOffset,
                payload.data(), payload.size());
  return out;
}

void Write(const std::filesystem::path& path,
           const std::vector<std::uint8_t>& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()),
          static_cast<std::streamsize>(bytes.size()));
  if (!f)
    throw std::runtime_error("write " + path.string());
}

std::vector<std::pair<std::string, std::string>> Link(std::string name) {
  return {{std::string(q::kPleTableFileKey), std::move(name)}};
}

struct Bound {
  bool ok{false};
  std::string error;
  q::ModelWeights w;
};

Bound Bind(const GgufReader& trunk, std::uint64_t min_rows = kRows) {
  Bound r;
  r.w.config.ple_head_dim = kDim;
  r.ok = q::BindPleTable(trunk, kDim, min_rows, &r.w.ple_table, &r.w.ple_file,
                         &r.error);
  return r;
}

Bound BindFile(const std::filesystem::path& model) {
  std::string error;
  auto trunk = GgufReader::OpenFile(model, &error);
  if (!trunk) {
    Bound r;
    r.error = "open: " + error;
    return r;
  }
  return Bind(*trunk);
}

/// Reads rows through OpenPleTable and compares them with the payload.
void CheckRows(const q::ModelWeights& w,
               std::span<const gufo::core::GgufMappedRegion> trunk,
               GgmlType type, const std::string& label) {
  std::string error;
  auto table = q::OpenPleTable(w, trunk, &error);
  Check(table != nullptr, label + ": OpenPleTable: " + error);
  if (!table)
    return;
  const std::vector<std::uint32_t> ids{15, 0, 7, 15};
  std::vector<float> got(ids.size() * kDim);
  Check(table->Read(ids, got), label + ": gather");
  const auto decode = q::Fp8gRowDecoder(kDim, kScale);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::vector<float> want(kDim);
    if (type == GgmlType::kFP8G) {
      std::vector<std::uint8_t> codes(kDim);
      for (std::uint32_t c = 0; c < kDim; ++c)
        codes[c] = Code(ids[i], c);
      decode(codes.data(), ids[i], want.data());
    } else {
      for (std::uint32_t c = 0; c < kDim; ++c) {
        const std::uint32_t bits = std::uint32_t{Bf16(ids[i], c)} << 16;
        std::memcpy(&want[c], &bits, sizeof(float));
      }
    }
    Check(std::memcmp(want.data(), got.data() + i * kDim,
                      kDim * sizeof(float)) == 0,
          label + ": row " + std::to_string(ids[i]));
  }
}

bool Contains(const std::string& s, std::string_view part) {
  return s.find(part) != std::string::npos;
}

void TestInModel(const std::filesystem::path& dir) {
  for (GgmlType type : {GgmlType::kFP8G, GgmlType::kBF16}) {
    const auto path = dir / "in-model.gguf";
    Write(path, Gguf("qwen4exp", {}, TableSpec{type}));
    std::string error;
    auto trunk = GgufReader::OpenFile(path, &error);
    Check(trunk != nullptr, error);
    auto r = Bind(*trunk);
    const std::string label =
        "in model " + std::string(gufo::core::ToString(type));
    Check(r.ok, label + ": " + r.error);
    Check(r.w.ple_file == nullptr, label + ": no side file");
    Check(r.w.ple_table.type == type && r.w.ple_table.rows == kRows,
          label + ": type and rows");
    Check(r.w.PleTableRegions(trunk->GetMappedRegions()).data() ==
              trunk->GetMappedRegions().data(),
          label + ": trunk regions");
    if (r.ok)
      CheckRows(r.w, trunk->GetMappedRegions(), type, label);
  }
}

void TestSideFile(const std::filesystem::path& dir) {
  for (GgmlType type : {GgmlType::kFP8G, GgmlType::kBF16}) {
    const std::string label =
        "side file " + std::string(gufo::core::ToString(type));
    Write(dir / "m.gguf", Gguf("qwen4exp", Link("m-ple.gguf"), std::nullopt));
    Write(dir / "m-ple.gguf", Gguf("qwen4exp", {}, TableSpec{type, kRows + 3}));
    std::string error;
    auto trunk = GgufReader::OpenFile(dir / "m.gguf", &error);
    Check(trunk != nullptr, error);
    std::filesystem::path path;
    Check(q::PleTableFilePath(*trunk, &path, &error) &&
              path == dir / "m-ple.gguf",
          label + ": path " + path.string());
    auto r = Bind(*trunk);
    Check(r.ok, label + ": " + r.error);
    Check(r.w.ple_file != nullptr, label + ": side reader kept");
    if (!r.ok || r.w.ple_file == nullptr)
      continue;
    // Padded rows past the hashed range are kept, as in the model.
    Check(r.w.ple_table.type == type && r.w.ple_table.rows == kRows + 3,
          label + ": type and rows");
    const auto side = r.w.ple_file->GetMappedRegions();
    Check(r.w.PleTableRegions(trunk->GetMappedRegions()).data() == side.data(),
          label + ": side regions");
    const auto base = static_cast<const std::uint8_t*>(side[0].data);
    Check(static_cast<const std::uint8_t*>(r.w.ple_table.data) ==
              base + r.w.ple_table.file_offset,
          label + ": offset in the side file");
    // The reader outlives the trunk reader and this function's handles.
    trunk.reset();
    CheckRows(r.w, {}, type, label);
  }
}

void TestRelativeModelPath(const std::filesystem::path& dir) {
  Write(dir / "rel.gguf", Gguf("qwen4exp", Link("rel-ple.gguf"), std::nullopt));
  Write(dir / "rel-ple.gguf", Gguf("qwen4exp", {}, TableSpec{}));
  const auto cwd = std::filesystem::current_path();
  std::filesystem::current_path(dir);
  auto r = BindFile("rel.gguf");
  std::filesystem::current_path(cwd);
  Check(r.ok && r.w.ple_file != nullptr, "relative model path: " + r.error);
}

void TestRefusals(const std::filesystem::path& dir) {
  struct Case {
    std::string label;
    std::vector<std::pair<std::string, std::string>> link;
    std::optional<TableSpec> in_model;
    std::optional<std::vector<std::uint8_t>> side;  // as m-ple.gguf
    std::string_view expect;
  };
  const std::vector<Case> cases = {
      {"missing side file", Link("absent.gguf"), std::nullopt, std::nullopt,
       "cannot open the n-gram table file"},
      {"side file without the tensor", Link("m-ple.gguf"), std::nullopt,
       Gguf("qwen4exp", {}, std::nullopt), "is missing in the n-gram table"},
      {"side file of another architecture", Link("m-ple.gguf"), std::nullopt,
       Gguf("llama", {}, TableSpec{}), "has architecture 'llama'"},
      {"side file without an architecture", Link("m-ple.gguf"), std::nullopt,
       Gguf(std::nullopt, {}, TableSpec{}), "has architecture ''"},
      {"tensor in both files", Link("m-ple.gguf"), TableSpec{},
       Gguf("qwen4exp", {}, TableSpec{}), "is in both the model and"},
      {"side table too short", Link("m-ple.gguf"), std::nullopt,
       Gguf("qwen4exp", {}, TableSpec{GgmlType::kFP8G, kRows - 1}),
       "is missing or too short in the n-gram table"},
      {"side table in a refused format", Link("m-ple.gguf"), std::nullopt,
       Gguf("qwen4exp", {}, TableSpec{GgmlType::kF16}), "unsupported format"},
      {"no table and no key",
       {},
       std::nullopt,
       std::nullopt,
       "is missing or too short"},
      {"parent directory", Link("../m-ple.gguf"), std::nullopt, std::nullopt,
       "must be a plain file name"},
      {"absolute path", Link((dir / "m-ple.gguf").string()), std::nullopt,
       std::nullopt, "must be a plain file name"},
      {"subdirectory", Link("sub/m-ple.gguf"), std::nullopt, std::nullopt,
       "must be a plain file name"},
      {"backslash", Link("sub\\m-ple.gguf"), std::nullopt, std::nullopt,
       "must be a plain file name"},
      {"dot dot", Link(".."), std::nullopt, std::nullopt,
       "must be a plain file name"},
      {"dot", Link("."), std::nullopt, std::nullopt,
       "must be a plain file name"},
      {"empty name", Link(""), std::nullopt, std::nullopt,
       "must be a plain file name"},
  };
  for (const auto& c : cases) {
    std::filesystem::remove(dir / "m-ple.gguf");
    Write(dir / "m.gguf", Gguf("qwen4exp", c.link, c.in_model));
    if (c.side)
      Write(dir / "m-ple.gguf", *c.side);
    auto r = BindFile(dir / "m.gguf");
    Check(!r.ok && Contains(r.error, c.expect),
          c.label + ": got '" + r.error + "'");
    Check(r.w.ple_file == nullptr && r.w.ple_table.data == nullptr,
          c.label + ": nothing bound");
  }
  {
    Write(dir / "m.gguf", Gguf("qwen4exp", {}, std::nullopt, 7U));
    auto r = BindFile(dir / "m.gguf");
    Check(!r.ok && Contains(r.error, "must be a string"),
          "key not a string: got '" + r.error + "'");
  }
  {
    // A model parsed from memory has no directory to resolve the name in.
    const auto bytes = Gguf("qwen4exp", Link("m-ple.gguf"), std::nullopt);
    std::string error;
    auto trunk = GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
    Check(trunk != nullptr, error);
    auto r = Bind(*trunk);
    Check(!r.ok && Contains(r.error, "not opened from a file"),
          "memory model: got '" + r.error + "'");
  }
}

}  // namespace

int main() {
  try {
    TemporaryDirectory dir("qwen4exp-ple-table-file");
    TestInModel(dir.path());
    TestSideFile(dir.path());
    TestRelativeModelPath(dir.path());
    TestRefusals(dir.path());
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "qwen4exp ple table file: ok\n";
  return 0;
}
