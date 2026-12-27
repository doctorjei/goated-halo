#include "src/runtime/quant/goat_format.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/tensor_format.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufReader;

int failures = 0;

void Expect(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

// Two experts with golden matrix `block` of `id`, with or without the metadata
// that names their signs.
void TestFile(std::uint32_t id, std::string_view name, std::size_t block,
              std::uint64_t cols, std::size_t row_bytes, bool rotated) {
  constexpr std::uint64_t kRows = 128;
  const std::size_t matrix = kRows * row_bytes;
  const std::size_t su = (2 * matrix + 31) / 32 * 32;
  const std::size_t sv = su + 2 * cols;
  gufo::test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddMetadataString("gufo.format." + std::to_string(id), name);
  if (rotated) {
    builder.AddMetadataUint32("rotation.version", 1);
    builder.AddMetadataStringArray("rotation.tensors", {"w"});
    builder.AddMetadataStringArray("rotation.transform",
                                   {"normalized-sylvester-walsh-hadamard"});
    builder.AddMetadataArray<std::uint32_t>(
        "rotation.input_block", gufo::core::GgufValueType::kUint32, {128});
    builder.AddMetadataArray<std::uint32_t>(
        "rotation.output_block", gufo::core::GgufValueType::kUint32, {128});
    builder.AddMetadataStringArray("rotation.input_signs", {"su"});
    builder.AddMetadataStringArray("rotation.output_signs", {"sv"});
  }
  builder.AddTensor("w", {cols, kRows, 2}, static_cast<GgmlType>(id), 0);
  builder.AddTensor("su", {cols}, GgmlType::kF16, su);
  builder.AddTensor("sv", {kRows}, GgmlType::kF16, sv);
  const std::size_t payload = sv + 2 * kRows;
  auto file = builder.Build(payload);

  // The golden block's bytes, from the registry.
  std::string error;
  auto reader = GgufReader::OpenMemory(file.data(), file.size(), &error);
  Expect(reader != nullptr, "the file opens: " + error);
  if (!reader)
    return;
  const auto* format = gufo::quant::FindTensorFormat(*reader, id);
  Expect(format != nullptr && format->name == name, "the format is found");
  if (format == nullptr)
    return;
  const std::string bad = gufo::quant::CheckTensorFormat(*format);
  Expect(bad.empty(), "the golden block decodes: " + bad);
  const auto& golden = format->golden[block];
  std::uint8_t* data = file.data() + file.size() - payload;
  std::memcpy(data, golden.data.data(), matrix);
  std::memcpy(data + matrix, golden.data.data(), matrix);
  std::memcpy(data + su, golden.sides[0].data(), 2 * cols);
  std::memcpy(data + sv, golden.sides[1].data(), 2 * kRows);
  reader = GgufReader::OpenMemory(file.data(), file.size(), &error);
  const auto tensor = gufo::quant::BindFormattedTensor(
      *reader, *reader->FindTensor("w"), error);
  Expect(tensor != nullptr, "the tensor binds: " + error);
  if (!tensor)
    return;
  std::vector<std::uint8_t> out(2 * kRows * cols * sizeof(float));
  const bool converted = gufo::quant::ConvertRows(
      *tensor, GgmlType::kF32, 0, 2 * kRows, out.data(), 2, error);
  Expect(converted == rotated, "only a rotated tensor decodes: " + error);
  if (!converted)
    return;
  const std::size_t half = out.size() / 2;
  Expect(std::memcmp(out.data(), golden.values.data(), half) == 0 &&
             std::memcmp(out.data() + half, golden.values.data(), half) == 0,
         "both experts have the golden values");
}

void TestGoat(std::uint32_t bits, std::uint32_t log2_group, const char* name,
              std::size_t row_bytes, std::size_t long_row_bytes, bool rotated) {
  const std::uint32_t id =
      gufo::quant::FormatId(gufo::quant::kGoatStream, bits, log2_group);
  TestFile(id, name, 0, 256, row_bytes, rotated);
  TestFile(id, name, 1, 384, long_row_bytes, rotated);
}

}  // namespace

int main() {
  gufo::quant::RegisterGoatFormats();
  for (const bool rotated : {true, false}) {
    // The second row of each ends in half a master block.
    TestGoat(4, 7, "Goat4s7", 135, 206, rotated);
    TestGoat(4, 6, "Goat4s6", 138, 209, rotated);
    TestGoat(4, 5, "Goat4s5", 144, 218, rotated);
    TestGoat(3, 7, "Goat3s7", 103, 158, rotated);
    TestGoat(3, 6, "Goat3s6", 106, 161, rotated);
    TestGoat(3, 5, "Goat3s5", 112, 170, rotated);
  }
  return failures == 0 ? 0 : 1;
}
