#include "src/runtime/quant/exl3_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ht4_store.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/tensor_format.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufReader;

constexpr std::uint64_t kCols = 256;
constexpr std::uint64_t kRows = 256;
constexpr std::size_t kBytes = kRows * kCols * 5 / 8;

int failures = 0;

void Expect(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

/// Value i of a tile is the codebook's for stream bits 5(i + 1) - 16 to
/// 5(i + 1) - 1, of words read from the top bit and closed in a circle.
float TileValue(const std::uint8_t* tile, unsigned i) {
  std::uint32_t state = 0;
  for (unsigned k = 0; k < 16; ++k) {
    const unsigned bit = (5 * (i + 1) - 16 + k + 1280) % 1280;
    std::uint32_t word = 0;
    std::memcpy(&word, tile + bit / 32 * 4, sizeof(word));
    state = state << 1 | (word >> (31 - bit % 32) & 1U);
  }
  return gufo::quant::HtCodebook(static_cast<std::uint16_t>(state));
}

// Random tiles against the definition: the decoded matrix, rotated back,
// holds each tile's values at their places: tiles by input, then output, and
// in a tile every eight values cover two outputs and four inputs.
void TestRandomTiles(const gufo::quant::TensorFormat& format) {
  std::vector<std::uint8_t> data(kBytes);
  std::uint32_t x = 1;
  for (auto& b : data) {
    x = x * 1664525U + 1013904223U;
    b = static_cast<std::uint8_t>(x >> 24);
  }
  std::vector<std::uint8_t> ones;
  for (std::size_t i = 0; i < kCols; ++i)
    ones.insert(ones.end(), {0x00, 0x3C});
  const std::vector<std::span<const std::uint8_t>> sides{ones, ones};
  std::vector<float> w(kRows * kCols);
  Expect(format.decode({data.data(), kRows, kCols, sides}, 0, kRows, w.data()),
         "random tiles decode");
  const auto transform = [&](bool rows) {
    for (std::size_t a = 0; a < kRows; ++a) {
      for (std::size_t b = 0; b < kCols; b += 128) {
        float v[128];
        for (std::size_t i = 0; i < 128; ++i)
          v[i] = rows ? w[(b + i) * kCols + a] : w[a * kCols + b + i];
        gufo::quant::Fwht128(v);
        for (std::size_t i = 0; i < 128; ++i)
          (rows ? w[(b + i) * kCols + a] : w[a * kCols + b + i]) = v[i];
      }
    }
  };
  transform(false);
  transform(true);
  constexpr std::size_t kRowTiles = kRows / 16;
  constexpr std::size_t kInput[8] = {0, 1, 8, 9, 0, 1, 8, 9};
  constexpr std::size_t kOutput[8] = {0, 0, 0, 0, 8, 8, 8, 8};
  float worst = 0.0F;
  for (std::size_t tile = 0; tile < kRows * kCols / 256; ++tile) {
    for (unsigned i = 0; i < 256; ++i) {
      const std::size_t r = tile % kRowTiles * 16 + kOutput[i % 8] + i / 32;
      const std::size_t c =
          tile / kRowTiles * 16 + kInput[i % 8] + i / 8 % 4 * 2;
      worst = std::max(worst, std::abs(w[r * kCols + c] / 128.0F -
                                       TileValue(&data[tile * 160], i)));
    }
  }
  Expect(worst < 1.0e-4F, "tile values: " + std::to_string(worst));
}

}  // namespace

int main() {
  gufo::quant::RegisterExl3Format();
  gufo::test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddMetadataString("gufo.format.20612", "EXL3-5b");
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
  builder.AddTensor("w", {kCols, kRows},
                    static_cast<GgmlType>(gufo::quant::kExl3b5), 0);
  builder.AddTensor("su", {kCols}, GgmlType::kF16, kBytes);
  builder.AddTensor("sv", {kRows}, GgmlType::kF16, kBytes + 2 * kCols);
  const std::size_t payload = kBytes + 2 * kCols + 2 * kRows;
  auto file = builder.Build(payload);
  std::string error;
  auto reader = GgufReader::OpenMemory(file.data(), file.size(), &error);
  Expect(reader != nullptr, "the file opens: " + error);
  const auto* format =
      reader ? gufo::quant::FindTensorFormat(*reader, gufo::quant::kExl3b5)
             : nullptr;
  Expect(format != nullptr, "the format is found");
  if (format == nullptr)
    return 1;
  const std::string bad = gufo::quant::CheckTensorFormat(*format);
  Expect(bad.empty(), "the golden block decodes: " + bad);
  TestRandomTiles(*format);

  const auto& golden = format->golden[0];
  std::uint8_t* data = file.data() + file.size() - payload;
  std::memcpy(data, golden.data.data(), kBytes);
  std::memcpy(data + kBytes, golden.sides[0].data(), 2 * kCols);
  std::memcpy(data + kBytes + 2 * kCols, golden.sides[1].data(), 2 * kRows);
  reader = GgufReader::OpenMemory(file.data(), file.size(), &error);
  const auto tensor = gufo::quant::BindFormattedTensor(
      *reader, *reader->FindTensor("w"), error);
  Expect(tensor != nullptr, "the tensor binds: " + error);
  std::vector<std::uint8_t> out(kRows * kCols * sizeof(float));
  Expect(tensor &&
             gufo::quant::ConvertRows(*tensor, GgmlType::kF32, 0, kRows,
                                      out.data(), 2, error) &&
             std::memcmp(out.data(), golden.values.data(), out.size()) == 0,
         "the file's tensor has the golden values: " + error);
  return failures == 0 ? 0 : 1;
}
