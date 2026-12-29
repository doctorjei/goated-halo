#include "src/runtime/quant/tensor_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/format_ids.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufReader;
using gufo::quant::TensorFormat;
using gufo::quant::TensorFormatMatrix;
using gufo::test_fixture::GgufBuilder;

int failures = 0;

void Expect(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

// Rows of 4-bit codes, scaled by one float from the "<tensor>.scale" tensor.
bool DecodeNibbles(const TensorFormatMatrix& m, std::uint64_t first_row,
                   std::uint64_t rows, float* out) noexcept {
  if (m.sides.size() != 1 || m.sides[0].size() != sizeof(float))
    return false;
  float scale = 0.0F;
  std::memcpy(&scale, m.sides[0].data(), sizeof(scale));
  const std::uint8_t* in = m.data + first_row * m.cols / 2;
  for (std::uint64_t i = 0; i < rows * m.cols; ++i)
    out[i] = scale * static_cast<float>((in[i / 2] >> (i % 2 * 4)) & 0xF);
  return true;
}

// The same codes stored column by column: only a whole matrix decodes.
bool DecodeColumns(const TensorFormatMatrix& m, std::uint64_t first_row,
                   std::uint64_t rows, float* out) noexcept {
  if (first_row != 0 || rows != m.rows)
    return false;
  for (std::uint64_t r = 0; r < m.rows; ++r) {
    for (std::uint64_t c = 0; c < m.cols; ++c) {
      const std::uint64_t i = c * m.rows + r;
      out[r * m.cols + c] =
          static_cast<float>((m.data[i / 2] >> (i % 2 * 4)) & 0xF);
    }
  }
  return true;
}

std::vector<std::uint8_t> Bytes(float value) {
  std::vector<std::uint8_t> bytes(sizeof(value));
  std::memcpy(bytes.data(), &value, sizeof(value));
  return bytes;
}

TensorFormat Nibbles() {
  return {.id = 200,
          .name = "nibbles",
          .block_cols = 4,
          .block_bytes = 2,
          .sides =
              [](const GgufReader&, const gufo::core::GgufTensorInfo& tensor) {
                return std::vector<std::string>{std::string(tensor.name) +
                                                ".scale"};
              },
          .decode = DecodeNibbles,
          .golden = {{.rows = 2,
                      .cols = 4,
                      .data = {0x10, 0x32, 0x54, 0x76},
                      .sides = {Bytes(0.5F)},
                      .values = {0, 0.5F, 1, 1.5F, 2, 2.5F, 3, 3.5F}}}};
}

TensorFormat Columns() {
  return {.id = 201,
          .name = "columns",
          .block_cols = 2,
          .block_bytes = 1,
          .row_group = 0,
          .decode = DecodeColumns,
          .golden = {{.rows = 2,
                      .cols = 2,
                      .data = {0x10, 0x32},
                      .sides = {},
                      .values = {0, 2, 1, 3}}}};
}

std::vector<std::uint8_t> File(std::string_view declared) {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  if (!declared.empty())
    builder.AddMetadataString("gufo.format.200", declared);
  // 6 bytes at 0 with a tensor after a gap: a sized tensor keeps its extent.
  builder.AddTensor("a.weight", {4, 3}, static_cast<GgmlType>(200), 0);
  builder.AddTensor("b.weight", {8}, GgmlType::kF32, 64);
  return builder.Build(96);
}

void TestRegistration() {
  const auto rejects = [](auto change, std::string_view what) {
    auto format = Nibbles();
    change(format);
    try {
      gufo::quant::RegisterTensorFormat(format);
      Expect(false, what);
    } catch (const std::invalid_argument&) {
    }
  };
  rejects([](auto& f) { f.name.clear(); }, "a format needs a name");
  rejects([](auto& f) { f.id = 8; }, "a core type cannot be replaced");
  rejects(
      [](auto& f) {
        f.id = 14;
        f.name = "Q6_K";
        f.ggml_id = true;
      },
      "a core type keeps its layout");
  rejects([](auto& f) { f.id = 65536; }, "an id must fit GGUF's 16 bits");
  rejects([](auto& f) { f.id = gufo::quant::kExl3b5; },
          "an assigned id keeps its name");
  rejects([](auto& f) { f.block_bytes = 0; }, "a format needs a block size");
  rejects([](auto& f) { f.tail_cols = 4, f.tail_bytes = 1; },
          "a row tail is shorter than a block");
  rejects([](auto& f) { f.tail_cols = 2; }, "a row tail needs its bytes");
  auto tailed = Nibbles();
  tailed.tail_cols = 2;
  tailed.tail_bytes = 1;
  Expect(gufo::quant::TensorFormatBytes(tailed, 20, 10) == 10 &&
             gufo::quant::TensorFormatBytes(tailed, 16, 8) == 8 &&
             gufo::quant::TensorFormatBytes(tailed, 18, 9) == 0 &&
             gufo::quant::TensorFormatBytes(Nibbles(), 20, 10) == 0,
         "a row may end in the format's tail");
  rejects([](auto& f) { f.decode = nullptr; }, "a format needs a decoder");
  rejects([](auto& f) { f.golden.clear(); }, "a format needs a golden block");
}

void TestReader() {
  const auto declared = File("nibbles");
  std::string error;
  Expect(!GgufReader::OpenMemory(declared.data(), declared.size(), &error),
         "an unregistered format is unsized");
  gufo::quant::RegisterTensorFormat(Nibbles());
  gufo::quant::RegisterTensorFormat(Columns());
  // Every registry instance repeats its registrations.
  gufo::quant::RegisterTensorFormat(Nibbles());

  const auto reader =
      GgufReader::OpenMemory(declared.data(), declared.size(), &error);
  Expect(reader != nullptr, "a declared format opens: " + error);
  if (reader) {
    const auto* a = reader->FindTensor("a.weight");
    Expect(a && a->sized && a->size_bytes == 6, "it has its exact size");
    const auto* format = gufo::quant::FindTensorFormat(*reader, 200);
    Expect(format && format->name == "nibbles", "its format is found");
    Expect(format && a &&
               format->sides(*reader, *a) ==
                   std::vector<std::string>{"a.weight.scale"},
           "it names its side tensors");
    Expect(gufo::quant::FindTensorFormat(*reader, 201) != nullptr,
           "a registered format the file does not name is found");
  }
  const auto unnamed = File("");
  const auto unnamed_reader =
      GgufReader::OpenMemory(unnamed.data(), unnamed.size(), &error);
  Expect(unnamed_reader != nullptr,
         "the id alone selects a registered format: " + error);
  const auto other = File("other");
  Expect(!GgufReader::OpenMemory(other.data(), other.size(), &error),
         "a file naming another format is refused");
}

void TestSizes() {
  const auto nibbles = Nibbles();
  using gufo::quant::TensorFormatBytes;
  Expect(TensorFormatBytes(nibbles, 24, 8) == 12, "whole blocks are sized");
  Expect(TensorFormatBytes(nibbles, 18, 6) == 0, "a row is whole blocks");
  Expect(TensorFormatBytes(nibbles, 0, 4) == 0, "an empty tensor has no size");
  Expect(TensorFormatBytes(nibbles, ~std::uint64_t{0} - 3, 4) == 0 ||
             sizeof(std::size_t) == 8,
         "a size past the address space is refused");
  auto grouped = nibbles;
  grouped.row_group = 2;
  Expect(TensorFormatBytes(grouped, 12, 4) == 0 &&
             TensorFormatBytes(grouped, 16, 4) == 8,
         "a tensor is whole row groups");
}

void TestGolden() {
  using gufo::quant::CheckTensorFormat;
  Expect(CheckTensorFormat(Nibbles()).empty(), "row format matches");
  Expect(CheckTensorFormat(Columns()).empty(), "matrix format matches");
  auto wrong = Nibbles();
  wrong.golden[0].values[5] = 2.25F;
  Expect(!CheckTensorFormat(wrong).empty(), "another value is reported");
  wrong = Nibbles();
  wrong.golden[0].sides.clear();
  Expect(!CheckTensorFormat(wrong).empty(), "a missing side is reported");
  wrong = Nibbles();
  wrong.golden[0].data.pop_back();
  Expect(!CheckTensorFormat(wrong).empty(), "a short block is reported");
}

std::vector<float> Floats(const std::vector<std::uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// Two matrices of 100 rows of 32 weights, by rows and by whole matrices.
void TestConversion() {
  using gufo::quant::ConvertRows;
  constexpr std::size_t kCols = 32;
  constexpr std::size_t kRows = 100;
  constexpr std::size_t kMatrixBytes = kCols * kRows / 2;
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddMetadataString("gufo.format.200", "nibbles");
  builder.AddMetadataString("gufo.format.201", "columns");
  builder.AddTensor("n", {kCols, kRows, 2}, static_cast<GgmlType>(200), 0);
  builder.AddTensor("n.scale", {1}, GgmlType::kF32, 3200);
  builder.AddTensor("c", {kCols, kRows, 2}, static_cast<GgmlType>(201), 3232);
  builder.AddTensor("lone", {kCols, 2}, static_cast<GgmlType>(200), 6432);
  builder.AddTensor("plain", {kCols}, GgmlType::kF32, 6464);
  auto bytes = builder.Build(6592);
  std::uint8_t* payload = bytes.data() + bytes.size() - 6592;
  for (std::size_t i = 0; i < 6432; ++i)
    payload[i] = static_cast<std::uint8_t>(i * 37 + i / 251);
  const float scale = 0.25F;
  std::memcpy(payload + 3200, &scale, sizeof(scale));

  std::string error;
  const auto reader =
      GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Expect(reader != nullptr, "the converted file opens: " + error);
  if (!reader)
    return;
  const auto bind = [&](std::string_view name) {
    return gufo::quant::BindFormattedTensor(*reader, *reader->FindTensor(name),
                                            error);
  };
  Expect(!bind("plain") && error.empty(), "a core type is left alone");
  Expect(!bind("lone") && error.find("lone.scale") != std::string::npos,
         "a missing side tensor is named: " + error);

  for (const std::string_view name : {"n", "c"}) {
    const auto tensor = bind(name);
    Expect(tensor != nullptr, "it binds: " + error);
    if (!tensor)
      continue;
    std::vector<float> expected(2 * kRows * kCols);
    for (std::size_t m = 0; m < 2; ++m) {
      const std::uint8_t* in = tensor->data.data() + m * kMatrixBytes;
      for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < kCols; ++c) {
          const std::size_t i = name == "n" ? r * kCols + c : c * kRows + r;
          const int code = (in[i / 2] >> (i % 2 * 4)) & 0xF;
          expected[(m * kRows + r) * kCols + c] =
              static_cast<float>(code) * (name == "n" ? scale : 1.0F);
        }
      }
    }
    // All rows, then a run that starts and ends inside a matrix and a unit.
    for (const auto& [first, rows] :
         {std::pair<std::size_t, std::size_t>{0, 2 * kRows}, {70, 90}}) {
      for (const std::size_t threads : {1, 5}) {
        std::vector<std::uint8_t> f32(rows * kCols * sizeof(float));
        Expect(ConvertRows(*tensor, GgmlType::kF32, first, rows, f32.data(),
                           threads, error),
               "rows convert to F32: " + error);
        const auto begin = expected.begin() + first * kCols;
        Expect(Floats(f32) == std::vector<float>(begin, begin + rows * kCols),
               "F32 rows are the decoded values");
        std::vector<std::uint8_t> q8(rows * 34);
        std::vector<std::uint8_t> direct(rows * 34);
        Expect(ConvertRows(*tensor, GgmlType::kQ8_0, first, rows, q8.data(),
                           threads, error),
               "rows convert to Q8_0: " + error);
        gufo::quant::EncodeQ8_0(&*begin, direct.data(), rows * kCols);
        Expect(q8 == direct, "Q8_0 rows encode the decoded values");
      }
    }
    std::vector<std::uint8_t> out(kCols * sizeof(float));
    Expect(!ConvertRows(*tensor, GgmlType::kF32, 2 * kRows, 1, out.data(), 1,
                        error),
           "rows past the tensor are refused");
    Expect(!ConvertRows(*tensor, GgmlType::kQ6_K, 0, 1, out.data(), 1, error),
           "only Q8_0 and F32 are targets");
  }

  const float infinite = std::numeric_limits<float>::infinity();
  std::memcpy(payload + 3200, &infinite, sizeof(infinite));
  std::vector<std::uint8_t> q8(2 * kRows * 34);
  Expect(!ConvertRows(*bind("n"), GgmlType::kQ8_0, 0, 2 * kRows, q8.data(), 3,
                      error) &&
             error.find("Q8_0 cannot hold") != std::string::npos,
         "a value Q8_0 cannot hold is refused");
}

}  // namespace

int main() {
  TestRegistration();
  TestSizes();
  TestGolden();
  TestReader();
  TestConversion();
  return failures == 0 ? 0 : 1;
}
