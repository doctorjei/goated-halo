#include "src/runtime/quant/k_quant_formats.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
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

}  // namespace

// A file needs no key for a GGML type, and its rows convert to the bytes that
// decoding and encoding them by hand gives.
int main() {
  gufo::quant::RegisterQ6KFormat();
  constexpr std::uint64_t kCols = 512;
  constexpr std::uint64_t kRows = 5;
  constexpr std::size_t kRowBytes = kCols / 256 * 210;
  gufo::test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddTensor("a.weight", {kCols, kRows}, GgmlType::kQ6_K, 0);
  auto file = builder.Build(kRows * kRowBytes);
  std::string error;
  const auto reader = GgufReader::OpenMemory(file.data(), file.size(), &error);
  Expect(reader != nullptr, "the file opens: " + error);
  if (!reader)
    return 1;
  const auto bound = gufo::quant::BindFormattedTensor(
      *reader, *reader->FindTensor("a.weight"), error);
  Expect(bound != nullptr, "the tensor binds: " + error);
  if (!bound)
    return 1;
  const std::string wrong = gufo::quant::CheckTensorFormat(*bound->format);
  Expect(wrong.empty(), wrong);

  auto* data = const_cast<std::uint8_t*>(bound->data.data());
  for (std::size_t i = 0; i < kRows * kRowBytes; ++i)
    data[i] = static_cast<std::uint8_t>((i + 1) * 2654435761U >> 13);
  for (std::size_t block = 0; block < kRows * 2; ++block)
    data[block * 210 + 209] = 0x1C;  // a small, finite scale
  constexpr std::size_t kQ8Row = kCols / 32 * 34;
  std::vector<std::uint8_t> got(kRows * kQ8Row);
  std::vector<std::uint8_t> want(kRows * kQ8Row);
  std::vector<float> values(kCols);
  for (std::size_t r = 0; r < kRows; ++r) {
    gufo::quant::DequantizeQ6_K(data + r * kRowBytes, values.data(), kCols);
    Expect(gufo::quant::EncodeQ8_0(values.data(), &want[r * kQ8Row], kCols),
           "the values fit Q8_0");
  }
  Expect(gufo::quant::ConvertRows(*bound, GgmlType::kQ8_0, 0, kRows, got.data(),
                                  2, error),
         "the rows convert: " + error);
  Expect(got == want, "the rows convert to the same Q8_0 bytes");

  data[209] = 0x7C;  // an infinite scale
  Expect(!gufo::quant::ConvertRows(*bound, GgmlType::kQ8_0, 0, 1, got.data(), 1,
                                   error),
         "a weight that is not finite is refused");
  return failures == 0 ? 0 : 1;
}
