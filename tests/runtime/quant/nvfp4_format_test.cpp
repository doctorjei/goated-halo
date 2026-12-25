#include "src/runtime/quant/nvfp4_format.hpp"

#include <cstdint>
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

// GGML's own id: a file uses it without declaring the format.
void TestUndeclaredFile() {
  gufo::test_fixture::GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "custom");
  builder.AddTensor("a.weight", {640, 3},
                    static_cast<GgmlType>(gufo::quant::kNvfp4Id), 0);
  auto binary = builder.Build(1088);
  std::string error;
  auto reader = GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, "the file opens: " + error);
  if (!reader)
    return;
  const auto& tensor = *reader->FindTensor("a.weight");
  Expect(tensor.size_bytes == 3 * 640 / 64 * 36, "the tensor is sized");
  const auto bound = gufo::quant::BindFormattedTensor(*reader, tensor, error);
  Expect(bound != nullptr, "the tensor binds: " + error);
  if (!bound)
    return;
  Expect(bound->format->rotation_block == 0, "it is stored as it is");
  // The builder fills payloads with 0xAB, no unsigned scale.
  std::vector<std::uint8_t> out(std::size_t{640} * sizeof(float));
  Expect(!gufo::quant::ConvertRows(*bound, GgmlType::kF32, 0, 1, out.data(), 1,
                                   error),
         "a scale with a sign is refused");
}

}  // namespace

int main() {
  gufo::quant::RegisterNvfp4Format();
  gufo::test_fixture::GgufBuilder builder;
  auto binary = builder.Build();
  std::string error;
  const auto reader =
      GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  const auto* format =
      reader ? gufo::quant::FindTensorFormat(*reader, gufo::quant::kNvfp4Id)
             : nullptr;
  Expect(format != nullptr, "the format is registered");
  if (format != nullptr) {
    const std::string wrong = gufo::quant::CheckTensorFormat(*format);
    Expect(wrong.empty(), wrong);
  }
  TestUndeclaredFile();
  return failures == 0 ? 0 : 1;
}
