#include "src/runtime/quant/rotation_metadata.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufValueType;
using gufo::quant::ReadRotationMetadata;
using gufo::quant::RotationRecords;

constexpr std::uint64_t kCols = 256;
constexpr std::uint64_t kRows = 128;

void Expect(bool ok, std::string_view message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

/// One rotated tensor `w.weight` [kCols, kRows] with its sign tensors; each
/// field is the value written to the matching rotation.* key.
struct Spec {
  std::uint32_t version{1};
  std::vector<std::string_view> tensors{"w.weight"};
  std::vector<std::string_view> transform{
      "normalized-sylvester-walsh-hadamard"};
  std::vector<std::uint32_t> input_block{128};
  std::vector<std::uint32_t> output_block{128};
  std::vector<std::string_view> input_signs{"w_rot.su"};
  std::vector<std::string_view> output_signs{"w_rot.sv"};
  std::uint16_t sign{0xBC00};  ///< f16 bits of every sign value.
  std::uint64_t su_length{kCols};
  /// Adds more metadata.
  std::function<void(gufo::test_fixture::GgufBuilder&)> extra;
};

struct Result {
  std::optional<RotationRecords> records;
  std::string error;
};

Result Read(const Spec& s) {
  gufo::test_fixture::GgufBuilder b;
  b.AddMetadataUint32("rotation.version", s.version);
  b.AddMetadataStringArray("rotation.tensors", s.tensors);
  b.AddMetadataStringArray("rotation.transform", s.transform);
  b.AddMetadataArray("rotation.input_block", GgufValueType::kUint32,
                     s.input_block);
  b.AddMetadataArray("rotation.output_block", GgufValueType::kUint32,
                     s.output_block);
  b.AddMetadataStringArray("rotation.input_signs", s.input_signs);
  b.AddMetadataStringArray("rotation.output_signs", s.output_signs);
  if (s.extra)
    s.extra(b);
  const std::uint64_t su_offset = kCols * kRows * 2;
  b.AddTensor("w.weight", {kCols, kRows}, GgmlType::kF16, 0);
  b.AddTensor("w_rot.su", {s.su_length}, GgmlType::kF16, su_offset);
  b.AddTensor("w_rot.sv", {kRows}, GgmlType::kF16, su_offset + 1024);
  auto binary = b.Build();
  Result r;
  auto reader = gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(),
                                                   &r.error);
  Expect(reader != nullptr, r.error);
  // The builder fills payloads with 0xAB; write the sign values.
  for (const char* name : {"w_rot.su", "w_rot.sv"}) {
    const auto* info = reader->FindTensor(name);
    auto* data =
        const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(info->data));
    for (std::uint64_t i = 0; i < info->dimensions[0]; ++i)
      std::memcpy(data + 2 * i, &s.sign, 2);
  }
  r.records = ReadRotationMetadata(*reader, &r.error);
  return r;
}

void ExpectRefused(const Spec& s, std::string_view needle,
                   std::string_view what) {
  const Result r = Read(s);
  Expect(!r.records.has_value(), std::string(what) + ": accepted");
  Expect(r.error.find(needle) != std::string::npos,
         std::string(what) + ": error '" + r.error + "' lacks '" +
             std::string(needle) + "'");
}

void TestNoKeys() {
  gufo::test_fixture::GgufBuilder b;
  b.AddTensor("w.weight", {kCols, kRows}, GgmlType::kF16, 0);
  auto binary = b.Build();
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  const auto records = ReadRotationMetadata(*reader, &error);
  Expect(records.has_value() && records->empty(), "no rotation.* keys");
}

void TestGood() {
  // +1, -1, and a scaled sign (-0.0195, as EXL3 output vectors carry).
  for (const std::uint16_t sign :
       {std::uint16_t{0x3C00}, std::uint16_t{0xBC00}, std::uint16_t{0xA4FF}}) {
    Spec s;
    s.sign = sign;
    const Result r = Read(s);
    Expect(r.records.has_value(), "good record refused: " + r.error);
    Expect(r.records->size() == 1, "one record");
    const auto it = r.records->find(std::string_view("w.weight"));
    Expect(it != r.records->end(), "record of w.weight");
    const auto& rec = it->second;
    Expect(rec.transform == gufo::quant::RotationTransform::kWalshHadamard &&
               rec.input.block == 128 && rec.output.block == 128 &&
               rec.input.signs == "w_rot.su" && rec.output.signs == "w_rot.sv",
           "record fields");
  }
  // Smaller power-of-two blocks are valid metadata; the model decides what it
  // runs.
  Spec s;
  s.input_block = {64};
  s.output_block = {32};
  const Result r = Read(s);
  Expect(r.records.has_value() && r.records->at("w.weight").input.block == 64 &&
             r.records->at("w.weight").output.block == 32,
         "blocks 64 and 32: " + r.error);
}

void TestRefused() {
  Spec s;
  s.version = 2;
  ExpectRefused(s, "rotation.version 2 is unknown", "version 2");

  s = {};
  s.transform = {"fourier"};
  ExpectRefused(s, "unknown rotation transform 'fourier'", "transform");

  s = {};
  s.input_block = {96};
  ExpectRefused(s, "not a power of two", "block 96");

  s = {};
  s.output_block = {256};
  ExpectRefused(s, "does not divide its length 128", "block 256 on 128 rows");

  s = {};
  s.su_length = 128;
  ExpectRefused(s, "must be f16 [256]", "sign tensor length");

  s = {};
  s.sign = 0x7E00;  // NaN
  ExpectRefused(s, "is not finite", "diagonal value NaN");

  s = {};
  s.sign = 0x7C00;  // +inf
  ExpectRefused(s, "is not finite", "diagonal value inf");

  s = {};
  s.input_signs = {"w_rot.missing"};
  ExpectRefused(s, "not in the file", "missing sign tensor");

  s = {};
  s.tensors = {"x.weight"};
  ExpectRefused(s, "x.weight, which is not in the file", "missing tensor");

  s = {};
  s.tensors = {"w.weight", "w.weight"};
  s.transform.resize(2, s.transform[0]);
  s.input_block.resize(2, 128);
  s.output_block.resize(2, 128);
  s.input_signs.resize(2, s.input_signs[0]);
  s.output_signs.resize(2, s.output_signs[0]);
  ExpectRefused(s, "more than one rotation record", "duplicate tensor");

  s = {};
  s.output_signs = {};
  ExpectRefused(s, "rotation.output_signs must be an array of 1",
                "short parallel array");

  s = {};
  s.input_block = {0};
  s.output_block = {0};
  s.input_signs = {""};
  s.output_signs = {""};
  ExpectRefused(s, "rotates neither side", "both sides 0");

  s = {};
  s.output_block = {0};
  ExpectRefused(s, "has block 0 but signs", "signs on an absent side");
}

// Prism-style records are recognized and refused, never skipped.
void TestPrismStyle() {
  Spec s;
  s.input_signs = {"identity"};
  s.output_block = {0};
  s.output_signs = {""};
  ExpectRefused(s, "not supported yet", "identity signs");

  s = {};
  s.output_block = {0};
  s.output_signs = {""};
  ExpectRefused(s, "rotates only its input side, which is not supported yet",
                "input-only record");

  s = {};
  s.input_signs = {"shared"};
  ExpectRefused(s, "no rotation.shared_sign_widths", "shared without table");

  s = {};
  s.input_signs = {"shared"};
  s.extra = [](auto& b) {
    b.AddMetadataInt32Array("rotation.shared_sign_widths", {2});
    b.AddMetadataInt32Array("rotation.shared_sign_values", {1, -1});
  };
  ExpectRefused(s, "not supported yet", "shared signs");

  s = {};
  s.extra = [](auto& b) {
    b.AddMetadataInt32Array("rotation.shared_sign_widths", {2});
    b.AddMetadataInt32Array("rotation.shared_sign_values", {1, 0});
  };
  ExpectRefused(s, "other than +-1", "shared sign value 0");

  s = {};
  s.extra = [](auto& b) {
    b.AddMetadataStringArray("rotation.lookup_inverse", {"w.weight"});
  };
  ExpectRefused(s, "rotation.lookup_inverse, which is not supported yet",
                "lookup_inverse");

  // Keys without a version are refused, not skipped.
  gufo::test_fixture::GgufBuilder b;
  b.AddMetadataStringArray("rotation.lookup_inverse", {"w.weight"});
  b.AddTensor("w.weight", {kCols, kRows}, GgmlType::kF16, 0);
  auto binary = b.Build();
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  Expect(!ReadRotationMetadata(*reader, &error).has_value() &&
             error.find("no unsigned rotation.version") != std::string::npos,
         "keys without a version: " + error);
}

}  // namespace

int main() {
  TestNoKeys();
  TestGood();
  TestRefused();
  TestPrismStyle();
  return 0;
}
