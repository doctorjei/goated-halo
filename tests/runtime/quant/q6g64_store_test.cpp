// Checks src/runtime/quant/q6g64_store against the public hgn-spec v1.1.0
// TEST-VECTORS.md (a q6g64 row) and the kQ6G64 size rule.

#include "src/runtime/quant/q6g64_store.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name.c_str());
  failures += ok ? 0 : 1;
}

}  // namespace

int main() {
  using gufo::core::GgmlType;
  namespace q = gufo::quant;
  std::string error;

  // q6g64: one row of 64; code of k is (37k + 11) mod 64, scale 1/32,
  // bias -1.
  const unsigned char q6row[64] = {
      0x0b, 0xa5, 0x4f, 0xe9, 0x83, 0x2d, 0xc7, 0x61, 0x0b, 0xa5, 0x4f,
      0xe9, 0x83, 0x2d, 0xc7, 0x61, 0x0b, 0xa5, 0x4f, 0xe9, 0x83, 0x2d,
      0xc7, 0x61, 0x0b, 0xa5, 0x4f, 0xe9, 0x83, 0x2d, 0xc7, 0x61, 0xdc,
      0x21, 0xb7, 0xd8, 0x21, 0x76, 0xc8, 0x2d, 0x76, 0x8b, 0x1d, 0x72,
      0x8b, 0xdc, 0x62, 0x87, 0x00, 0x28, 0x00, 0xbc, 0,    0,    0,
      0,    0,    0,    0,    0,    0,    0,    0,    0};
  float q6[64];
  Check(q::DecodeQ6g64(q6row, 64, 1, q6, &error, 1), "q6g64 decode runs");
  bool q6ok = true;
  for (int k = 0; k < 64; ++k) {
    q6ok = q6ok &&
           q6[k] == static_cast<float>((37 * k + 11) % 64) * 0.03125f - 1.0f;
  }
  Check(q6ok, "q6g64 row");

  // The f16 decode is the f32 decode rounded to f16.
  std::uint16_t q16[64];
  Check(q::DecodeQ6g64ToF16(q6row, 64, 1, q16, &error, 1),
        "q6g64 decode to f16 runs");
  bool f16ok = true;
  for (int k = 0; k < 64; ++k) {
    const auto h = static_cast<_Float16>(q6[k]);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    f16ok = f16ok && q16[k] == bits;
  }
  Check(f16ok, "q6g64 f16 decode equals the rounded f32 decode");

  // size rules
  Check(gufo::core::RowSizedEncodedBytes(GgmlType::kQ6G64, 320u * 10240u,
                                         320) == 10240u * 272u,
        "size q6g64 padded rows");
  Check(
      gufo::core::RowSizedEncodedBytes(GgmlType::kQ6G64, 100u * 64u, 100) == 0,
      "size q6g64 rejects K % 64");

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
