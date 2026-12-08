// Checks src/runtime/quant/q6g64_store against the public hgn-spec v1.1.0
// TEST-VECTORS.md (a q6g64 row) and the kQ6G64 size rule, and the encoder
// by round trips.

#include "src/runtime/quant/q6g64_store.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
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

  // Encoder: an on-grid row (f16-exact scale and bias, codes spanning 0..63
  // in each group) comes back exactly.
  {
    std::vector<float> w(128);
    for (int i = 0; i < 128; ++i) {
      const int code = i % 64 == 0 ? 0 : i % 64 == 1 ? 63 : (37 * i + 5) % 64;
      w[i] = i < 64 ? static_cast<float>(code) * 0.03125F - 1.0F
                    : static_cast<float>(code) * 0.75F + 2.5F;
    }
    std::vector<unsigned char> p(112);
    std::vector<float> back(128);
    Check(q::EncodeQ6g64(w.data(), 128, 1, p.data(), &error, 1) &&
              q::DecodeQ6g64(p.data(), 128, 1, back.data(), &error, 1) &&
              back == w,
          "q6g64 encode of an on-grid row is exact");
  }

  // A pseudo-random 8 x 320 matrix (padded rows) with per-row scales and an
  // outlier. Measured relative squared error 5.7e-4; bound 2e-3.
  {
    constexpr std::uint64_t kRows = 8;
    constexpr std::uint64_t kCols = 320;
    constexpr std::size_t kRowBytes = 272;
    std::vector<float> w(kRows * kCols);
    std::uint32_t x = 12345;
    for (std::size_t r = 0; r < kRows; ++r) {
      for (std::size_t c = 0; c < kCols; ++c) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>(x >> 8) / 16777216.0F - 0.5F;
        w[r * kCols + c] = u * static_cast<float>(1u << r) * 0.01F;
      }
    }
    w[3 * kCols + 100] = 5.0F;
    std::vector<unsigned char> p1(kRows * kRowBytes, 0xAA);
    std::vector<unsigned char> p4(kRows * kRowBytes, 0x55);
    std::vector<float> back(kRows * kCols);
    Check(q::EncodeQ6g64(w.data(), kCols, kRows, p1.data(), &error, 1) &&
              q::EncodeQ6g64(w.data(), kCols, kRows, p4.data(), &error, 4),
          "q6g64 encode runs");
    Check(p1 == p4, "q6g64 encode does not depend on the thread count");
    bool pad = true;
    for (std::size_t r = 0; r < kRows; ++r)
      for (std::size_t b = 13 * kCols / 16; b < kRowBytes; ++b)
        pad = pad && p1[r * kRowBytes + b] == 0;
    Check(pad, "q6g64 encode zeroes the row padding");
    Check(q::DecodeQ6g64(p1.data(), kCols, kRows, back.data(), &error, 1),
          "q6g64 decode of the encoded matrix runs");
    double err = 0.0;
    double ref = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      err += (back[i] - w[i]) * static_cast<double>(back[i] - w[i]);
      ref += w[i] * static_cast<double>(w[i]);
    }
    std::printf("q6g64 round-trip relative squared error %.3g\n", err / ref);
    Check(err / ref < 2e-3, "q6g64 encode round trip");
    Check(!q::EncodeQ6g64(w.data(), 100, 1, p1.data(), &error, 1),
          "q6g64 encode refuses K % 64");
    w[3] = std::nanf("");
    Check(!q::EncodeQ6g64(w.data(), 64, 1, p1.data(), &error, 1),
          "q6g64 encode refuses NaN");
  }

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
