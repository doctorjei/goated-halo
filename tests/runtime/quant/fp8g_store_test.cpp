// Checks src/runtime/quant/fp8g_store against the fp8 encoding of the public
// hgn-spec v1.1.0 STORAGE.md, the kFP8G size rule, an encode round trip and
// the pieces a chunked encoder builds a payload from.

#include "src/runtime/quant/fp8g_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name.c_str());
  failures += ok ? 0 : 1;
}

// A payload built as tools/convert/encode_fp8g.cpp builds it: the largest
// |v| over every piece, then each piece's codes, then the trailer.
std::vector<std::uint8_t> EncodeInPieces(const std::vector<float>& w,
                                         std::uint64_t piece) {
  namespace q = gufo::quant;
  float amax = 0.0F;
  for (float v : w)
    amax = std::fmax(amax, std::fabs(v));
  const float scale = q::Fp8gScale(amax);
  std::vector<std::uint8_t> payload(
      gufo::core::EncodedSizeBytes(gufo::core::GgmlType::kFP8G, w.size()),
      0xAA);
  std::string error;
  for (std::uint64_t i = 0; i < w.size(); i += piece) {
    const std::uint64_t n = std::min<std::uint64_t>(piece, w.size() - i);
    if (!q::EncodeFp8gCodes(w.data() + i, n, scale, payload.data() + i, &error))
      return {};
  }
  q::Fp8gTrailer(w.size(), scale, payload.data() + w.size());
  return payload;
}

float ScaleOf(const std::vector<std::uint8_t>& payload) {
  float scale = 0.0F;
  std::memcpy(&scale, payload.data() + payload.size() - sizeof(scale),
              sizeof(scale));
  return scale;
}

}  // namespace

int main() {
  using gufo::core::GgmlType;
  namespace q = gufo::quant;
  std::string error;

  // Every code against the spec formula, in double.
  bool table_ok = true;
  for (unsigned c = 0; c < 256; ++c) {
    const unsigned e = (c >> 3) & 15;
    const unsigned m = c & 7;
    double v = e == 0 ? m * std::pow(2.0, -9)
                      : (1 + m / 8.0) * std::pow(2.0, static_cast<int>(e) - 7);
    v = (c & 0x80) != 0 ? -v : v;
    table_ok = table_ok && q::Fp8Value(static_cast<std::uint8_t>(c)) == v;
  }
  Check(table_ok, "Fp8Value matches the formula for all 256 codes");

  // Hand-made codes: max, subnormals, the smallest normal, one, negatives.
  const std::uint8_t codes[] = {0x7F, 0x01, 0x07, 0x08, 0x38, 0xB8, 0x80, 0x00};
  const float expect[] = {480.0F, 1.0F / 512, 7.0F / 512, 1.0F / 64,
                          1.0F,   -1.0F,      -0.0F,      0.0F};
  std::vector<std::uint8_t> hand(
      gufo::core::EncodedSizeBytes(GgmlType::kFP8G, 8));
  std::memcpy(hand.data(), codes, sizeof(codes));
  const float two = 2.0F;
  std::memcpy(hand.data() + hand.size() - 4, &two, 4);
  float dec[8];
  Check(q::DecodeFp8g(hand.data(), 8, dec, &error), "decode runs");
  bool hand_ok = true;
  for (int i = 0; i < 8; ++i)
    hand_ok = hand_ok && dec[i] == expect[i] * 2.0F &&
              std::signbit(dec[i]) == std::signbit(expect[i]);
  Check(hand_ok, "decode of hand-made codes times the scale");

  const float inf = INFINITY;
  std::memcpy(hand.data() + hand.size() - 4, &inf, 4);
  Check(!q::DecodeFp8g(hand.data(), 8, dec, &error),
        "decode refuses inf scale");

  // Size and layout: 1000 values pad to 1024 bytes, then the scale.
  constexpr std::uint64_t kRows = 25;
  constexpr std::uint64_t kCols = 40;
  constexpr std::uint64_t kN = kRows * kCols;
  std::vector<float> w(kN);
  std::uint64_t s = 0x9E3779B97F4A7C15ULL;
  for (auto& v : w) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(s >> 11) / 9007199254740992.0;
    // Magnitudes over six decades, both signs.
    v = static_cast<float>((u < 0.5 ? -1 : 1) * std::pow(10.0, 6 * u - 4));
  }
  w[3] = 0.0F;
  w[4] = -0.0F;
  w[5] = -1e-30F;  // rounds to magnitude code 0: no sign bit
  const std::size_t bytes = gufo::core::EncodedSizeBytes(GgmlType::kFP8G, kN);
  Check(bytes == 1028, "size rule: 1000 values take 1024 + 4 bytes");
  std::vector<std::uint8_t> payload(bytes, 0xAA);
  Check(q::EncodeFp8g(w.data(), kN, payload.data(), &error), "encode runs");
  bool pad_ok = true;
  for (std::size_t i = kN; i < bytes - 4; ++i)
    pad_ok = pad_ok && payload[i] == 0;
  Check(pad_ok, "padding bytes are zero");
  float amax = 0.0F;
  for (float v : w)
    amax = std::fmax(amax, std::fabs(v));
  Check(ScaleOf(payload) == static_cast<float>(amax / 480.0),
        "scale at the end is max |v| / 480");
  Check(payload[3] == 0 && payload[4] == 0 && payload[5] == 0,
        "zero, negative zero and tiny negatives encode as code 0");

  // Round trip: with 3 mantissa bits a normal value is within 1/17 relative
  // (half a step at 1 + 1/16); below the smallest normal (2^-6 * scale) steps
  // are 2^-9 * scale. Measured: 0.0588 relative, 0.5 subnormal steps; the
  // check allows 1/16 relative or half a step.
  std::vector<float> back(kN);
  Check(q::DecodeFp8g(payload.data(), kN, back.data(), &error), "decode back");
  const double scale = ScaleOf(payload);
  bool trip_ok = true;
  bool sign_ok = true;
  for (std::uint64_t i = 0; i < kN; ++i) {
    const double err = std::fabs(static_cast<double>(back[i]) - w[i]);
    const double bound =
        std::fmax(std::fabs(w[i]) / 16, std::ldexp(scale, -10)) * 1.0001;
    trip_ok = trip_ok && err <= bound;
    sign_ok = sign_ok && (back[i] == 0.0F || (back[i] < 0) == (w[i] < 0));
  }
  Check(trip_ok, "round trip within 1/16 relative or half a subnormal step");
  Check(sign_ok, "round trip keeps signs");

  // The largest magnitude encodes to 0x7F or 0xFF.
  bool max_ok = false;
  for (std::uint64_t i = 0; i < kN; ++i)
    if (std::fabs(w[i]) == amax)
      max_ok = (payload[i] & 0x7F) == 0x7F;
  Check(max_ok, "max |v| encodes as 480");

  // All zero: scale 1 / 480, every code 0.
  std::vector<float> zeros(70, 0.0F);
  zeros[1] = -0.0F;
  std::vector<std::uint8_t> zp(
      gufo::core::EncodedSizeBytes(GgmlType::kFP8G, 70), 0xAA);
  Check(zp.size() == 132, "size rule: 70 values take 128 + 4 bytes");
  Check(q::EncodeFp8g(zeros.data(), 70, zp.data(), &error), "encode zeros");
  bool zero_ok = ScaleOf(zp) == static_cast<float>(1.0 / 480.0);
  for (std::size_t i = 0; i + 4 < zp.size(); ++i)
    zero_ok = zero_ok && zp[i] == 0;
  Check(zero_ok, "all-zero table: zero codes and scale 1 / 480");

  // Exact midpoints round down: with max 480 the scale is 1, and 1.0625 lies
  // halfway between 1 (0x38) and 1.125 (0x39).
  const float tie[] = {480.0F, 1.0625F, -1.0625F, 1.0626F};
  std::vector<std::uint8_t> tp(
      gufo::core::EncodedSizeBytes(GgmlType::kFP8G, 4));
  Check(q::EncodeFp8g(tie, 4, tp.data(), &error), "encode ties");
  Check(tp[0] == 0x7F && tp[1] == 0x38 && tp[2] == 0xB8 && tp[3] == 0x39,
        "ties take the smaller magnitude");

  const float bad[] = {1.0F, NAN};
  Check(!q::EncodeFp8g(bad, 2, tp.data(), &error), "encode refuses NaN");

  // Pieces: the same bytes as one EncodeFp8g call, whatever the split.
  bool pieces_ok = true;
  for (const std::uint64_t piece : {1, 7, 63, 64, 65, 999, 1000, 4096})
    pieces_ok = pieces_ok && EncodeInPieces(w, piece) == payload;
  Check(pieces_ok, "pieces of 1 to 4096 values give EncodeFp8g's bytes");
  Check(EncodeInPieces(zeros, 3) == zp,
        "all-zero table in pieces gives EncodeFp8g's bytes");

  Check(q::Fp8gScale(0.0F) == static_cast<float>(1.0 / 480.0) &&
            q::Fp8gScale(480.0F) == 1.0F,
        "Fp8gScale of 0 and 480");
  Check(q::Fp8gScale(1e-44F) == 0.0F, "Fp8gScale of a tiny maximum is 0");
  const float wide[] = {1000.0F, -1000.0F, 479.0F};
  std::uint8_t wide_codes[3];
  Check(q::EncodeFp8gCodes(wide, 3, 1.0F, wide_codes, &error) &&
            wide_codes[0] == 0x7F && wide_codes[1] == 0xFF &&
            wide_codes[2] == 0x7F,
        "values beyond 480 * scale take the largest code");
  Check(!q::EncodeFp8gCodes(bad, 2, 1.0F, wide_codes, &error),
        "EncodeFp8gCodes refuses NaN");

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
