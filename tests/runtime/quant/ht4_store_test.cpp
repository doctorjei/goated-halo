// Checks src/runtime/quant/ht4_store against the public hgn-spec v1.1.0
// TEST-VECTORS.md (ht codebook, ht tiles at b = 3 and 4, the 128-point
// rotation) and the kHT4 size rule.

#include "src/runtime/quant/ht4_store.hpp"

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

std::uint16_t HalfBits(float v) {
  const auto h = static_cast<_Float16>(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

std::vector<std::uint8_t> GoldenWords(std::size_t n) {
  std::vector<std::uint8_t> out(4 * n);
  for (std::size_t w = 0; w < n; ++w) {
    const std::uint32_t v = 0x9E3779B9u * static_cast<std::uint32_t>(w + 1);
    std::memcpy(out.data() + 4 * w, &v, 4);
  }
  return out;
}

}  // namespace

int main() {
  using gufo::core::GgmlType;
  namespace q = gufo::quant;

  // ht codebook
  const struct {
    std::uint16_t state, bits;
  } cb[] = {{0x0000, 0xC2E8}, {0x0001, 0x3921}, {0x0002, 0xB72D},
            {0x1234, 0xB89E}, {0x8000, 0xBAF2}, {0xABCD, 0xBD42},
            {0xFFFF, 0xB936}};
  for (const auto& c : cb) {
    Check(HalfBits(q::HtCodebook(c.state)) == c.bits,
          "ht codebook " + std::to_string(c.state));
  }

  // ht tile, b = 4 and b = 3
  const auto words = GoldenWords(2048);
  std::uint16_t st[256];
  q::HtTileStates(words.data(), 4, st);
  const struct {
    int i;
    std::uint16_t s4, s3;
  } tiles[] = {{0, 0x7209, 0x4AC4},   {1, 0x209E, 0x5627},
               {2, 0x09E3, 0xB13C},   {7, 0x79B9, 0x3779},
               {8, 0x9B93, 0xBBCD},   {127, 0x9B90, 0xB4AC},
               {128, 0xB908, 0xA560}, {255, 0x3720, 0x6958}};
  for (const auto& t : tiles) {
    Check(st[t.i] == t.s4, "ht4 state " + std::to_string(t.i));
  }
  q::HtTileStates(words.data(), 3, st);
  for (const auto& t : tiles) {
    Check(st[t.i] == t.s3, "ht3 state " + std::to_string(t.i));
  }

  // The 128-point rotation of a [128, 128] ht tensor.
  std::vector<std::uint16_t> su(128), sv(128);
  for (int c = 0; c < 128; ++c) {
    su[c] = HalfBits((5 * c) % 7 < 3 ? -1.0f : 1.0f);
    const float v = static_cast<float>(8 + c % 8) / 512.0f;
    sv[c] = HalfBits(c % 3 == 0 ? -v : v);
  }
  std::vector<float> w(128 * 128);
  std::string error;
  Check(q::DecodeHt4(words.data(), 128, 128, su.data(), sv.data(), w.data(),
                     &error, 4),
        "ht decode runs");
  const struct {
    int r, c;
    double v;
  } rot[] = {{0, 0, -0.0005001630634069443},  {0, 1, -0.0008721128106117249},
             {1, 0, -0.021587662398815155},   {1, 1, 0.006169011816382408},
             {64, 64, -0.002170378342270851}, {127, 127, 0.003455530386418104}};
  for (const auto& r : rot) {
    const double got = w[r.r * 128 + r.c];
    Check(std::fabs(got - r.v) <= 1e-6 * std::fabs(r.v) + 1e-9,
          "rotation (" + std::to_string(r.r) + "," + std::to_string(r.c) + ")");
  }

  // size rules
  Check(gufo::core::RowSizedEncodedBytes(GgmlType::kHT4, 2560u * 10240u,
                                         2560) == 2560u * 10240u / 2,
        "size ht4");
  Check(gufo::core::RowSizedEncodedBytes(GgmlType::kHT4, 100u * 128u, 100) == 0,
        "size ht4 rejects K % 128");

  // The f16 decode is the f32 decode rounded to f16.
  std::vector<std::uint16_t> w16(128 * 128);
  Check(q::DecodeHt4ToF16(words.data(), 128, 128, su.data(), sv.data(),
                          w16.data(), &error, 4),
        "ht decode to f16 runs");
  bool f16ok = true;
  for (std::size_t i = 0; i < w.size(); ++i)
    f16ok = f16ok && w16[i] == HalfBits(w[i]);
  Check(f16ok, "ht f16 decode equals the rounded f32 decode");

  // Rows are coded and rotated in independent 128-row bands: rows [r0, r0 +
  // n) decoded from payload + r0 * cols / 2 and sv + r0 are those rows of the
  // whole decode. So tensors decoded at their row offsets of one buffer form
  // their stacked matrix, as the HT4 stage stacks a mixer's input
  // projections for wide prompt passes (HtProjections::HalfRows).
  {
    constexpr std::size_t kCols = 256;
    constexpr std::size_t kRows = 384;
    const auto payload = GoldenWords(kCols * kRows / 8);
    std::vector<std::uint16_t> su2(kCols), sv2(kRows);
    for (std::size_t c = 0; c < kCols; ++c)
      su2[c] = HalfBits((3 * c) % 5 < 2 ? -1.0f : 1.0f);
    for (std::size_t r = 0; r < kRows; ++r)
      sv2[r] = HalfBits(static_cast<float>(4 + r % 11) / 1024.0f *
                        (r % 4 == 1 ? -1.0f : 1.0f));
    std::vector<std::uint16_t> whole(kRows * kCols);
    std::vector<std::uint16_t> stacked(kRows * kCols, 0xFFFF);
    bool ran = q::DecodeHt4ToF16(payload.data(), kCols, kRows, su2.data(),
                                 sv2.data(), whole.data(), &error, 2);
    const struct {
      std::size_t row0, rows;
    } parts[] = {{0, 256}, {256, 128}};
    for (const auto& p : parts) {
      ran =
          ran && q::DecodeHt4ToF16(payload.data() + p.row0 * kCols / 2, kCols,
                                   p.rows, su2.data(), sv2.data() + p.row0,
                                   stacked.data() + p.row0 * kCols, &error, 2);
    }
    Check(ran, "ht decode of row parts runs");
    Check(stacked == whole,
          "ht parts decoded at their row offsets equal the whole decode");
  }

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
