// Checks src/runtime/quant/ht4_store against the public hgn-spec v1.1.0
// TEST-VECTORS.md (ht codebook, ht tiles at b = 3 and 4, the 128-point
// rotation) and the kHT4 size rule.

#include "src/runtime/quant/ht4_store.hpp"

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

/// rows x cols of Gaussian values with per-row and per-column scales, from a
/// fixed generator.
std::vector<float> Matrix(std::size_t rows, std::size_t cols) {
  std::uint64_t x = 0x243F6A8885A308D3ULL;
  const auto uniform = [&] {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<double>(x >> 11) + 0.5) / 9007199254740992.0;
  };
  std::vector<float> w(rows * cols);
  std::vector<double> col(cols);
  for (auto& c : col)
    c = 0.2 + 2.8 * uniform();
  for (std::size_t r = 0; r < rows; ++r) {
    const double row = 0.002 + 0.03 * uniform();
    for (std::size_t c = 0; c < cols; ++c) {
      const double g = std::sqrt(-2.0 * std::log(uniform())) *
                       std::cos(6.283185307179586 * uniform());
      w[r * cols + c] = static_cast<float>(g * row * col[c]);
    }
  }
  return w;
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

  // The encoder: a round trip through the decoder stays near the 4-bit
  // trellis bound (relative squared error 2^-8 = 0.0039 for Gaussian data;
  // the search gives about 0.0046), the column vector is random signs, and
  // the payload depends only on the seed, not on the thread count.
  {
    constexpr std::size_t kRows = 128;
    constexpr std::size_t kCols = 128;
    const auto src = Matrix(kRows, kCols);
    std::vector<std::uint8_t> p1(kRows * kCols / 2), p4(p1.size()),
        p2(p1.size());
    std::vector<std::uint16_t> su1(kCols), sv1(kRows), su4(kCols), sv4(kRows),
        su2(kCols), sv2(kRows);
    Check(q::EncodeHt4(src.data(), kCols, kRows, 7, p1.data(), su1.data(),
                       sv1.data(), &error, 2),
          "ht encode runs");
    std::vector<float> back(kRows * kCols);
    Check(q::DecodeHt4(p1.data(), kCols, kRows, su1.data(), sv1.data(),
                       back.data(), &error, 1),
          "ht encode decodes");
    double se = 0;
    double ss = 0;
    for (std::size_t i = 0; i < src.size(); ++i) {
      se += (double{src[i]} - back[i]) * (double{src[i]} - back[i]);
      ss += double{src[i]} * src[i];
    }
    Check(se / ss < 0.006, "ht encode error " + std::to_string(se / ss) +
                               " below 0.006");
    bool signs = true;
    for (const std::uint16_t v : su1)
      signs = signs && (v == HalfBits(1.0F) || v == HalfBits(-1.0F));
    Check(signs, "ht encode su holds random signs");
    Check(q::EncodeHt4(src.data(), kCols, kRows, 7, p4.data(), su4.data(),
                       sv4.data(), &error, 4) &&
              p4 == p1 && su4 == su1 && sv4 == sv1,
          "ht encode independent of threads");
    // A replacement search gives the states: all-zero states make a zero
    // payload; the vectors follow the seed.
    const q::Ht4TileSearch zeros = [](const float*, std::size_t tiles,
                                      std::uint16_t* states) {
      std::fill(states, states + tiles * 256, std::uint16_t{0});
      return true;
    };
    Check(q::EncodeHt4(src.data(), kCols, kRows, 8, p2.data(), su2.data(),
                       sv2.data(), &error, 4, zeros) &&
              std::all_of(p2.begin(), p2.end(),
                          [](std::uint8_t b) { return b == 0; }),
          "ht encode takes a replacement search");
    Check(su2 != su1, "ht encode follows the seed");
    // A replacement search sees every tile and its failure is reported.
    std::size_t searched = 0;
    const q::Ht4TileSearch failing = [&](const float*, std::size_t tiles,
                                         std::uint16_t*) {
      searched += tiles;
      return false;
    };
    Check(!q::EncodeHt4(src.data(), kCols, kRows, 7, p2.data(), su2.data(),
                        sv2.data(), &error, 4, failing) &&
              searched == kRows * kCols / 256,
          "ht encode reports a failed search");
    Check(!q::EncodeHt4(src.data(), 100, 128, 7, p2.data(), su2.data(),
                        sv2.data(), &error, 1),
          "ht encode refuses K % 128");
  }

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
