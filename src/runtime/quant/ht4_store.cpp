#include "src/runtime/quant/ht4_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"

namespace gufo::quant {
namespace {

using core::GgmlType;

float HalfToFloat(std::uint16_t bits) noexcept {
  _Float16 v;
  std::memcpy(&v, &bits, sizeof(v));
  return static_cast<float>(v);
}

std::uint16_t FloatToHalf(float x) noexcept {
  const auto h = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

const std::array<float, 65536>& Codebook() noexcept {
  // STORAGE.md "Codebook": x = s * 0x83DCD12D mod 2^32, a = byte sum of x,
  // T = (1774 a - 905216) / 2^18 rounded to f16. The numerator is below 2^24,
  // so the float division is exact before the f16 rounding.
  static const auto table = [] {
    std::array<float, 65536> t{};
    for (std::uint32_t s = 0; s < 65536; ++s) {
      const std::uint32_t x = s * 0x83DCD12Du;
      const std::uint32_t a =
          (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
      const float v = (1774.0F * static_cast<float>(a) - 905216.0F) / 262144.0F;
      t[s] = static_cast<float>(static_cast<_Float16>(v));
    }
    return t;
  }();
  return table;
}

/// Where a store keeps its tiles, and the values in them.
enum class TileOrder { kHt, kExl3 };

/// One 128-row band, of `bands`, of a tensor of `bits` a value into true
/// weights (STORAGE.md "Tiles", "The 128-point rotation"); `out` holds the
/// band's 128 rows of `cols`.
void DecodeBand(const std::uint8_t* payload, TileOrder order, unsigned bits,
                std::size_t cols, std::size_t bands, std::size_t band,
                const std::uint16_t* su, const std::uint16_t* sv, float* out,
                std::vector<float>& m) {
  const bool exl3 = order == TileOrder::kExl3;
  const std::size_t k = cols;
  const std::size_t tile_bytes = 32u * bits;
  const std::size_t col_tiles = k / 16;
  m.assign(128 * k, 0.0F);
  const auto& cb = Codebook();
  std::uint16_t states[256];
  for (std::size_t ct = 0; ct < col_tiles; ++ct) {
    for (std::size_t rt = 0; rt < 8; ++rt) {
      const std::uint8_t* tile =
          payload +
          ((exl3 ? ct * bands + band : band * col_tiles + ct) * 8 + rt) *
              tile_bytes;
      HtTileStates(tile, bits, states);
      for (unsigned i = 0; i < 256; ++i) {
        const std::size_t tr = exl3 ? i / 32 + 8 * (i / 4 % 2) : (i / 8) % 16;
        const std::size_t tc = exl3 ? 2 * (i / 8 % 4) + i % 2 + 8 * (i / 2 % 2)
                                    : 8 * (i / 128) + (i % 8);
        m[(rt * 16 + tr) * k + ct * 16 + tc] = cb[states[i]];
      }
    }
  }
  // M . Hn on each 128-value block of every row, then Hn . (...) across the
  // 128 rows; one 1/128 for the two 1/sqrt(128) factors.
  for (std::size_t r = 0; r < 128; ++r)
    for (std::size_t g = 0; g < k / 128; ++g)
      Fwht128(m.data() + r * k + g * 128);
  for (std::size_t h = 1; h < 128; h <<= 1) {
    for (std::size_t r = 0; r < 128; ++r) {
      if ((r & h) != 0)
        continue;
      float* x = m.data() + r * k;
      float* y = m.data() + (r | h) * k;
      for (std::size_t c = 0; c < k; ++c) {
        const float a = x[c];
        const float d = y[c];
        x[c] = a + d;
        y[c] = a - d;
      }
    }
  }
  std::vector<float> suf(k);
  for (std::size_t c = 0; c < k; ++c)
    suf[c] = HalfToFloat(su[c]) / 128.0F;
  for (std::size_t r = 0; r < 128; ++r) {
    const float s = HalfToFloat(sv[band * 128 + r]);
    const float* src = m.data() + r * k;
    float* dst = out + r * k;
    for (std::size_t c = 0; c < k; ++c)
      dst[c] = src[c] * s * suf[c];
  }
}

template<typename Fn>
void ParallelFor(std::size_t n, unsigned threads, Fn&& fn) {
  if (threads == 0)
    threads = std::max(1U, std::thread::hardware_concurrency());
  threads = static_cast<unsigned>(std::min<std::size_t>(threads, n));
  if (threads <= 1) {
    for (std::size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (std::size_t i = t; i < n; i += threads)
        fn(i);
    });
  }
  for (auto& p : pool)
    p.join();
}

/// Decodes into `emit(first_row, 128, f32 rows)` a 128-row band at a time.
template<typename Emit>
bool Decode(const void* payload, std::uint64_t cols, std::uint64_t rows,
            const std::uint16_t* su, const std::uint16_t* sv,
            std::string* error, unsigned threads, Emit&& emit) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(GgmlType::kHT4, k * rows, k) == 0)
    return fail("HT4 tensor shape is not whole 128 x 128 tiles");
  if (su == nullptr || sv == nullptr)
    return fail("HT4 tensor without rotation vectors");
  try {
    ParallelFor(rows / 128, threads, [&](std::size_t band) {
      thread_local std::vector<float> m;
      thread_local std::vector<float> rows_f;
      rows_f.resize(128 * k);
      DecodeBand(static_cast<const std::uint8_t*>(payload), TileOrder::kHt, 4,
                 k, rows / 128, band, su, sv, rows_f.data(), m);
      emit(band * 128, 128, rows_f.data());
    });
    return true;
  } catch (...) {
    return fail("HT4 decode failed (allocation or thread start)");
  }
}

/// One Q8_0 block of 32 values (already f16, widened), QuantizeHalfToQ8_0's
/// rounding.
void QuantizeBlockQ8_0(const float* x, std::uint8_t* out) noexcept {
  float amax = 0.0F;
  for (int j = 0; j < 32; ++j)
    amax = std::max(amax, std::fabs(x[j]));
  const float d = amax / 127.0F;
  const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
  const std::uint16_t bits = FloatToHalf(d);
  std::memcpy(out, &bits, 2);
  for (int j = 0; j < 32; ++j) {
    // round(127 x / amax), ties away from zero: x * (1 / d) rounds to
    // within one code, and the correction decides halves exactly (127 x and
    // k * amax are exact in f32 for f16 values and |k| <= 127), so a tie is
    // not tipped by the rounding of 1 / d. The GPU's wide-pass Q8_0 decode
    // rounds the same way.
    long k = std::lround(x[j] * inverse);
    const float t = x[j] * 127.0F;
    const float twice = 2.0F * (t - static_cast<float>(k) * amax);
    if (twice > amax || (twice == amax && t > 0.0F))
      ++k;
    else if (twice < -amax || (twice == -amax && t < 0.0F))
      --k;
    const auto q = static_cast<std::int8_t>(k);
    std::memcpy(out + 2 + j, &q, 1);
  }
}

}  // namespace

void QuantizeHalfToQ8_0(const std::uint16_t* f16, std::size_t count,
                        std::uint8_t* out) noexcept {
  float x[32];
  for (std::size_t b = 0; b < count / 32; ++b) {
    for (int j = 0; j < 32; ++j)
      x[j] = HalfToFloat(f16[b * 32 + j]);
    QuantizeBlockQ8_0(x, out + b * 34);
  }
}

float HtCodebook(std::uint16_t state) noexcept {
  return Codebook()[state];
}

void HtTileStates(const std::uint8_t* tile, unsigned b,
                  std::uint16_t* states) noexcept {
  // STORAGE.md "Trellis decode": one circular bitstream of 256 b bits, each
  // u32 word read from its most significant bit. The state of value i is bits
  // b(i+1)-16 .. b(i+1)-1; each value shifts in b new bits.
  std::uint32_t words[40];
  std::memcpy(words, tile, 32U * b);
  const unsigned length = 256U * b;
  const auto bit = [&](unsigned n) noexcept -> std::uint32_t {
    n %= length;
    return (words[n >> 5] >> (31U - (n & 31U))) & 1U;
  };
  std::uint32_t s = 0;
  for (unsigned i = 0; i < 16; ++i)
    s = (s << 1) | bit(length + b - 16 + i);
  states[0] = static_cast<std::uint16_t>(s);
  for (unsigned i = 1; i < 256; ++i) {
    for (unsigned j = 0; j < b; ++j)
      s = (s << 1) | bit(b * i + j);
    states[i] = static_cast<std::uint16_t>(s & 0xFFFFU);
  }
}

bool DecodeExl3(const std::uint8_t* payload, unsigned b, std::uint64_t cols,
                std::uint64_t rows, const std::uint16_t* su,
                const std::uint16_t* sv, float* out) noexcept {
  if (b < 3 || b > 5 || cols == 0 || cols % 128 != 0 || rows % 128 != 0)
    return false;
  try {
    thread_local std::vector<float> m;
    for (std::uint64_t r = 0; r < rows; r += 128)
      DecodeBand(payload, TileOrder::kExl3, b, cols, rows / 128, r / 128, su,
                 sv, out + r * cols, m);
    return true;
  } catch (...) {
    return false;
  }
}

bool DecodeHt4(const void* payload, std::uint64_t cols, std::uint64_t rows,
               const std::uint16_t* su, const std::uint16_t* sv, float* out,
               std::string* error, unsigned threads) noexcept {
  return Decode(payload, cols, rows, su, sv, error, threads,
                [&](std::size_t first, std::size_t count, const float* f) {
                  std::memcpy(out + first * cols, f,
                              count * cols * sizeof(float));
                });
}

bool DecodeHt4ToF16(const void* payload, std::uint64_t cols, std::uint64_t rows,
                    const std::uint16_t* su, const std::uint16_t* sv,
                    std::uint16_t* out16, std::string* error,
                    unsigned threads) noexcept {
  return Decode(payload, cols, rows, su, sv, error, threads,
                [&](std::size_t first, std::size_t count, const float* f) {
                  std::uint16_t* dst = out16 + first * cols;
                  for (std::size_t i = 0; i < count * cols; ++i)
                    dst[i] = FloatToHalf(f[i]);
                });
}

bool DecodeHt4ToQ8_0(const void* payload, std::uint64_t cols,
                     std::uint64_t rows, const std::uint16_t* su,
                     const std::uint16_t* sv, std::uint8_t* out,
                     std::string* error, unsigned threads) noexcept {
  return Decode(payload, cols, rows, su, sv, error, threads,
                [&](std::size_t first, std::size_t count, const float* f) {
                  const std::size_t blocks = count * cols / 32;
                  std::uint8_t* dst = out + first * cols / 32 * 34;
                  float x[32];
                  for (std::size_t b = 0; b < blocks; ++b) {
                    for (int j = 0; j < 32; ++j)
                      x[j] = HalfToFloat(FloatToHalf(f[b * 32 + j]));
                    QuantizeBlockQ8_0(x, dst + b * 34);
                  }
                });
}

}  // namespace gufo::quant
