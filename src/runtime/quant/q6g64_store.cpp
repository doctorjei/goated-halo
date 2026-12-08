#include "src/runtime/quant/q6g64_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {
namespace {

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

void DecodeRow(const std::uint8_t* row, std::size_t k, float* out) noexcept {
  const std::uint8_t* rec = row + 3 * k / 4;
  for (std::size_t g = 0; g < k / 64; ++g) {
    std::uint16_t sb[2];
    std::memcpy(sb, rec + 4 * g, 4);
    const float scale = HalfToFloat(sb[0]);
    const float bias = HalfToFloat(sb[1]);
    for (std::size_t i = 64 * g; i < 64 * (g + 1); ++i) {
      const unsigned lo = (row[i / 2] >> (4 * (i & 1))) & 0xFu;
      const unsigned hi = (row[k / 2 + i / 4] >> (2 * (i & 3))) & 0x3u;
      out[i] = static_cast<float>(lo | (hi << 4)) * scale + bias;
    }
  }
}

/// Runs `work(t, n)` on n = up to `threads` threads (0: hardware
/// concurrency), at most one per row; thread t takes rows t, t + n, ...
template<typename Work>
void ForRows(std::uint64_t rows, unsigned threads, Work&& work) {
  if (threads == 0)
    threads = std::max(1U, std::thread::hardware_concurrency());
  threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, rows));
  if (threads <= 1) {
    work(0U, 1U);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back(work, t, threads);
  for (auto& th : pool)
    th.join();
}

std::size_t RowBytes(std::size_t k) noexcept {
  return (13 * k / 16 + 15) / 16 * 16;
}

/// Decodes into `emit(row, f32 values)` a row at a time.
template<typename Emit>
bool Decode(const void* payload, std::uint64_t cols, std::uint64_t rows,
            std::string* error, unsigned threads, Emit&& emit) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(core::GgmlType::kQ6G64, k * rows, k) == 0)
    return fail("Q6G64 row length is not a multiple of 64");
  const std::size_t row_bytes = RowBytes(k);
  const auto* p = static_cast<const std::uint8_t*>(payload);
  try {
    ForRows(rows, threads, [&](unsigned t, unsigned n) {
      std::vector<float> row(k);
      for (std::uint64_t r = t; r < rows; r += n) {
        DecodeRow(p + r * row_bytes, k, row.data());
        emit(r, row.data());
      }
    });
    return true;
  } catch (...) {
    return fail("Q6G64 decode failed (allocation or thread start)");
  }
}

// The encoder's rounding is fixed (numpy-order sums, no fused multiply-adds)
// so its bytes are reproducible across builds and match the published
// encoding; fused multiply-adds would change the range shrink and the error
// sums the tries compare.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

/// f64 -> f32 -> f16 as numpy's astype(float32).astype(float16) rounds.
double RoundF16(double x) noexcept {
  return static_cast<double>(static_cast<_Float16>(static_cast<float>(x)));
}

/// numpy's sum of 64 doubles: eight interleaved partial sums, then a tree.
double Sum64(const double* a) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  double r[8];
  for (int j = 0; j < 8; ++j)
    r[j] = a[j];
  for (int i = 8; i < 64; i += 8)
    for (int j = 0; j < 8; ++j)
      r[j] += a[i + j];
  return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}

/// One group of 64: f16 (scale, bias) and 6-bit codes. Starts from the
/// group's min/max and tries shrinking the range toward the median (outliers
/// then clip), keeping the smallest squared error after the f16 rounding.
void EncodeGroup(const float* w, std::uint8_t* codes, std::uint16_t* sb) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  double g[64];
  double sorted[64];
  for (int i = 0; i < 64; ++i)
    g[i] = sorted[i] = w[i];
  std::sort(sorted, sorted + 64);
  const double lo = sorted[0];
  const double hi = sorted[63];
  // numpy's median: a sum from +0, then the mean of the middle two.
  const double mid = (0.0 + sorted[31] + sorted[32]) / 2.0;
  double best_err = std::numeric_limits<double>::infinity();
  double best_scale = 0.0;
  double best_bias = 0.0;
  double c[64];
  double sq[64];
  for (const double t : {0.0, 0.25, 0.5}) {
    const double shrink = t * 0.1;
    const double lo_t = lo + shrink * (mid - lo);
    const double hi_t = hi - shrink * (hi - mid);
    double scale = RoundF16((hi_t - lo_t) / 63.0);
    if (scale == 0.0)
      scale = 1.0;
    const double bias = RoundF16(lo_t);
    for (int i = 0; i < 64; ++i) {
      const double q = std::nearbyint((g[i] - bias) / scale);
      c[i] = q > 0.0 ? std::min(q, 63.0) : 0.0;
      const double d = c[i] * scale + bias - g[i];
      sq[i] = d * d;
    }
    const double err = Sum64(sq);
    // The first try is kept even when its error is not finite.
    if (err < best_err || t == 0.0) {
      if (err < best_err)
        best_err = err;
      best_scale = scale;
      best_bias = bias;
      for (int i = 0; i < 64; ++i)
        codes[i] = static_cast<std::uint8_t>(c[i]);
    }
  }
  sb[0] = FloatToHalf(static_cast<float>(best_scale));
  sb[1] = FloatToHalf(static_cast<float>(best_bias));
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void EncodeRow(const float* w, std::size_t k, std::uint8_t* row) {
  std::memset(row, 0, RowBytes(k));
  std::uint8_t codes[64];
  for (std::size_t g = 0; g < k / 64; ++g) {
    std::uint16_t sb[2];
    EncodeGroup(w + 64 * g, codes, sb);
    for (std::size_t j = 0; j < 64; ++j) {
      const std::size_t i = 64 * g + j;
      row[i / 2] |=
          static_cast<std::uint8_t>((codes[j] & 0xFu) << (4 * (i & 1)));
      row[k / 2 + i / 4] |=
          static_cast<std::uint8_t>((codes[j] >> 4) << (2 * (i & 3)));
    }
    std::memcpy(row + 3 * k / 4 + 4 * g, sb, 4);
  }
}

}  // namespace

bool EncodeQ6g64(const float* w, std::uint64_t cols, std::uint64_t rows,
                 void* payload, std::string* error,
                 unsigned threads) noexcept {
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(core::GgmlType::kQ6G64, k * rows, k) == 0) {
    if (error != nullptr)
      *error = "Q6G64 row length is not a multiple of 64";
    return false;
  }
  // NaN has no place in the group ordering the tries sort by.
  for (std::uint64_t i = 0; i < k * rows; ++i) {
    if (std::isnan(w[i])) {
      if (error != nullptr)
        *error = "Q6G64 input has a NaN";
      return false;
    }
  }
  auto* p = static_cast<std::uint8_t*>(payload);
  try {
    ForRows(rows, threads, [&](unsigned t, unsigned n) {
      for (std::uint64_t r = t; r < rows; r += n)
        EncodeRow(w + r * k, k, p + r * RowBytes(k));
    });
    return true;
  } catch (...) {
    if (error != nullptr)
      *error = "Q6G64 encode failed (thread start)";
    return false;
  }
}

bool DecodeQ6g64(const void* payload, std::uint64_t cols, std::uint64_t rows,
                 float* out, std::string* error, unsigned threads) noexcept {
  return Decode(payload, cols, rows, error, threads,
                [&](std::uint64_t r, const float* f) {
                  std::memcpy(out + r * cols, f, cols * sizeof(float));
                });
}

bool DecodeQ6g64ToF16(const void* payload, std::uint64_t cols,
                      std::uint64_t rows, std::uint16_t* out16,
                      std::string* error, unsigned threads) noexcept {
  return Decode(payload, cols, rows, error, threads,
                [&](std::uint64_t r, const float* f) {
                  std::uint16_t* dst = out16 + r * cols;
                  for (std::uint64_t i = 0; i < cols; ++i)
                    dst[i] = FloatToHalf(f[i]);
                });
}

}  // namespace gufo::quant
