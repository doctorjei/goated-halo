#include "src/runtime/quant/i4r128_store.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"

namespace gufo::quant {
namespace {

constexpr std::size_t kBlockBytes = 66;
constexpr int kCandidates = 9;
// np.linspace(6.5, 8.5, 9, dtype=np.float32) in i4r128.py.
constexpr float kRatios[kCandidates] = {6.5F,  6.75F, 7.0F,  7.25F, 7.5F,
                                        7.75F, 8.0F,  8.25F, 8.5F};

/// Runs `work(t, n)` on n = up to `threads` threads (0: hardware
/// concurrency), at most one per band; thread t takes bands t, t + n, ...
template<typename Work>
void ForBands(std::uint64_t bands, unsigned threads, Work&& work) {
  if (threads == 0)
    threads = std::max(1U, std::thread::hardware_concurrency());
  threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, bands));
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

/// Applies Hn along the rows of a 128-row band (row-major, `cols` wide)
/// after Hn along each row's blocks, both as i4r128.py's hadamard does them.
void RotateBand(float* band, std::size_t cols) noexcept {
  for (std::size_t r = 0; r < kI4rBlock; ++r)
    RotateBlocks(band + r * cols, cols);
  for (std::size_t step = 1; step < kI4rBlock; step <<= 1) {
    for (std::size_t base = 0; base < kI4rBlock; base += 2 * step) {
      for (std::size_t r = base; r < base + step; ++r) {
        float* x = band + r * cols;
        float* y = band + (r + step) * cols;
        for (std::size_t c = 0; c < cols; ++c) {
          const float a = x[c];
          const float b = y[c];
          x[c] = a + b;
          y[c] = a - b;
        }
      }
    }
  }
  for (std::size_t i = 0; i < kI4rBlock * cols; ++i)
    band[i] *= kI4rInvSqrtBlock;
}

// The bytes must equal i4r128.py's, so every step keeps numpy's f32 rounding
// and order: no fused multiply-adds, and sums in numpy's pairwise order.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

float RoundF16(float x) noexcept {
  return static_cast<float>(static_cast<_Float16>(x));
}

/// numpy's f32 sum of 128 values from the identity +0: eight interleaved
/// partial sums combined as a tree, or one value after another when numpy
/// reduces across rows (`sequential`).
float Sum128(const float* a, bool sequential) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (sequential) {
    float s = 0.0F;
    for (std::size_t i = 0; i < kI4rBlock; ++i)
      s += a[i];
    return s;
  }
  float r[8];
  for (int j = 0; j < 8; ++j)
    r[j] = a[j];
  for (std::size_t i = 8; i < kI4rBlock; i += 8)
    for (int j = 0; j < 8; ++j)
      r[j] += a[i + j];
  return 0.0F +
         (((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])));
}

/// np.clip(np.rint(v), -8, 7), keeping a negative zero as numpy does.
float Code(float v) noexcept {
  return std::min(std::max(std::nearbyint(v), -8.0F), 7.0F);
}

/// Squared error of codes `q` at scale `d` against `x`.
float Error(const float* x, const float* q, float d, bool sequential) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float sq[kI4rBlock];
  for (std::size_t i = 0; i < kI4rBlock; ++i) {
    const float e = x[i] - q[i] * d;
    sq[i] = e * e;
  }
  return Sum128(sq, sequential);
}

/// One block as i4r128.py quantize_blocks does it: nine f16 scales from the
/// block's largest magnitude, the one with the least squared error, then the
/// least-squares scale for its codes if that is better. i4r128.py leaves M
/// column-major when it has one block per row; numpy then keeps that layout
/// for the refined codes' squared errors and sums each block's one after
/// another (`sequential`). Its other sums run on row-major copies.
void EncodeBlock(const float* x, bool sequential, std::uint8_t* out) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float amax = 0.0F;
  for (std::size_t i = 0; i < kI4rBlock; ++i)
    amax = std::max(amax, std::fabs(x[i]));
  float codes[kCandidates][kI4rBlock];
  float scales[kCandidates];
  float errors[kCandidates];
  int best = 0;
  for (int k = 0; k < kCandidates; ++k) {
    const float d = RoundF16(amax / kRatios[k]);
    const float den = d > 0.0F ? d : 1.0F;
    for (std::size_t i = 0; i < kI4rBlock; ++i)
      codes[k][i] = Code(x[i] / den);
    scales[k] = d;
    errors[k] = Error(x, codes[k], d, false);
  }
  // np.argmin: the first minimum, or the first NaN (a scale that overflowed
  // f16 gives one).
  for (int k = 0; k < kCandidates; ++k) {
    if (std::isnan(errors[k])) {
      best = k;
      break;
    }
    if (errors[k] < errors[best])
      best = k;
  }
  const float* qb = codes[best];
  float qq_terms[kI4rBlock];
  float qx_terms[kI4rBlock];
  for (std::size_t i = 0; i < kI4rBlock; ++i) {
    qq_terms[i] = qb[i] * qb[i];
    qx_terms[i] = qb[i] * x[i];
  }
  const float qq = Sum128(qq_terms, false);
  const float qx = Sum128(qx_terms, false);
  const float dl = RoundF16(qq > 0.0F ? qx / qq : 0.0F);
  const float inv = dl > 0.0F ? 1.0F / dl : 0.0F;
  float ql[kI4rBlock];
  for (std::size_t i = 0; i < kI4rBlock; ++i)
    ql[i] = Code(x[i] * inv);
  const bool take = Error(x, ql, dl, sequential) < errors[best];
  const float* q = take ? ql : qb;
  for (std::size_t i = 0; i < 64; ++i) {
    const auto lo = static_cast<std::uint8_t>(q[i] + 8.0F);
    const auto hi = static_cast<std::uint8_t>(q[64 + i] + 8.0F);
    out[i] = static_cast<std::uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
  }
  const auto h = static_cast<_Float16>(take ? dl : scales[best]);
  std::memcpy(out + 64, &h, sizeof(h));
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

bool Fail(std::string* error, const char* message) noexcept {
  if (error != nullptr)
    *error = message;
  return false;
}

}  // namespace

std::uint64_t I4r128Bytes(std::uint64_t cols, std::uint64_t rows) noexcept {
  if (cols == 0 || rows == 0 || cols % kI4rBlock != 0 ||
      rows % kI4rBlock != 0 || cols / kI4rBlock > UINT64_MAX / kBlockBytes ||
      rows > UINT64_MAX / (cols / kI4rBlock * kBlockBytes))
    return 0;
  return rows * (cols / kI4rBlock) * kBlockBytes;
}

bool EncodeI4r128(const float* w, std::uint64_t cols, std::uint64_t rows,
                  const float* su, const float* sv, void* payload,
                  std::string* error, unsigned threads) noexcept {
  if (I4r128Bytes(cols, rows) == 0)
    return Fail(error, "I4R128 needs rows and columns in multiples of 128");
  for (std::uint64_t i = 0; i < cols * rows; ++i) {
    if (!std::isfinite(w[i]))
      return Fail(error, "I4R128 input has a non-finite value");
  }
  auto* out = static_cast<std::uint8_t*>(payload);
  const std::size_t row_bytes = cols / kI4rBlock * kBlockBytes;
  std::atomic<bool> overflow = false;
  try {
    ForBands(rows / kI4rBlock, threads, [&](unsigned t, unsigned n) {
      std::vector<float> band(kI4rBlock * cols);
      for (std::uint64_t b = t; b < rows / kI4rBlock; b += n) {
        const std::uint64_t r0 = b * kI4rBlock;
        for (std::size_t r = 0; r < kI4rBlock; ++r)
          for (std::size_t c = 0; c < cols; ++c)
            band[r * cols + c] = w[(r0 + r) * cols + c] * sv[r0 + r] * su[c];
        RotateBand(band.data(), cols);
        if (!std::all_of(band.begin(), band.end(),
                         [](float v) { return std::isfinite(v); })) {
          overflow = true;
          return;
        }
        for (std::size_t r = 0; r < kI4rBlock; ++r)
          for (std::size_t c = 0; c < cols; c += kI4rBlock)
            EncodeBlock(
                band.data() + r * cols + c, cols == kI4rBlock,
                out + (r0 + r) * row_bytes + c / kI4rBlock * kBlockBytes);
      }
    });
  } catch (...) {
    return Fail(error, "I4R128 encode failed (allocation or thread start)");
  }
  if (overflow)
    return Fail(error, "I4R128 rotated values overflow f32");
  return true;
}

bool DecodeI4r128(const void* payload, std::uint64_t cols, std::uint64_t rows,
                  const float* su, const float* sv, float* w,
                  std::string* error, unsigned threads) noexcept {
  if (I4r128Bytes(cols, rows) == 0)
    return Fail(error, "I4R128 needs rows and columns in multiples of 128");
  const auto* in = static_cast<const std::uint8_t*>(payload);
  const std::size_t row_bytes = cols / kI4rBlock * kBlockBytes;
  try {
    ForBands(rows / kI4rBlock, threads, [&](unsigned t, unsigned n) {
      std::vector<float> band(kI4rBlock * cols);
      for (std::uint64_t b = t; b < rows / kI4rBlock; b += n) {
        const std::uint64_t r0 = b * kI4rBlock;
        for (std::size_t r = 0; r < kI4rBlock; ++r)
          (void)DequantizeRow(core::GgmlType::kI4R128,
                              in + (r0 + r) * row_bytes, band.data() + r * cols,
                              cols);
        RotateBand(band.data(), cols);
        for (std::size_t r = 0; r < kI4rBlock; ++r)
          for (std::size_t c = 0; c < cols; ++c)
            w[(r0 + r) * cols + c] = band[r * cols + c] * sv[r0 + r] * su[c];
      }
    });
  } catch (...) {
    return Fail(error, "I4R128 decode failed (allocation or thread start)");
  }
  return true;
}

}  // namespace gufo::quant
