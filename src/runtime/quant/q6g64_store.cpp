#include "src/runtime/quant/q6g64_store.hpp"

#include <algorithm>
#include <cstring>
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
  const std::size_t row_bytes = (13 * k / 16 + 15) / 16 * 16;
  const auto* p = static_cast<const std::uint8_t*>(payload);
  try {
    if (threads == 0)
      threads = std::max(1U, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::uint64_t>(threads, rows));
    const auto work = [&](unsigned t) {
      std::vector<float> row(k);
      for (std::uint64_t r = t; r < rows; r += threads) {
        DecodeRow(p + r * row_bytes, k, row.data());
        emit(r, row.data());
      }
    };
    if (threads <= 1) {
      work(0);
      return true;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back(work, t);
    for (auto& th : pool)
      th.join();
    return true;
  } catch (...) {
    return fail("Q6G64 decode failed (allocation or thread start)");
  }
}

}  // namespace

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
