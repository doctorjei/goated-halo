#include "src/runtime/quant/fp8g_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {
namespace {

using core::GgmlType;

constexpr float kFp8Max = 480.0F;

const std::array<float, 256>& Fp8Table() noexcept {
  // STORAGE.md "The fp8 encoding": e = (c >> 3) & 15, m = c & 7; m * 2^-9
  // at e = 0, else (1 + m / 8) * 2^(e - 7). Every value is exact in f32.
  static const auto table = [] {
    std::array<float, 256> t{};
    for (unsigned c = 0; c < 256; ++c) {
      const unsigned e = (c >> 3) & 15;
      const unsigned m = c & 7;
      const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9)
                             : std::ldexp(static_cast<float>(8 + m),
                                          static_cast<int>(e) - 10);
      t[c] = (c & 0x80) != 0 ? -v : v;
    }
    return t;
  }();
  return table;
}

/// Midpoints between consecutive positive codes 0..127, whose values rise
/// with the code; exact in double.
const std::array<double, 127>& Fp8Midpoints() noexcept {
  static const auto mids = [] {
    std::array<double, 127> m{};
    const auto& t = Fp8Table();
    for (unsigned c = 0; c < 127; ++c)
      m[c] = (static_cast<double>(t[c]) + static_cast<double>(t[c + 1])) / 2;
    return m;
  }();
  return mids;
}

}  // namespace

float Fp8Value(std::uint8_t code) noexcept {
  return Fp8Table()[code];
}

bool DecodeFp8g(const void* payload, std::uint64_t elements, float* out,
                std::string* error) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t bytes = core::EncodedSizeBytes(GgmlType::kFP8G, elements);
  if (bytes == 0)
    return fail("FP8G tensor is too large");
  const auto* codes = static_cast<const std::uint8_t*>(payload);
  float scale = 0.0F;
  std::memcpy(&scale, codes + bytes - sizeof(scale), sizeof(scale));
  if (!std::isfinite(scale))
    return fail("FP8G tensor has a non-finite scale");
  std::array<float, 256> scaled{};
  for (unsigned c = 0; c < 256; ++c)
    scaled[c] = Fp8Table()[c] * scale;
  for (std::uint64_t i = 0; i < elements; ++i)
    out[i] = scaled[codes[i]];
  return true;
}

float Fp8gScale(float max_abs) noexcept {
  if (max_abs == 0.0F)
    max_abs = 1.0F;
  // The reference divides in double, then rounds the scale to f32.
  return static_cast<float>(static_cast<double>(max_abs) / kFp8Max);
}

bool EncodeFp8gCodes(const float* values, std::uint64_t elements, float scale,
                     std::uint8_t* codes, std::string* error) noexcept {
  const auto& mids = Fp8Midpoints();
  for (std::uint64_t i = 0; i < elements; ++i) {
    if (!std::isfinite(values[i])) {
      if (error != nullptr)
        *error = "FP8G input has a non-finite value";
      return false;
    }
    const double x = std::fabs(static_cast<double>(values[i])) / scale;
    // The count of midpoints below x, so a tie takes the smaller magnitude.
    auto code = static_cast<std::uint8_t>(
        std::lower_bound(mids.begin(), mids.end(), x) - mids.begin());
    if (values[i] < 0.0F && code != 0)
      code |= 0x80;
    codes[i] = code;
  }
  return true;
}

void Fp8gTrailer(std::uint64_t elements, float scale, void* trailer) noexcept {
  const std::size_t bytes = core::EncodedSizeBytes(GgmlType::kFP8G, elements);
  auto* p = static_cast<std::uint8_t*>(trailer);
  std::memset(p, 0, bytes - sizeof(scale) - elements);
  std::memcpy(p + bytes - sizeof(scale) - elements, &scale, sizeof(scale));
}

bool EncodeFp8g(const float* values, std::uint64_t elements, void* payload,
                std::string* error) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t bytes = core::EncodedSizeBytes(GgmlType::kFP8G, elements);
  if (bytes == 0)
    return fail("FP8G tensor is too large");
  float amax = 0.0F;
  for (std::uint64_t i = 0; i < elements; ++i) {
    if (!std::isfinite(values[i]))
      return fail("FP8G input has a non-finite value");
    amax = std::max(amax, std::fabs(values[i]));
  }
  const float scale = Fp8gScale(amax);
  if (scale == 0.0F)
    return fail("FP8G input maximum is too small for an f32 scale");
  auto* codes = static_cast<std::uint8_t*>(payload);
  if (!EncodeFp8gCodes(values, elements, scale, codes, error))
    return false;
  Fp8gTrailer(elements, scale, codes + elements);
  return true;
}

}  // namespace gufo::quant
