#include "src/runtime/quant/nvfp4_format.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

constexpr std::size_t kBlockCols = 64;
constexpr std::size_t kBlockBytes = 36;
constexpr std::size_t kGroup = 16;

/// Twice the E2M1 values, whose halves the scale takes.
constexpr std::array<std::int8_t, 16> kCodes = {0, 1,  2,  3,  4,  6,  8,  12,
                                                0, -1, -2, -3, -4, -6, -8, -12};

/// Half an unsigned E4M3 scale; its NaN counts as zero, as in GGML.
float HalfScale(std::uint8_t bits) {
  if (bits == 0x7F)
    return 0.0F;
  const int exponent = bits >> 3;
  const auto mantissa = static_cast<float>(bits & 7);
  return exponent == 0 ? std::ldexp(mantissa, -10)
                       : std::ldexp(8.0F + mantissa, exponent - 11);
}

bool Decode(const TensorFormatMatrix& m, std::uint64_t first_row,
            std::uint64_t rows, float* out) noexcept {
  const std::uint64_t blocks = m.cols / kBlockCols;
  const std::uint8_t* block = m.data + first_row * blocks * kBlockBytes;
  for (std::uint64_t b = 0; b < rows * blocks; ++b, block += kBlockBytes) {
    for (std::size_t g = 0; g < kBlockCols / kGroup; ++g, out += kGroup) {
      if (block[g] > 0x7F)
        return false;
      const float scale = HalfScale(block[g]);
      const std::uint8_t* codes = block + 4 + g * kGroup / 2;
      for (std::size_t i = 0; i < kGroup / 2; ++i) {
        out[i] = scale * static_cast<float>(kCodes[codes[i] & 0xF]);
        out[kGroup / 2 + i] = scale * static_cast<float>(kCodes[codes[i] >> 4]);
      }
    }
  }
  return true;
}

/// Two rows of one block: every code under scales 1, 2, 1.125 and the smallest
/// one, then the scale of 0x7F and zeros.
TensorFormatGolden Golden() {
  TensorFormatGolden golden;
  golden.rows = 2;
  golden.cols = kBlockCols;
  golden.data.resize(2 * kBlockBytes);
  golden.values.resize(2 * kBlockCols);
  constexpr std::array<std::uint8_t, 4> kBits = {0x38, 0x40, 0x39, 0x01};
  constexpr std::array<float, 4> kScales = {1.0F, 2.0F, 1.125F, 0x1p-9F};
  constexpr std::array<float, 8> kValues = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
  for (std::size_t g = 0; g < 4; ++g) {
    golden.data[g] = kBits[g];
    for (std::size_t i = 0; i < 8; ++i) {
      golden.data[4 + 8 * g + i] = static_cast<std::uint8_t>(i | (8 + i) << 4);
      golden.values[16 * g + i] = kScales[g] * kValues[i];
      if (i != 0)
        golden.values[16 * g + 8 + i] = -kScales[g] * kValues[i];
    }
  }
  golden.data[kBlockBytes] = 0x7F;
  golden.data[kBlockBytes + 4] = 0x21;
  return golden;
}

}  // namespace

void RegisterNvfp4Format() {
  RegisterTensorFormat({.id = kNvfp4Id,
                        .name = "NVFP4",
                        .ggml_id = true,
                        .block_cols = kBlockCols,
                        .block_bytes = kBlockBytes,
                        .decode = Decode,
                        .golden = {Golden()}});
}

}  // namespace gufo::quant
