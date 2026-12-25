#include "src/runtime/quant/nvfp4_format.hpp"

#include <gufo/tensor_codec.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

constexpr std::size_t kBlockCols = kNvfp4BlockWeights;
constexpr std::size_t kBlockBytes = kNvfp4BlockBytes;

bool Decode(const TensorFormatMatrix& m, std::uint64_t first_row,
            std::uint64_t rows, float* out) noexcept {
  const std::uint64_t blocks = m.cols / kBlockCols;
  return gufo_nvfp4_decode(m.data + first_row * blocks * kBlockBytes,
                           rows * blocks, out) == GUFO_TENSOR_CODEC_OK;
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
      golden.data[kNvfp4ScaleBytes + 8 * g + i] =
          static_cast<std::uint8_t>(i | (8 + i) << 4);
      golden.values[16 * g + i] = kScales[g] * kValues[i];
      if (i != 0)
        golden.values[16 * g + 8 + i] = -kScales[g] * kValues[i];
    }
  }
  golden.data[kBlockBytes] = 0x7F;
  golden.data[kBlockBytes + kNvfp4ScaleBytes] = 0x21;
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
