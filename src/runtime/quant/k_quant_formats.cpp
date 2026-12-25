#include "src/runtime/quant/k_quant_formats.hpp"

#include <cstddef>
#include <cstdint>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

constexpr std::size_t kBlockCols = 256;
constexpr std::size_t kBlockBytes = sizeof(block_q6_K);
static_assert(kBlockBytes == 210);

bool DecodeQ6K(const TensorFormatMatrix& m, std::uint64_t first_row,
               std::uint64_t rows, float* out) noexcept {
  const std::size_t row_bytes = m.cols / kBlockCols * kBlockBytes;
  DequantizeQ6_K(m.data + first_row * row_bytes, out, rows * m.cols);
  return true;
}

/// Two rows of one block, from the format's definition: 128 bytes of low
/// nibbles, 64 of high bit pairs, a signed scale per 16 weights and an f16
/// scale. A weight is scale * scale of its 16 * (code - 32).
TensorFormatGolden GoldenQ6K() {
  constexpr std::size_t kRows = 2;
  TensorFormatGolden golden;
  golden.rows = kRows;
  golden.cols = kBlockCols;
  golden.data.resize(kRows * kBlockBytes);
  for (std::size_t r = 0; r < kRows; ++r) {
    std::uint8_t* block = golden.data.data() + r * kBlockBytes;
    block[209] = r == 0 ? 0x3C : 0xB8;  // 1 and -0.5
    const float scale = r == 0 ? 1.0F : -0.5F;
    for (std::size_t i = 0; i < kBlockCols; ++i) {
      const std::size_t code = (i * 5 + i / 64 + r) % 64;
      const int group_scale = static_cast<int>(i / 16) * 17 - 128;
      block[192 + i / 16] = static_cast<std::uint8_t>(group_scale);
      // Each 128 weights are four runs of 32: the runs share the bytes of high
      // bits, and runs 0 and 2, and 1 and 3, the bytes of low nibbles.
      const std::size_t half = i / 128, run = i % 128 / 32, at = i % 32;
      block[half * 64 + run % 2 * 32 + at] |=
          static_cast<std::uint8_t>((code & 15) << (run / 2 * 4));
      block[128 + half * 32 + at] |=
          static_cast<std::uint8_t>((code >> 4) << (run * 2));
      golden.values.push_back(scale * static_cast<float>(group_scale) *
                              (static_cast<float>(code) - 32.0F));
    }
  }
  return golden;
}

}  // namespace

void RegisterQ6KFormat() {
  RegisterTensorFormat({.id = static_cast<std::uint32_t>(core::GgmlType::kQ6_K),
                        .name = "Q6_K",
                        .ggml_id = true,
                        .block_cols = kBlockCols,
                        .block_bytes = kBlockBytes,
                        .decode = DecodeQ6K,
                        .golden = {GoldenQ6K()}});
}

}  // namespace gufo::quant
