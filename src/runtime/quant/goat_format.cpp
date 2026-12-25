#include "src/runtime/quant/goat_format.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/rotation_metadata.hpp"
#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

constexpr std::size_t kMasterWeights = 256;

/// Bytes of the gains and offsets of `weights` weights of a row.
constexpr std::size_t PairBytes(std::size_t weights,
                                std::size_t group) noexcept {
  return (weights / group + 1) / 2 * 3;
}

float HalfAt(const std::uint8_t* halves, std::size_t i) noexcept {
  std::uint16_t half = 0;
  std::memcpy(&half, halves + 2 * i, sizeof(half));
  return Fp16ToFloat(half);
}

template<std::size_t kGroup>
bool Decode(const TensorFormatMatrix& m, std::uint64_t first_row,
            std::uint64_t rows, float* out) noexcept {
  const std::size_t cols = m.cols;
  if (first_row != 0 || rows != m.rows || rows % kI4rBlock != 0 ||
      cols % kI4rBlock != 0 || m.sides.size() != 2 ||
      m.sides[0].size() != 2 * cols || m.sides[1].size() != 2 * rows)
    return false;
  const std::size_t weights = rows * cols;
  const std::size_t row_pairs = PairBytes(cols, kGroup);
  const std::size_t row_masters = (cols + kMasterWeights - 1) / kMasterWeights;
  const std::uint8_t* codes = m.data;
  const std::uint8_t* pairs = codes + weights / 2;
  const std::uint8_t* masters = pairs + rows * row_pairs;
  for (std::size_t n = 0; n < weights / kGroup; ++n) {
    const std::size_t row = n / (cols / kGroup);
    const std::size_t g = n % (cols / kGroup);
    const std::uint8_t* p = pairs + row * row_pairs + g / 2 * 3;
    const unsigned pair = g % 2 == 0 ? p[0] | (p[1] & 0xFU) << 8
                                     : p[1] >> 4 | unsigned{p[2]} << 4;
    const std::size_t master = row * row_masters + g * kGroup / kMasterWeights;
    const float gain =
        HalfAt(masters, 2 * master) * static_cast<float>(pair & 63U);
    const float offset =
        HalfAt(masters, 2 * master + 1) * static_cast<float>(pair >> 6);
    for (std::size_t i = n * kGroup; i < (n + 1) * kGroup; ++i) {
      const std::size_t at = i % kI4rBlock;
      const std::uint8_t byte = codes[i / kI4rBlock * 64 + at % 64];
      const int code = at < 64 ? byte & 0xF : byte >> 4;
      out[i] = gain * static_cast<float>(code) - offset;
    }
  }
  // W = diag(sv) * H * M * H * diag(su); the two factors 1/sqrt(128) are
  // applied together, exactly.
  for (std::size_t i = 0; i < weights; i += kI4rBlock)
    Fwht128(out + i);
  for (std::size_t band = 0; band < rows; band += kI4rBlock) {
    for (std::size_t step = 1; step < kI4rBlock; step *= 2) {
      for (std::size_t r = 0; r < kI4rBlock; ++r) {
        if ((r & step) != 0)
          continue;
        float* a = out + (band + r) * cols;
        float* b = a + step * cols;
        for (std::size_t c = 0; c < cols; ++c) {
          const float x = a[c];
          a[c] = x + b[c];
          b[c] = x - b[c];
        }
      }
    }
  }
  for (std::size_t r = 0; r < rows; ++r) {
    const float sv = HalfAt(m.sides[1].data(), r) / float{kI4rBlock};
    for (std::size_t c = 0; c < cols; ++c)
      out[r * cols + c] *= sv * HalfAt(m.sides[0].data(), c);
  }
  return true;
}

float Walsh(std::size_t i, std::size_t j) {
  return std::popcount(i & j) % 2 == 0 ? 1.0F : -1.0F;
}

/// One matrix of 128 rows of `cols` weights with two groups set: codes in both
/// nibbles, gains, offsets, both masters and signs. The values follow from the
/// definition of the transform, not from Decode, and are exact.
TensorFormatGolden Golden(std::size_t group, std::size_t cols) {
  constexpr std::size_t kRows = 128;
  const std::size_t weights = kRows * cols;
  const std::size_t row_pairs = PairBytes(cols, group);
  const std::size_t row_masters = (cols + kMasterWeights - 1) / kMasterWeights;
  TensorFormatGolden golden;
  golden.rows = kRows;
  golden.cols = cols;
  const std::size_t pairs = weights / 2;
  const std::size_t masters = pairs + kRows * row_pairs;
  golden.data.resize(masters + kRows * row_masters * 4);
  std::vector<std::uint8_t> su(2 * cols);
  std::vector<std::uint8_t> sv(2 * kRows);
  const auto sign = [](std::size_t i) { return i % 3 == 0 ? -1.0F : 1.0F; };
  const auto put_sign = [&](std::vector<std::uint8_t>& to, std::size_t i) {
    to[2 * i + 1] = sign(i) < 0.0F ? 0xBC : 0x3C;
  };
  for (std::size_t c = 0; c < cols; ++c)
    put_sign(su, c);
  for (std::size_t r = 0; r < kRows; ++r)
    put_sign(sv, r);
  golden.sides = {su, sv};
  golden.values.resize(weights);
  // The first group of row 3, then the last group of row 77.
  const std::size_t groups = cols / group;
  for (const auto& [row, g, gain, offset] :
       {std::array<std::size_t, 4>{3, 0, 5, 33},
        std::array<std::size_t, 4>{77, groups - 1, 62, 7}}) {
    const std::size_t first = row * cols + g * group;
    const unsigned pair = static_cast<unsigned>(gain | offset << 6);
    std::uint8_t* p = golden.data.data() + pairs + row * row_pairs + g / 2 * 3;
    const unsigned shifted = g % 2 == 0 ? pair : pair << 12;
    for (std::size_t b = 0; b < 3; ++b)
      p[b] |= static_cast<std::uint8_t>(shifted >> (8 * b));
    // Masters 2 and 0.5.
    std::uint8_t* half = golden.data.data() + masters +
                         (row * row_masters + g * group / kMasterWeights) * 4;
    half[1] = 0x40;
    half[3] = 0x38;
    std::array<float, kI4rBlock> spectrum{};
    for (std::size_t i = 0; i < group; ++i) {
      const std::size_t code = (i * 7 + row) % 16;
      const std::size_t at = (first + i) % kI4rBlock;
      golden.data[(first + i) / kI4rBlock * 64 + at % 64] |=
          static_cast<std::uint8_t>(at < 64 ? code : code << 4);
      const float value = 2.0F * static_cast<float>(gain * code) -
                          0.5F * static_cast<float>(offset);
      for (std::size_t c = 0; c < kI4rBlock; ++c)
        spectrum[c] += value * Walsh(at, c);
    }
    const std::size_t block = first % cols / kI4rBlock * kI4rBlock;
    for (std::size_t r = 0; r < kRows; ++r) {
      for (std::size_t c = 0; c < kI4rBlock; ++c)
        golden.values[r * cols + block + c] += spectrum[c] * Walsh(row, r);
    }
  }
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < cols; ++c)
      golden.values[r * cols + c] *= sign(r) * sign(c) / 128.0F;
  }
  return golden;
}

template<std::size_t kGroup>
void Register(std::uint32_t id, const char* name) {
  RegisterTensorFormat({.id = id,
                        .name = name,
                        .block_cols = kMasterWeights,
                        .block_bytes = 132 + PairBytes(kMasterWeights, kGroup),
                        .tail_cols = kI4rBlock,
                        .tail_bytes = 68 + PairBytes(kI4rBlock, kGroup),
                        .row_group = 0,
                        .rotation_block = kI4rBlock,
                        .sides = Rotation128Signs,
                        .decode = Decode<kGroup>,
                        .golden = {Golden(kGroup, 256), Golden(kGroup, 384)}});
}

}  // namespace

void RegisterGoatFormats() {
  Register<128>(kGoat4s7, "Goat4s7");
  Register<64>(kGoat4s6, "Goat4s6");
  Register<32>(kGoat4s5, "Goat4s5");
}

}  // namespace gufo::quant
