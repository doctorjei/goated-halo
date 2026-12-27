#include "src/runtime/quant/goat_format.hpp"

#include <gufo/tensor_codec.h>

#include <array>
#include <bit>
#include <cstddef>
#include <utility>
#include <vector>

#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/rotation_metadata.hpp"
#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

template<std::size_t kBits, std::size_t kGroup>
bool Decode(const TensorFormatMatrix& m, std::uint64_t first_row,
            std::uint64_t rows, float* out) noexcept {
  if (first_row != 0 || rows != m.rows || m.sides.size() != 2 ||
      m.sides[0].size() != 2 * m.cols || m.sides[1].size() != 2 * rows)
    return false;
  return gufo_goat_decode(
             {.bits = kBits, .group = kGroup, .rows = rows, .cols = m.cols},
             m.data, m.sides[0].data(), m.sides[1].data(),
             out) == GUFO_TENSOR_CODEC_OK;
}

float Walsh(std::size_t i, std::size_t j) {
  return std::popcount(i & j) % 2 == 0 ? 1.0F : -1.0F;
}

/// Adds the code of weight `at` of a block to the block's zeroed codes.
void PutCode(std::uint8_t* block, std::size_t bits, std::size_t at,
             std::size_t code) {
  const std::size_t byte = at % 64, nibble = at / 64 * 4;
  if (bits == 4) {
    block[byte] |= static_cast<std::uint8_t>(code << nibble);
    return;
  }
  std::uint8_t* quarter = block + byte / 16 * 12;
  if (byte % 16 < 12) {
    quarter[byte % 16] |= static_cast<std::uint8_t>(code << nibble);
    return;
  }
  for (std::size_t j = 0; j < 3; ++j)
    quarter[4 * j + byte % 4] |=
        static_cast<std::uint8_t>((code >> j & 1) << (nibble + 3));
}

/// One matrix of 128 rows of `cols` weights with two groups set: codes in both
/// nibbles, gains, offsets, both masters and signs. The values follow from the
/// definition of the transform, not from Decode, and are exact.
TensorFormatGolden Golden(std::size_t bits, std::size_t group,
                          std::size_t cols) {
  constexpr std::size_t kRows = 128;
  const std::size_t weights = kRows * cols;
  const GoatLayout layout{.bits = bits, .group = group, .cols = cols};
  TensorFormatGolden golden;
  golden.rows = kRows;
  golden.cols = cols;
  golden.data.resize(kRows * layout.RowBytes());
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
    std::uint8_t* p = golden.data.data() + layout.Pairs(kRows, row) +
                      GoatLayout::Pair(static_cast<int>(g));
    const unsigned shifted = g % 2 == 0 ? pair : pair << 12;
    for (std::size_t b = 0; b < 3; ++b)
      p[b] |= static_cast<std::uint8_t>(shifted >> (8 * b));
    // Masters 2 and 0.5.
    std::uint8_t* half =
        golden.data.data() + layout.Masters(kRows, row) +
        GoatLayout::Master(static_cast<int>(g * group / kI4rBlock));
    half[1] = 0x40;
    half[3] = 0x38;
    std::array<float, kI4rBlock> spectrum{};
    for (std::size_t i = 0; i < group; ++i) {
      const std::size_t code = (i * 7 + row) % (std::size_t{1} << bits);
      const std::size_t at = (first + i) % kI4rBlock;
      PutCode(golden.data.data() + layout.Codes(row) +
                  (g * group + i) / kI4rBlock * (kI4rBlock / 8 * bits),
              bits, at, code);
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

template<std::uint32_t kId>
void Register() {
  constexpr std::size_t kBits = FormatBits(kId);
  constexpr std::size_t kGroup = GoatGroup(kId);
  const GufoTensorLayout layout = gufo_goat_layout(kBits, kGroup);
  RegisterTensorFormat(
      {.id = kId,
       .name = FormatIdName(kId),
       .block_cols = layout.block_weights,
       .block_bytes = layout.block_bytes,
       .tail_cols = layout.tail_weights,
       .tail_bytes = layout.tail_bytes,
       .row_group = 0,
       .rotation_block = layout.rotation_block,
       .sides = Rotation128Signs,
       .decode = Decode<kBits, kGroup>,
       .golden = {Golden(kBits, kGroup, 256), Golden(kBits, kGroup, 384)}});
}

}  // namespace

void RegisterGoatFormats() {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (Register<kGoatFormats[I]>(), ...);
  }(std::make_index_sequence<kGoatFormats.size()>{});
}

}  // namespace gufo::quant
