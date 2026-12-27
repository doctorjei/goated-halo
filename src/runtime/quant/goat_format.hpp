#ifndef GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

#include "src/runtime/quant/format_ids.hpp"

namespace gufo::quant {

// Goat (Gain-Offset-Angle Tensor): 4-bit or 3-bit codes with a 6-bit gain and
// a 6-bit offset per group of 2^n weights, in slabs of one matrix each. For a
// matrix of R rows of K weights (K and R multiples of 128), row by row:
//
//   4-bit codes       R * K / 2 bytes; per 128 weights, byte b holds weight b
//                     in its low nibble and weight 64 + b in its high nibble
//   or 3-bit codes    R * K * 3 / 8 bytes: the bytes above, but of every 16
//                     only the first 12, whose nibbles have room for one more
//                     bit. Bit j of the nibbles in the last four is the top
//                     bit of those in the j-th four
//   gains, offsets    12 bits per group, gain | offset << 6; two groups in
//                     3 bytes, the first in the low bits; a row with an odd
//                     number of groups leaves the last 12 bits unused
//   masters           per 256 weights an f16 gain and an f16 offset; the last
//                     128 of a row that is no multiple of 256 have their own
//
// A code c stands for m = master_gain * gain * c - master_offset * offset, an
// entry of the matrix M rotated as rotation_metadata.hpp describes, both
// sides in blocks of 128.
//
// Goat<bits>s<n> is any of these; the decoder and the kernels take the bits
// and the group from its id.

/// Every Goat format: 3 or 4 bits, groups of 2^5 to 2^7 weights.
inline constexpr auto kGoatFormats = [] {
  std::array<std::uint32_t, 6> ids{};
  std::size_t at = 0;
  for (std::uint32_t bits = 3; bits <= 4; ++bits) {
    for (std::uint32_t log2_group = 5; log2_group <= 7; ++log2_group)
      ids[at++] = FormatId(kGoatStream, bits, log2_group);
  }
  return ids;
}();

/// Weights per group of a Goat format, or zero for another id.
[[nodiscard]] constexpr std::uint32_t GoatGroup(std::uint32_t id) noexcept {
  for (const std::uint32_t goat : kGoatFormats) {
    if (id == goat)
      return 1U << (id >> 8 & 0xF);
  }
  return 0;
}

/// Where the parts of such a matrix are, in bytes. The kernels read by it, and
/// so are the golden blocks laid out that the decoder must match.
struct GoatLayout {
  std::size_t bits;
  std::size_t group;
  std::size_t cols;

  [[nodiscard]] constexpr std::size_t RowCodes() const {
    return cols / 8 * bits;
  }
  [[nodiscard]] constexpr std::size_t RowPairs() const {
    return (cols / group + 1) / 2 * 3;
  }
  [[nodiscard]] constexpr std::size_t RowMasters() const {
    return (cols + 255) / 256 * 4;
  }
  [[nodiscard]] constexpr std::size_t RowBytes() const {
    return RowCodes() + RowPairs() + RowMasters();
  }

  /// Row `row` of each part, from the start of a matrix of `rows` rows.
  [[nodiscard]] constexpr std::size_t Codes(std::size_t row) const {
    return row * RowCodes();
  }
  [[nodiscard]] constexpr std::size_t Pairs(std::size_t rows,
                                            std::size_t row) const {
    return rows * RowCodes() + row * RowPairs();
  }
  [[nodiscard]] constexpr std::size_t Masters(std::size_t rows,
                                              std::size_t row) const {
    return rows * (RowCodes() + RowPairs()) + row * RowMasters();
  }

  /// In a row's part: the three bytes with group g, and the masters of the
  /// block of 128 weights b.
  [[nodiscard]] static constexpr int Pair(int g) { return g / 2 * 3; }
  [[nodiscard]] static constexpr int Master(int b) { return b / 2 * 4; }
};

/// Registers these formats (tensor_format.hpp). Repeating it is harmless.
void RegisterGoatFormats();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
