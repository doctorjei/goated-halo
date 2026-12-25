#ifndef GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_

#include <cstdint>

namespace gufo::quant {

// Goat (Gain-Offset-Angle Tensor): 4-bit codes with a 6-bit gain and a 6-bit
// offset per group of 2^n weights, in slabs of one matrix each. For a matrix
// of R rows of K weights (K a multiple of 256, R of 128), row by row:
//
//   codes             R * K / 2 bytes; per 128 weights, byte b holds weight b
//                     in its low nibble and weight 64 + b in its high nibble
//   gains, offsets    12 bits per group, gain | offset << 6; two groups in
//                     3 bytes, the first in the low bits
//   masters           per 256 weights an f16 gain and an f16 offset
//
// A code c stands for m = master_gain * gain * c - master_offset * offset, an
// entry of the matrix M rotated as rotation_metadata.hpp describes, both
// sides in blocks of 128.
inline constexpr std::uint32_t kGoat4s7 = 129;  ///< Groups of 128.
inline constexpr std::uint32_t kGoat4s6 = 130;  ///< Groups of 64.
inline constexpr std::uint32_t kGoat4s5 = 131;  ///< Groups of 32.

/// Weights per group of a Goat format, or zero for another id.
[[nodiscard]] constexpr std::uint32_t GoatGroup(std::uint32_t id) noexcept {
  return id == kGoat4s7 ? 128 : id == kGoat4s6 ? 64 : id == kGoat4s5 ? 32 : 0;
}

/// Registers the three formats (tensor_format.hpp). Repeating it is harmless.
void RegisterGoatFormats();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
