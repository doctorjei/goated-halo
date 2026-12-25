#ifndef GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_

#include <cstdint>

#include "src/runtime/quant/format_ids.hpp"

namespace gufo::quant {

// Goat (Gain-Offset-Angle Tensor): 4-bit codes with a 6-bit gain and a 6-bit
// offset per group of 2^n weights, in slabs of one matrix each. For a matrix
// of R rows of K weights (K and R multiples of 128), row by row:
//
//   codes             R * K / 2 bytes; per 128 weights, byte b holds weight b
//                     in its low nibble and weight 64 + b in its high nibble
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
// Goat4s7, Goat4s6 and Goat4s5 (groups of 128, 64 and 32) have decoders.

/// Weights per group of a Goat format, or zero for another id.
[[nodiscard]] constexpr std::uint32_t GoatGroup(std::uint32_t id) noexcept {
  return id == kGoat4s7 ? 128 : id == kGoat4s6 ? 64 : id == kGoat4s5 ? 32 : 0;
}

/// Registers the three formats (tensor_format.hpp). Repeating it is harmless.
void RegisterGoatFormats();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_GOAT_FORMAT_HPP_
