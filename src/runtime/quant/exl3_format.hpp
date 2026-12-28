#ifndef GUFO_RUNTIME_QUANT_EXL3_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_EXL3_FORMAT_HPP_

#include <cstddef>
#include <cstdint>

#include "src/runtime/quant/format_ids.hpp"

namespace gufo::quant {

// EXL3 matrices (https://github.com/turboderp-org/exllamav3) with the mul1
// codebook and transforms of 128 on both sides. A GGUF tensor holds the bytes
// of EXL3's `trellis`: tiles of 16 inputs x 16 outputs of 32 bytes per bit,
// all output tiles of an input tile together. Its input and output signs
// (rotation_metadata.hpp) are `suh` and `svh`, whose magnitudes scale the
// weights. Tiles are coded as the ht store of the public hgn-spec v1.1.0
// (STORAGE.md), but value i has the place Exl3PlaceOf(i) in its tile.
//
// EXL3-5b (5 bits per value) has a decoder.

struct Exl3Place {
  int output;
  int input;
};

/// Where value i of a tile belongs. The kernels are checked against it when
/// they are compiled, and the decoder in its test.
[[nodiscard]] constexpr Exl3Place Exl3PlaceOf(int i) noexcept {
  return {.output = i / 32 + i / 4 % 2 * 8,
          .input = i / 8 % 4 * 2 + i % 2 + i / 2 % 2 * 8};
}

/// Copies the tiles of outputs [first_row, first_row + rows), whole groups of
/// 128 of a matrix of `matrix_rows` outputs by `cols` inputs, from the stored
/// order to the one the kernels read: by 128 outputs, then input tile, then
/// output tile.
void Exl3TilesByBand(const std::uint8_t* stored, unsigned bits,
                     std::size_t cols, std::size_t matrix_rows,
                     std::size_t first_row, std::size_t rows,
                     std::uint8_t* out) noexcept;

/// Registers the format (tensor_format.hpp). Repeating it is harmless.
void RegisterExl3Format();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_EXL3_FORMAT_HPP_
