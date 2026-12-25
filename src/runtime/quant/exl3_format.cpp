#include "src/runtime/quant/exl3_format.hpp"

#include <bit>
#include <cstddef>
#include <cstring>
#include <vector>

#include "src/runtime/quant/ht4_store.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/rotation_metadata.hpp"
#include "src/runtime/quant/tensor_format.hpp"

namespace gufo::quant {
namespace {

constexpr unsigned kBits = 5;

bool Decode(const TensorFormatMatrix& m, std::uint64_t first_row,
            std::uint64_t rows, float* out) noexcept {
  if (m.sides.size() != 2 || m.sides[0].size() != 2 * m.cols ||
      m.sides[1].size() != 2 * m.rows || first_row != 0 || rows != m.rows)
    return false;
  return DecodeExl3(m.data, kBits, m.cols, m.rows,
                    reinterpret_cast<const std::uint16_t*>(m.sides[0].data()),
                    reinterpret_cast<const std::uint16_t*>(m.sides[1].data()),
                    out);
}

float Walsh(std::size_t i, std::size_t j) {
  return std::popcount(i & j) % 2 == 0 ? 1.0F : -1.0F;
}

/// Two by two blocks whose tiles are all zero or all one bits: every
/// value of a tile is then the codebook's for state 0 or 65,535, so the
/// rotated matrix is exact and follows from the definition, not from Decode.
TensorFormatGolden Golden() {
  constexpr std::size_t kSize = 256;
  constexpr std::size_t kTile = 16;
  constexpr std::size_t kTiles = kI4rBlock / kTile;  // a side of a block
  constexpr std::size_t kTileBytes = kTile * kTile * kBits / 8;
  constexpr float kZeros = -3.453125F;
  constexpr float kOnes = -0.6513671875F;
  const auto ones = [](std::size_t row_tile, std::size_t col_tile) {
    return (row_tile * 5 + col_tile * 3 + row_tile * col_tile) % 7 < 3;
  };
  const auto su = [](std::size_t c) { return c % 3 == 0 ? -1.0F : 1.0F; };
  const auto sv = [](std::size_t r) { return r % 5 == 0 ? -0.75F : 0.5F; };
  TensorFormatGolden golden;
  golden.rows = golden.cols = kSize;
  for (std::size_t c = 0; c < kSize / kTile; ++c)
    for (std::size_t r = 0; r < kSize / kTile; ++r)
      golden.data.insert(golden.data.end(), kTileBytes,
                         ones(r, c) ? 0xFF : 0x00);
  std::vector<std::uint8_t> in;
  std::vector<std::uint8_t> rows;
  for (std::size_t i = 0; i < kSize; ++i) {
    in.insert(in.end(), {0x00, std::uint8_t(su(i) < 0.0F ? 0xBC : 0x3C)});
    rows.insert(rows.end(), {0x00, std::uint8_t(sv(i) < 0.0F ? 0xBA : 0x38)});
  }
  golden.sides = {in, rows};
  golden.values.resize(kSize * kSize);
  for (std::size_t r = 0; r < kSize; ++r) {
    for (std::size_t c = 0; c < kSize; ++c) {
      // The Walsh functions of the other rows and columns sum to zero over
      // every tile.
      float sum = 0.0F;
      if (r % kTile == 0 && c % kTile == 0) {
        for (std::size_t i = 0; i < kTiles; ++i)
          for (std::size_t j = 0; j < kTiles; ++j)
            sum += (ones(r / kI4rBlock * kTiles + i, c / kI4rBlock * kTiles + j)
                        ? kOnes
                        : kZeros) *
                   Walsh(r / kTile % kTiles, i) * Walsh(c / kTile % kTiles, j);
      }
      golden.values[r * kSize + c] = sum * 2.0F * sv(r) * su(c);
    }
  }
  return golden;
}

}  // namespace

void Exl3TilesByBand(const std::uint8_t* stored, unsigned bits,
                     std::size_t cols, std::size_t matrix_rows,
                     std::size_t first_row, std::size_t rows,
                     std::uint8_t* out) noexcept {
  // The 8 output tiles of 128 outputs stay together.
  const std::size_t bytes = std::size_t{8} * 32 * bits;
  const std::size_t col_tiles = cols / 16;
  for (std::size_t band = 0; band < rows / 128; ++band)
    for (std::size_t c = 0; c < col_tiles; ++c)
      std::memcpy(
          out + (band * col_tiles + c) * bytes,
          stored + (c * (matrix_rows / 128) + first_row / 128 + band) * bytes,
          bytes);
}

void RegisterExl3Format() {
  RegisterTensorFormat({.id = kExl3b5,
                        .name = "EXL3-5b",
                        .block_cols = kI4rBlock,
                        .block_bytes = kI4rBlock * kBits / 8,
                        .row_group = 0,
                        .rotation_block = kI4rBlock,
                        .sides = Rotation128Signs,
                        .decode = Decode,
                        .golden = {Golden()}});
}

}  // namespace gufo::quant
