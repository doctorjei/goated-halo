#ifndef GUFO_RUNTIME_QUANT_HT4_STORE_HPP_
#define GUFO_RUNTIME_QUANT_HT4_STORE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace gufo::quant {

// kHT4: the ht store of the public hgn-spec v1.1.0 (MIT OR CC-BY-4.0,
// STORAGE.md) at 4 bits per value. M, a matrix in the 128-point rotated basis,
// is trellis coded in 16 x 16 tiles of 32 * 4 bytes, 8 tiles down each
// 128-row band. The weight is W = diag(sv) * Hn * M * Hn * diag(su) as for
// I4R128, with su (cols) and sv (rows) f16 vectors; ht has no scales, so each
// row's magnitude is in sv. tests/runtime/quant/ht4_store_test.cpp checks the
// decoder against the spec's TEST-VECTORS.md.

/// The ht codebook value of a 16-bit trellis state (exactly an f16).
[[nodiscard]] float HtCodebook(std::uint16_t state) noexcept;
/// The 256 trellis states of one ht tile of `b` bits per value (3 or 4), in
/// value order.
void HtTileStates(const std::uint8_t* tile, unsigned b,
                  std::uint16_t* states) noexcept;

/// Decodes a kHT4 tensor of `rows` rows of `cols` values into row-major f32
/// (`out`) or f16 bits (`out16`), using up to `threads` threads (0: hardware
/// concurrency). `su` (cols) and `sv` (rows) are f16 bits. Returns false with
/// `error` set on a shape the store refuses.
bool DecodeHt4(const void* payload, std::uint64_t cols, std::uint64_t rows,
               const std::uint16_t* su, const std::uint16_t* sv, float* out,
               std::string* error, unsigned threads = 0) noexcept;
bool DecodeHt4ToF16(const void* payload, std::uint64_t cols, std::uint64_t rows,
                    const std::uint16_t* su, const std::uint16_t* sv,
                    std::uint16_t* out16, std::string* error,
                    unsigned threads = 0) noexcept;

/// A batch trellis search: for `tiles` tiles of 256 targets each (value
/// order), the 256 states of each whose codebook values are nearest in least
/// squares, joined in a circle. Returns false on failure.
using Ht4TileSearch = std::function<bool(
    const float* targets, std::size_t tiles, std::uint16_t* states)>;

/// Encodes row-major f32 `w` (`rows` x `cols`, both multiples of 128) as a
/// kHT4 `payload` of rows * cols / 2 bytes with its f16 rotation vectors: `su`
/// (cols) random signs from `seed`, `sv` (rows) a random sign times a row
/// scale. Each tile's states come from a least-squares trellis search; each
/// row's scale is then refitted to the decoded row. `search` replaces the
/// built-in CPU search (e.g. with a GPU one giving the same states). Returns
/// false with `error` set on a refused shape.
bool EncodeHt4(const float* w, std::uint64_t cols, std::uint64_t rows,
               std::uint64_t seed, void* payload, std::uint16_t* su,
               std::uint16_t* sv, std::string* error, unsigned threads = 0,
               const Ht4TileSearch& search = {}) noexcept;

/// Options of EncodeHt4Ldlq.
struct Ht4LdlqOptions {
  std::uint64_t seed{1};
  unsigned threads{0};
  /// Replaces the CPU trellis search (see EncodeHt4).
  Ht4TileSearch search;
  /// Damping added to the Hessian's diagonal, as a fraction of its mean.
  float damp{0.01F};
  /// Rows encoded together (a multiple of 128): more rows batch more tiles
  /// per search call and use more memory.
  std::uint32_t chunk_rows{8192};
  /// Refit each row's scale to the source row after the search.
  bool refit_rows{true};
};

/// EncodeHt4 for the output error of a known input distribution: `hessian`
/// is the cols x cols input second moment E[x x^T] (row-major f32). Columns
/// are encoded in 16-wide blocks in order, each block's targets carrying the
/// earlier blocks' errors through the block LDL factor of the rotated,
/// damped Hessian (block LDLQ), so the search minimizes
/// tr(E H E^T) instead of the plain squared error. Same outputs as EncodeHt4.
bool EncodeHt4Ldlq(const float* w, std::uint64_t cols, std::uint64_t rows,
                   const float* hessian, const Ht4LdlqOptions& options,
                   void* payload, std::uint16_t* su, std::uint16_t* sv,
                   std::string* error) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_HT4_STORE_HPP_
