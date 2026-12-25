#ifndef GUFO_RUNTIME_QUANT_HT4_STORE_HPP_
#define GUFO_RUNTIME_QUANT_HT4_STORE_HPP_

#include <cstddef>
#include <cstdint>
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
/// The 256 trellis states of one ht tile of `b` bits per value (3 to 5), in
/// value order.
void HtTileStates(const std::uint8_t* tile, unsigned b,
                  std::uint16_t* states) noexcept;

/// Decodes rows [first_row, first_row + rows), whole 128-row bands, of an ht
/// matrix of `b` bits per value to f32 on this thread. `su` and `sv` are the
/// whole matrix's. False for a shape ht does not hold.
bool DecodeHtRows(const std::uint8_t* payload, unsigned b, std::uint64_t cols,
                  std::uint64_t first_row, std::uint64_t rows,
                  const std::uint16_t* su, const std::uint16_t* sv,
                  float* out) noexcept;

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

/// `count` f16 values (whole 32-value blocks) as GGUF Q8_0 blocks of 34
/// bytes (f16 scale d, then 32 int8 codes q; the value is q * d): d = amax /
/// 127 in f32, stored as f16; q = 127 x / amax rounded to the nearest integer,
/// halves away from zero, decided exactly (lround(x * (1 / d)) can miss an
/// exact tie by the rounding of 1 / d).
void QuantizeHalfToQ8_0(const std::uint16_t* f16, std::size_t count,
                        std::uint8_t* out) noexcept;
/// DecodeHt4ToF16's rows as Q8_0 blocks (QuantizeHalfToQ8_0), cols / 32 a
/// row: what the GPU's wide-pass Q8_0 decode makes of its own f16 decode.
bool DecodeHt4ToQ8_0(const void* payload, std::uint64_t cols,
                     std::uint64_t rows, const std::uint16_t* su,
                     const std::uint16_t* sv, std::uint8_t* out,
                     std::string* error, unsigned threads = 0) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_HT4_STORE_HPP_
