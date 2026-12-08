#ifndef GUFO_RUNTIME_QUANT_I4R128_STORE_HPP_
#define GUFO_RUNTIME_QUANT_I4R128_STORE_HPP_

#include <cstdint>
#include <string>

namespace gufo::quant {

// kI4R128 tensors of whole weight matrices. A matrix W [rows x cols] is
// stored as M = Hn * diag(sv) * W * diag(su) * Hn (i4r_rotation.hpp) in
// blocks of 128 consecutive values of a row: 64 bytes of 4-bit codes (byte b
// holds value b in its low nibble and value 64 + b in its high nibble), then
// an f16 scale d; a value is (code - 8) * d. The encoder writes the same
// bytes as tools/i4r128/i4r128.py quantize_matrix.

/// Encoded bytes of a rows x cols matrix; 0 when a dim is not a positive
/// multiple of 128.
[[nodiscard]] std::uint64_t I4r128Bytes(std::uint64_t cols,
                                        std::uint64_t rows) noexcept;

/// Encodes W (row-major f32) with sign vectors `su` (cols) and `sv` (rows)
/// into `payload` (I4r128Bytes bytes), using up to `threads` threads (0:
/// hardware concurrency). Returns false with `error` set on a refused shape,
/// a non-finite value, or a rotated value too large for f32.
bool EncodeI4r128(const float* w, std::uint64_t cols, std::uint64_t rows,
                  const float* su, const float* sv, void* payload,
                  std::string* error, unsigned threads = 0) noexcept;

/// Decodes `payload` back to W (row-major f32), undoing the rotation.
bool DecodeI4r128(const void* payload, std::uint64_t cols, std::uint64_t rows,
                  const float* su, const float* sv, float* w,
                  std::string* error, unsigned threads = 0) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_I4R128_STORE_HPP_
