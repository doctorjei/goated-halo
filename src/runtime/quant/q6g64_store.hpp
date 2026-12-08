#ifndef GUFO_RUNTIME_QUANT_Q6G64_STORE_HPP_
#define GUFO_RUNTIME_QUANT_Q6G64_STORE_HPP_

#include <cstdint>
#include <string>

namespace gufo::quant {

// kQ6G64: the q6g64 store of the public hgn-spec v1.1.0 (MIT OR CC-BY-4.0,
// STORAGE.md). Each value is code * scale + bias with a 6-bit code and an f16
// (scale, bias) per 64 values. A row of K values is K/2 low-nibble bytes
// (value 2j low, 2j+1 high), K/4 bytes of high bit pairs and K/64 records,
// padded to 16 bytes so rows stay aligned for vector loads.
// tests/runtime/quant/q6g64_store_test.cpp checks the decoder against the
// spec's TEST-VECTORS.md.

/// Decodes a kQ6G64 tensor of `rows` rows of `cols` values into row-major f32
/// (`out`) or f16 bits (`out16`), using up to `threads` threads (0: hardware
/// concurrency). Returns false with `error` set on a shape the store refuses.
bool DecodeQ6g64(const void* payload, std::uint64_t cols, std::uint64_t rows,
                 float* out, std::string* error, unsigned threads = 0) noexcept;
bool DecodeQ6g64ToF16(const void* payload, std::uint64_t cols,
                      std::uint64_t rows, std::uint16_t* out16,
                      std::string* error, unsigned threads = 0) noexcept;

/// Encodes row-major f32 `w` (`rows` x `cols`) as a kQ6G64 `payload` of rows
/// padded rows: per group of 64, the f16 (scale, bias) with the smallest
/// squared error among the min/max range and two ranges shrunk toward the
/// median. The payload does not depend on `threads`. Returns false with
/// `error` set on a shape the store refuses or a NaN input.
bool EncodeQ6g64(const float* w, std::uint64_t cols, std::uint64_t rows,
                 void* payload, std::string* error,
                 unsigned threads = 0) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_Q6G64_STORE_HPP_
