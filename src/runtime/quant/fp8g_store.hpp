#ifndef GUFO_RUNTIME_QUANT_FP8G_STORE_HPP_
#define GUFO_RUNTIME_QUANT_FP8G_STORE_HPP_

#include <cstdint>
#include <string>

namespace gufo::quant {

// kFP8G: the fp8g store of the public hgn-spec v1.1.0 (MIT OR CC-BY-4.0,
// STORAGE.md). Each value is fp8(code) * scale: one byte per value (sign bit
// 0x80, 4 exponent bits with bias 7, 3 mantissa bits, subnormals at exponent
// 0, no infinities or NaNs, so 0x7F = 480), the codes zero padded to a
// multiple of 64 bytes, then one f32 scale for the whole tensor. The store is
// flat; a table of rows is its row-major values.

/// The unscaled value of an fp8 code.
[[nodiscard]] float Fp8Value(std::uint8_t code) noexcept;

/// Decodes a kFP8G payload of `elements` values (with its trailing scale)
/// into f32 `out`. Returns false with `error` set on a non-finite scale or a
/// count the size rule refuses.
bool DecodeFp8g(const void* payload, std::uint64_t elements, float* out,
                std::string* error) noexcept;

/// The scale of a tensor whose largest |v| is `max_abs`: max_abs / 480
/// rounded to f32, or 1 / 480 when max_abs is 0. Returns 0 when max_abs is
/// too small for an f32 scale.
[[nodiscard]] float Fp8gScale(float max_abs) noexcept;

/// Encodes `elements` f32 values with a given `scale` as `elements` codes
/// (no padding or scale), each the code nearest |v| / scale, ties to the
/// smaller magnitude; values beyond 480 * scale take the largest code. With
/// Fp8gScale and Fp8gTrailer, a tensor too large for memory is encoded in
/// pieces: the codes do not depend on how the values are split. Returns false
/// with `error` set on non-finite input.
bool EncodeFp8gCodes(const float* values, std::uint64_t elements, float scale,
                     std::uint8_t* codes, std::string* error) noexcept;

/// Writes what follows the codes of a kFP8G payload of `elements` values:
/// zero padding, then `scale`. `trailer` is the payload at byte `elements`
/// and takes core::EncodedSizeBytes(kFP8G, elements) - elements bytes.
void Fp8gTrailer(std::uint64_t elements, float scale, void* trailer) noexcept;

/// Encodes `elements` f32 values as a kFP8G payload of
/// core::EncodedSizeBytes(kFP8G, elements) bytes. The scale is max |v| / 480
/// (1 / 480 for an all-zero tensor) and each value takes the code nearest
/// |v| / scale, ties to the smaller magnitude. Returns false with `error` set
/// on non-finite input or a maximum too small for an f32 scale.
bool EncodeFp8g(const float* values, std::uint64_t elements, void* payload,
                std::string* error) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_FP8G_STORE_HPP_
