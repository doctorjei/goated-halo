#ifndef GUFO_RUNTIME_QUANT_GGML_QUANTIZE_HPP_
#define GUFO_RUNTIME_QUANT_GGML_QUANTIZE_HPP_

#include <cstddef>
#include <string>

namespace gufo::quant {

// Encoders for the GGML block formats of ggml_dequant.hpp, written from the
// reference quantizers of ggml (ggml-quants.c, MIT License, Copyright (c)
// 2023-2024 The ggml authors). They take no importance matrix.

/// Encodes `k` f32 values (a multiple of 256) as k / 256 block_q6_K into
/// `dst`, as ggml's quantize_row_q6_K_ref does: each 16-value sub-block gets
/// the scale make_qx_quants(16, 32, ..., rmse_type 1) finds, the block's
/// largest-magnitude sub-block scale sets the f16 d = -max / 128, the
/// sub-block scales become int8 multiples of d, and each value takes the
/// nearest 6-bit code for its sub-block's scale. DequantizeQ6_K decodes it.
/// Returns false with `error` set when k is not a multiple of 256, a value is
/// not finite, or a block's d overflows f16.
bool QuantizeQ6_K(const float* src, void* dst, std::size_t k,
                  std::string* error) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_GGML_QUANTIZE_HPP_
