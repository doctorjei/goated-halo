#ifndef GUFO_RUNTIME_QUANT_NVFP4_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_NVFP4_FORMAT_HPP_

#include <cstdint>

namespace gufo::quant {

/// GGML's NVFP4: per 64 weights, a scale in unsigned E4M3 for each 16 (4
/// bytes), then the weights in E2M1 (32 bytes). Byte b of a group of 16 holds
/// weight b in its low nibble and weight 8 + b in its high one.
inline constexpr std::uint32_t kNvfp4Id = 40;
inline constexpr int kNvfp4BlockWeights = 64;
inline constexpr int kNvfp4ScaleBytes = 4;
inline constexpr int kNvfp4BlockBytes = 36;

/// Registers the format (tensor_format.hpp). Repeating it is harmless.
void RegisterNvfp4Format();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_NVFP4_FORMAT_HPP_
