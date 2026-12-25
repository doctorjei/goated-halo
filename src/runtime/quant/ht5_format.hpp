#ifndef GUFO_RUNTIME_QUANT_HT5_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_HT5_FORMAT_HPP_

#include <cstdint>

namespace gufo::quant {

// HT5: the ht store (ht4_store.hpp) at 5 bits per value, in tiles of 160
// bytes. Codebook, tile order and rotation are kHT4's; the magnitude of each
// row is in its output vector.
inline constexpr std::uint32_t kHt5 = 132;

/// Registers the format (tensor_format.hpp). Repeating it is harmless.
void RegisterHt5Format();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_HT5_FORMAT_HPP_
