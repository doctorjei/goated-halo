#ifndef GUFO_RUNTIME_QUANT_K_QUANT_FORMATS_HPP_
#define GUFO_RUNTIME_QUANT_K_QUANT_FORMATS_HPP_

namespace gufo::quant {

/// Registers GGML's Q6_K (tensor_format.hpp), so a model converts it where it
/// has no kernels for it. Repeating it is harmless.
void RegisterQ6KFormat();

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_K_QUANT_FORMATS_HPP_
