// Checks src/runtime/quant/ggml_quantize's Q6_K encoder through the engine's
// own decoder (DequantizeQ6_K): an exact round trip of values on the Q6_K
// grid, the error on Gaussian and heavy-tailed rows, an all-zero block, the
// sign of a block led by a positive value, and the refusals.

#include "src/runtime/quant/ggml_quantize.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"

namespace {

namespace q = gufo::quant;

int failures = 0;

void Check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name.c_str());
  failures += ok ? 0 : 1;
}

// Encodes and decodes `x`; returns the relative RMS error, or -1 on failure.
double RoundTrip(const std::vector<float>& x, std::vector<float>* decoded) {
  std::vector<q::block_q6_K> blocks(x.size() / 256);
  std::string error;
  if (!q::QuantizeQ6_K(x.data(), blocks.data(), x.size(), &error)) {
    std::printf("  error: %s\n", error.c_str());
    return -1.0;
  }
  decoded->assign(x.size(), 0.0F);
  q::DequantizeQ6_K(blocks.data(), decoded->data(), x.size());
  double err = 0.0;
  double ref = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double d = static_cast<double>((*decoded)[i]) - x[i];
    err += d * d;
    ref += static_cast<double>(x[i]) * x[i];
  }
  return ref == 0.0 ? std::sqrt(err) : std::sqrt(err / ref);
}

}  // namespace

int main() {
  std::vector<float> got;

  // Every sub-block holds codes -32..31 times 1/16 and reaches -32: the
  // scales come out exact (d = -1/2048, sub-block scales -128), so the
  // values decode exactly.
  {
    std::vector<float> x(512);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const int c = static_cast<int>((i * 7 + i / 16) % 64) - 32;
      x[i] = static_cast<float>(i % 16 == 0 ? -32 : c) / 16.0F;
    }
    const double e = RoundTrip(x, &got);
    Check(e == 0.0, "values on the Q6_K grid decode exactly");
  }

  // Gaussian rows, as a weight matrix: 6-bit codes with 16-value scales.
  std::mt19937 rng(6);
  {
    std::normal_distribution<float> normal(0.0F, 0.02F);
    std::vector<float> x(256 * 4096);
    for (float& v : x)
      v = normal(rng);
    const double e = RoundTrip(x, &got);
    std::printf("  gaussian rel_rmse=%.5f\n", e);
    Check(e > 0.0 && e < 0.02, "gaussian rows: relative RMS error under 2%");
  }

  // Heavy tails: Student-t with 3 degrees of freedom, outliers included.
  {
    std::student_t_distribution<float> t(3.0F);
    std::vector<float> x(256 * 4096);
    for (float& v : x)
      v = 0.01F * t(rng);
    const double e = RoundTrip(x, &got);
    std::printf("  student-t(3) rel_rmse=%.5f\n", e);
    Check(e > 0.0 && e < 0.03,
          "heavy-tailed rows: relative RMS error under 3%");
  }

  // An all-zero block next to a nonzero one: the zero block is all zero
  // bytes and decodes to zeros.
  {
    std::vector<float> x(512, 0.0F);
    for (std::size_t i = 256; i < 512; ++i)
      x[i] = std::sin(static_cast<float>(i));
    std::vector<q::block_q6_K> blocks(2);
    std::string error;
    const bool ok = q::QuantizeQ6_K(x.data(), blocks.data(), x.size(), &error);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(blocks.data());
    bool zero = true;
    for (std::size_t i = 0; i < sizeof(q::block_q6_K); ++i)
      zero = zero && bytes[i] == 0;
    got.assign(512, 1.0F);
    q::DequantizeQ6_K(blocks.data(), got.data(), 512);
    bool decoded_zero = true;
    for (std::size_t i = 0; i < 256; ++i)
      decoded_zero = decoded_zero && got[i] == 0.0F;
    Check(ok && zero && decoded_zero, "an all-zero block is zero bytes");
  }

  // The largest magnitude positive: its sub-block scale is negative, so
  // the value takes code -32 (the side of the asymmetric range with one more
  // step), its int8 scale is -128 and d is positive; it decodes close.
  {
    std::vector<float> x(256);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = 0.001F * static_cast<float>(static_cast<int>(i % 13) - 6);
    x[100] = 1.0F;
    const double e = RoundTrip(x, &got);
    std::vector<q::block_q6_K> block(1);
    std::string error;
    (void)q::QuantizeQ6_K(x.data(), block.data(), x.size(), &error);
    Check(e >= 0.0 && std::fabs(got[100] - 1.0F) < 0.02F &&
              block[0].scales[100 / 16] == -128 &&
              q::Fp16ToFloat(block[0].d) > 0.0F,
          "a positive maximum takes scale -128 and decodes close");
  }

  // Refusals.
  {
    std::vector<float> x(384, 1.0F);
    std::vector<q::block_q6_K> blocks(2);
    std::string error;
    Check(!q::QuantizeQ6_K(x.data(), blocks.data(), x.size(), &error) &&
              !error.empty(),
          "refuses a count that is not a multiple of 256");
    x.resize(256);
    x[17] = NAN;
    error.clear();
    Check(!q::QuantizeQ6_K(x.data(), blocks.data(), x.size(), &error) &&
              !error.empty(),
          "refuses a value that is not finite");
    x[17] = 1e9F;
    error.clear();
    Check(!q::QuantizeQ6_K(x.data(), blocks.data(), x.size(), &error) &&
              !error.empty(),
          "refuses a block whose d overflows f16");
  }

  return failures == 0 ? 0 : 1;
}
