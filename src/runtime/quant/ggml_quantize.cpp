#include "src/runtime/quant/ggml_quantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::quant {
namespace {

// Written from ggml-quants.c (MIT License, Copyright (c) 2023-2024 The ggml
// authors): make_qx_quants and quantize_row_q6_K_ref, with the same f32
// arithmetic in the same order and no contraction, so the bytes match ggml's.

constexpr float kGroupMaxEps = 1e-15F;

// ggml's nearest_int: round half to even through the f32 mantissa. Valid
// for |v| <= 4194303; the callers stay far inside that.
int NearestInt(float v) noexcept {
  const float shifted = v + 12582912.0F;
  std::int32_t bits = 0;
  std::memcpy(&bits, &shifted, sizeof(bits));
  return (bits & 0x007FFFFF) - 0x00400000;
}

std::uint16_t FloatToHalf(float x) noexcept {
  const auto h = static_cast<_Float16>(x);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// make_qx_quants(n, nmax, x, L, rmse_type = 1, qw = NULL): the scale of
// codes L[i] - nmax in [-nmax, nmax - 1] minimizing the x^2-weighted squared
// error over 19 candidate inverse scales around -nmax / max.
float MakeQxQuants(int n, int nmax, const float* x, std::int8_t* L) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float max = 0.0F;
  float amax = 0.0F;
  for (int i = 0; i < n; ++i) {
    const float ax = std::fabs(x[i]);
    if (ax > amax) {
      amax = ax;
      max = x[i];
    }
  }
  if (amax < kGroupMaxEps) {
    std::fill(L, L + n, std::int8_t{0});
    return 0.0F;
  }
  const auto code = [nmax](float v) {
    return std::max(-nmax, std::min(nmax - 1, NearestInt(v)));
  };
  float iscale = -static_cast<float>(nmax) / max;
  float sumlx = 0.0F;
  float suml2 = 0.0F;
  for (int i = 0; i < n; ++i) {
    const int l = code(iscale * x[i]);
    L[i] = static_cast<std::int8_t>(l + nmax);
    const float w = x[i] * x[i];
    sumlx += w * x[i] * static_cast<float>(l);
    suml2 += w * static_cast<float>(l) * static_cast<float>(l);
  }
  float scale = suml2 != 0.0F ? sumlx / suml2 : 0.0F;
  float best = scale * sumlx;
  for (int is = -9; is <= 9; ++is) {
    if (is == 0) {
      continue;
    }
    iscale = -(static_cast<float>(nmax) + 0.1F * static_cast<float>(is)) / max;
    sumlx = 0.0F;
    suml2 = 0.0F;
    for (int i = 0; i < n; ++i) {
      const int l = code(iscale * x[i]);
      const float w = x[i] * x[i];
      sumlx += w * x[i] * static_cast<float>(l);
      suml2 += w * static_cast<float>(l) * static_cast<float>(l);
    }
    if (suml2 > 0.0F && sumlx * sumlx > best * suml2) {
      for (int i = 0; i < n; ++i) {
        L[i] = static_cast<std::int8_t>(nmax + code(iscale * x[i]));
      }
      scale = sumlx / suml2;
      best = scale * sumlx;
    }
  }
  return scale;
}

// quantize_row_q6_K_ref for one block of 256 values.
bool QuantizeBlockQ6_K(const float* x, block_q6_K* y) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  std::int8_t L[256];
  float scales[16];
  float max_scale = 0.0F;
  float max_abs_scale = 0.0F;
  for (int ib = 0; ib < 16; ++ib) {
    const float scale = MakeQxQuants(16, 32, x + 16 * ib, L + 16 * ib);
    scales[ib] = scale;
    const float abs_scale = std::fabs(scale);
    if (abs_scale > max_abs_scale) {
      max_abs_scale = abs_scale;
      max_scale = scale;
    }
  }
  std::memset(y, 0, sizeof(*y));
  if (max_abs_scale < kGroupMaxEps) {
    return true;  // d = 0: every value decodes to 0
  }
  const float iscale = -128.0F / max_scale;
  y->d = FloatToHalf(1.0F / iscale);
  const float d = Fp16ToFloat(y->d);
  if (!std::isfinite(d)) {
    return false;
  }
  for (int ib = 0; ib < 16; ++ib) {
    y->scales[ib] = static_cast<std::int8_t>(
        std::min(127, NearestInt(iscale * scales[ib])));
  }
  for (int j = 0; j < 16; ++j) {
    const float dj = d * static_cast<float>(y->scales[j]);
    if (dj == 0.0F) {
      continue;  // L keeps make_qx_quants' codes; they decode to 0
    }
    for (int ii = 0; ii < 16; ++ii) {
      const int l = NearestInt(x[16 * j + ii] / dj);
      L[16 * j + ii] =
          static_cast<std::int8_t>(std::max(-32, std::min(31, l)) + 32);
    }
  }
  // Each half of 128 values: ql holds the low nibbles of values l and l + 64
  // (bytes 0-31) and l + 32 and l + 96 (bytes 32-63); qh holds the high two
  // bits of values l, l + 32, l + 64 and l + 96 in bits 0-1, 2-3, 4-5, 6-7.
  for (int half = 0; half < 2; ++half) {
    const std::int8_t* q = L + 128 * half;
    std::uint8_t* ql = y->ql + 64 * half;
    std::uint8_t* qh = y->qh + 32 * half;
    for (int l = 0; l < 32; ++l) {
      const auto u = [q, l](int k) {
        return static_cast<std::uint8_t>(q[l + 32 * k]);
      };
      ql[l] = static_cast<std::uint8_t>((u(0) & 0xF) | ((u(2) & 0xF) << 4));
      ql[l + 32] =
          static_cast<std::uint8_t>((u(1) & 0xF) | ((u(3) & 0xF) << 4));
      qh[l] =
          static_cast<std::uint8_t>((u(0) >> 4) | ((u(1) >> 4) << 2) |
                                    ((u(2) >> 4) << 4) | ((u(3) >> 4) << 6));
    }
  }
  return true;
}

}  // namespace

bool QuantizeQ6_K(const float* src, void* dst, std::size_t k,
                  std::string* error) noexcept {
  if (k % 256 != 0) {
    *error = "Q6_K needs a multiple of 256 values";
    return false;
  }
  auto* blocks = static_cast<block_q6_K*>(dst);
  for (std::size_t b = 0; b < k / 256; ++b) {
    const float* x = src + 256 * b;
    for (int i = 0; i < 256; ++i) {
      if (!std::isfinite(x[i])) {
        *error = "a value is not finite";
        return false;
      }
    }
    if (!QuantizeBlockQ6_K(x, &blocks[b])) {
      *error = "a block's scale overflows f16";
      return false;
    }
  }
  return true;
}

}  // namespace gufo::quant
