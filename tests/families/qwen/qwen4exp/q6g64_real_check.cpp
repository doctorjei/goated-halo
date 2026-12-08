// Scratch (MTP investigation, not for upstream): the in-place Q6G64 kernel on
// a real mixer payload and real input rows (a GUFO_SCRATCH_LAYERDUMP file),
// 1 row per launch vs 4 and 8 rows per launch.
//   q6g64_real_check MODEL.gguf OFFSET COLS ROWS DUMP LAYER TAG
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/q6g64_dense.hpp"

namespace rocm = gufo::models::qwen4exp::rocm;

namespace {
void Ok(hipError_t e) {
  if (e != hipSuccess) {
    std::printf("hip: %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}
std::vector<float> Run(const std::uint8_t* w, int rows, int cols,
                       const float* x, int n) {
  float* out = nullptr;
  Ok(hipMalloc(&out, sizeof(float) * n * rows));
  const rocm::Q6g64Args a{w, x, out, rows, cols, n, cols, rows};
  if (!rocm::Q6g64Dense(a, nullptr))
    std::exit(3);
  Ok(hipDeviceSynchronize());
  std::vector<float> y(static_cast<std::size_t>(n) * rows);
  Ok(hipMemcpy(y.data(), out, y.size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(out);
  return y;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 8)
    return 1;
  const std::uint64_t off = std::strtoull(argv[2], nullptr, 10);
  const int cols = std::atoi(argv[3]), rows = std::atoi(argv[4]);
  const std::uint32_t layer = std::atoi(argv[6]), tag = std::atoi(argv[7]);
  const std::size_t rb = (13 * static_cast<std::size_t>(cols) / 16 + 15) / 16 * 16;
  std::vector<std::uint8_t> w(rb * rows);
  std::ifstream f(argv[1], std::ios::binary);
  f.seekg(static_cast<std::streamoff>(off));
  f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size()));
  // Special f16 scale/bias values in the payload.
  int sub = 0, inf = 0, zero_scale = 0;
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < cols / 64; ++g) {
      std::uint16_t h[2];
      std::memcpy(h, w.data() + r * rb + 3 * cols / 4 + 4 * g, 4);
      for (int k = 0; k < 2; ++k) {
        const int e = (h[k] >> 10) & 31;
        sub += e == 0 && (h[k] & 1023) != 0;
        inf += e == 31;
      }
      zero_scale += (h[0] & 0x7fff) == 0;
    }
  std::printf("payload: %d subnormal, %d inf/nan f16 records, %d zero scales\n", sub, inf, zero_scale);
  // Input rows: the dump's first 8 records of (layer, tag), one row each.
  std::vector<float> x;
  std::ifstream d(argv[5], std::ios::binary);
  std::uint32_t head[5];
  while (x.size() < 8u * cols && d.read(reinterpret_cast<char*>(head), 20)) {
    std::vector<float> buf(static_cast<std::size_t>(head[2]) * head[4]);
    d.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 4));
    if (head[0] == layer && head[1] == tag && static_cast<int>(head[4]) == cols)
      x.insert(x.end(), buf.begin(), buf.end());
  }
  x.resize(std::min<std::size_t>(x.size(), 8u * cols));
  const int n = static_cast<int>(x.size() / cols);
  int xsub = 0, xbad = 0;
  for (float v : x) {
    xsub += std::fpclassify(v) == FP_SUBNORMAL;
    xbad += !std::isfinite(v);
  }
  std::printf("input: %d rows, %d subnormal, %d non-finite values\n", n, xsub, xbad);
  if (n < 8)
    return 4;
  std::uint8_t* dw = nullptr;
  float* dx = nullptr;
  Ok(hipMalloc(&dw, w.size()));
  Ok(hipMalloc(&dx, x.size() * 4));
  Ok(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Ok(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  std::vector<float> one(static_cast<std::size_t>(8) * rows);
  for (int i = 0; i < 8; ++i) {
    const auto y = Run(dw, rows, cols, dx + static_cast<std::size_t>(i) * cols, 1);
    std::copy(y.begin(), y.end(), one.begin() + static_cast<std::size_t>(i) * rows);
  }
  for (const int k : {2, 4, 8}) {
    const auto y = Run(dw, rows, cols, dx, k);
    for (int i = 0; i < k; ++i) {
      int diff = 0;
      double mx = 0;
      for (int r = 0; r < rows; ++r) {
        const float a = one[static_cast<std::size_t>(i) * rows + r], b = y[static_cast<std::size_t>(i) * rows + r];
        diff += std::memcmp(&a, &b, 4) != 0;
        mx = std::max(mx, std::fabs(static_cast<double>(a) - b));
      }
      std::printf("batch %d row %d: %d of %d outputs differ from 1-row launch, max |d| %.3g\n", k, i, diff, rows, mx);
    }
  }
  return 0;
}
