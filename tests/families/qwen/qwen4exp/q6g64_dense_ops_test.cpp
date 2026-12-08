// Q6G64 projections on the GPU (rocm/q6g64_dense.hpp) against the CPU
// decoder (src/runtime/quant/q6g64_store.hpp) on random payloads: the
// matrix-vector kernel at 1..8 token rows, verify batches bit for bit equal
// to single tokens (each row in every slot), the f16 decode of wide passes,
// and a corrupted payload as a negative control.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/q6g64_dense.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/q6g64_store.hpp"

namespace rocm = gufo::models::qwen4exp::rocm;

namespace {

int failures = 0;

void Check(bool ok, const char* what, double err = 0.0) {
  std::printf("%s %s (%.3e)\n", ok ? "PASS" : "FAIL", what, err);
  if (!ok)
    ++failures;
}

void HipOk(hipError_t e) {
  if (e != hipSuccess) {
    std::printf("HIP error %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

template<typename T>
T* Up(const std::vector<T>& h) {
  T* d = nullptr;
  HipOk(hipMalloc(&d, h.size() * sizeof(T) + 256));
  HipOk(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template<typename T>
std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n);
  HipOk(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

std::uint16_t HalfBits(float v) {
  const _Float16 h = static_cast<_Float16>(v);
  std::uint16_t b = 0;
  std::memcpy(&b, &h, 2);
  return b;
}

float FromHalf(std::uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return static_cast<float>(h);
}

struct Mat {
  int rows;
  int cols;
  std::vector<std::uint8_t> bytes;
  std::vector<float> w;  // [rows][cols]
  std::uint8_t* d{nullptr};
};

// Random codes with plausible (scale, bias) records per 64-value group.
Mat MakeMat(int rows, int cols, std::mt19937& rng, bool corrupt = false) {
  Mat m{rows, cols, {}, {}};
  const std::size_t row_bytes = gufo::core::RowSizedEncodedBytes(
      gufo::core::GgmlType::kQ6G64, cols, cols);
  m.bytes.assign(row_bytes * rows, 0);
  std::uniform_real_distribution<float> scale(0.0005F, 0.002F);
  std::uniform_real_distribution<float> bias(-0.04F, 0.0F);
  for (int r = 0; r < rows; ++r) {
    std::uint8_t* p = m.bytes.data() + r * row_bytes;
    for (int i = 0; i < 3 * cols / 4; ++i)
      p[i] = static_cast<std::uint8_t>(rng());
    for (int g = 0; g < cols / 64; ++g) {
      const std::uint16_t rec[2] = {HalfBits(scale(rng)), HalfBits(bias(rng))};
      std::memcpy(p + 3 * cols / 4 + 4 * g, rec, 4);
    }
  }
  m.w.resize(static_cast<std::size_t>(rows) * cols);
  std::string err;
  if (!gufo::quant::DecodeQ6g64(m.bytes.data(), cols, rows, m.w.data(), &err)) {
    std::printf("CPU decode failed: %s\n", err.c_str());
    std::exit(2);
  }
  if (corrupt) {  // codes only: corrupted records could read as NaN
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < 3 * cols / 4; i += 7)
        m.bytes[r * row_bytes + i] ^= 0x5A;
  }
  m.d = Up(m.bytes);
  return m;
}

std::vector<float> Run(const Mat& m, const float* d_x, int n) {
  float* out = nullptr;
  HipOk(hipMalloc(&out, static_cast<std::size_t>(n) * m.rows * sizeof(float)));
  for (int r = 0; r < n; r += 8) {
    const rocm::Q6g64Args a{m.d,
                            d_x + static_cast<std::size_t>(r) * m.cols,
                            out + static_cast<std::size_t>(r) * m.rows,
                            m.rows,
                            m.cols,
                            std::min(8, n - r),
                            m.cols,
                            m.rows};
    if (!rocm::Q6g64Dense(a, nullptr)) {
      std::printf("launch refused\n");
      std::exit(2);
    }
  }
  HipOk(hipDeviceSynchronize());
  auto y = Down(out, static_cast<std::size_t>(n) * m.rows);
  (void)hipFree(out);
  return y;
}

double Error(const Mat& m, const std::vector<float>& x,
             const std::vector<float>& y, int n) {
  double worst = 0.0;
  for (int t = 0; t < n; ++t) {
    double peak = 0.0;
    double err = 0.0;
    for (int r = 0; r < m.rows; ++r) {
      double ref = 0.0;
      for (int c = 0; c < m.cols; ++c)
        ref +=
            static_cast<double>(m.w[static_cast<std::size_t>(r) * m.cols + c]) *
            x[static_cast<std::size_t>(t) * m.cols + c];
      peak = std::max(peak, std::fabs(ref));
      if (!std::isfinite(y[static_cast<std::size_t>(t) * m.rows + r]))
        return INFINITY;  // std::max would skip a NaN difference
      err = std::max(
          err, std::fabs(ref - y[static_cast<std::size_t>(t) * m.rows + r]));
    }
    worst = std::max(worst, err / peak);
  }
  return worst;
}

std::vector<float> RandomRows(int n, int cols, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::vector<float> x(static_cast<std::size_t>(n) * cols);
  for (auto& v : x)
    v = nd(rng);
  return x;
}

}  // namespace

int main() {
  std::mt19937 rng(20261207);
  char what[160];
  // The hyper-connection mixers' shapes (down 10240 -> 320, up 320 -> 10240)
  // and a padded row (320 columns: 260 bytes padded to 272).
  const int shapes[][2] = {{320, 10240}, {10240, 320}, {4, 10240}, {256, 2560}};
  for (const auto& sh : shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    for (const int n : {1, 2, 3, 5, 8, 13}) {
      const auto x = RandomRows(n, m.cols, rng);
      float* dx = Up(x);
      const double e = Error(m, x, Run(m, dx, n), n);
      std::snprintf(what, sizeof(what), "rows=%d cols=%d n=%d", m.rows, m.cols,
                    n);
      // f32 accumulation in another order than the double reference.
      Check(e < 1e-4, what, e);
      (void)hipFree(dx);
    }
    (void)hipFree(m.d);
  }

  for (const auto& sh : shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    const auto x = RandomRows(8, m.cols, rng);
    float* dx = Up(x);
    const auto batch = Run(m, dx, 8);
    int differ = 0;
    for (const int n : {1, 2, 3, 4, 5, 6, 7}) {
      const auto part = Run(m, dx, n);
      for (std::size_t i = 0; i < part.size(); ++i)
        differ += part[i] != batch[i];
    }
    std::snprintf(what, sizeof(what),
                  "rows=%d cols=%d: batches of 1..7 equal the batch of 8",
                  m.rows, m.cols);
    Check(differ == 0, what, differ);
    // Each row of the batch equals that row run alone (token slot 0), as a
    // decode step computes it.
    int slot_differ = 0;
    for (int i = 0; i < 8; ++i) {
      const auto one = Run(m, dx + static_cast<std::size_t>(i) * m.cols, 1);
      for (int r = 0; r < m.rows; ++r)
        slot_differ +=
            one[r] != batch[static_cast<std::size_t>(i) * m.rows + r];
    }
    std::snprintf(what, sizeof(what),
                  "rows=%d cols=%d: each batch row equals the row alone",
                  m.rows, m.cols);
    Check(slot_differ == 0, what, slot_differ);
    (void)hipFree(dx);
    (void)hipFree(m.d);
  }

  {
    Mat m = MakeMat(320, 10240, rng, true);
    const auto x = RandomRows(1, m.cols, rng);
    float* dx = Up(x);
    const double e = Error(m, x, Run(m, dx, 1), 1);
    Check(e > 0.05, "negative control (corrupted payload) is caught", e);
    (void)hipFree(dx);
    (void)hipFree(m.d);
  }

  for (const auto& sh : shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    void* d = nullptr;
    HipOk(hipMalloc(&d, static_cast<std::size_t>(m.rows) * m.cols * 2));
    if (!rocm::Q6g64DecodeF16(m.d, m.rows, m.cols, d, nullptr)) {
      std::printf("f16 decode refused\n");
      std::exit(2);
    }
    HipOk(hipDeviceSynchronize());
    const auto h = Down(static_cast<const std::uint16_t*>(d),
                        static_cast<std::size_t>(m.rows) * m.cols);
    double peak = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < h.size(); ++i) {
      peak = std::max(peak, std::fabs(static_cast<double>(m.w[i])));
      err = std::max(err,
                     std::fabs(static_cast<double>(m.w[i]) - FromHalf(h[i])));
    }
    std::snprintf(what, sizeof(what), "f16 decode rows=%d cols=%d", m.rows,
                  m.cols);
    Check(err / peak < 1e-3, what, err / peak);
    (void)hipFree(d);
    (void)hipFree(m.d);
  }

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
