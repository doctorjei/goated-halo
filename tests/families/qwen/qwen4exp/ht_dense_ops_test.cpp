// HT4 projections on the GPU (rocm/ht_dense.hpp) against the CPU decoder
// (src/runtime/quant/ht4_store.hpp) on random payloads: the matrix-vector
// kernels at 1..8 token rows, split and unsplit inputs, grouped launches,
// verify batches bit for bit equal to single tokens (each row in every slot),
// the folded f16 decode of wide passes, and a corrupted payload as a negative
// control.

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

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"
#include "src/runtime/quant/ht4_store.hpp"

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

// A random HT4 matrix with its CPU-decoded weights and device copies.
struct Mat {
  int rows;
  int cols;
  std::vector<std::uint8_t> codes;
  std::vector<float> w;  // [rows][cols]
  std::uint8_t* d_codes{nullptr};
  float* d_su{nullptr};
  float* d_sv{nullptr};
};

Mat MakeMat(int rows, int cols, std::mt19937& rng, bool corrupt = false) {
  Mat m{rows, cols, {}, {}};
  m.codes.resize(static_cast<std::size_t>(rows) * cols / 2);
  for (auto& b : m.codes)
    b = static_cast<std::uint8_t>(rng());
  std::vector<std::uint16_t> su(cols);
  std::vector<std::uint16_t> sv(rows);
  std::vector<float> suf(cols);
  std::vector<float> svf(rows);
  std::uniform_real_distribution<float> mag(0.005F, 0.03F);
  for (int c = 0; c < cols; ++c) {
    su[c] = HalfBits((rng() & 1) != 0 ? 1.0F : -1.0F);
    suf[c] = FromHalf(su[c]);
  }
  for (int r = 0; r < rows; ++r) {
    sv[r] = HalfBits(mag(rng) * ((rng() & 1) != 0 ? 1.0F : -1.0F));
    svf[r] = FromHalf(sv[r]);
  }
  m.w.resize(static_cast<std::size_t>(rows) * cols);
  std::string err;
  if (!gufo::quant::DecodeHt4(m.codes.data(), cols, rows, su.data(), sv.data(),
                              m.w.data(), &err)) {
    std::printf("CPU decode failed: %s\n", err.c_str());
    std::exit(2);
  }
  if (corrupt) {
    for (std::size_t i = m.codes.size() / 3;
         i < m.codes.size() / 3 + 4096 && i < m.codes.size(); ++i)
      m.codes[i] ^= 0x5A;
  }
  m.d_codes = Up(m.codes);
  m.d_su = Up(suf);
  m.d_sv = Up(svf);
  return m;
}

void Free(Mat& m) {
  (void)hipFree(m.d_codes);
  (void)hipFree(m.d_su);
  (void)hipFree(m.d_sv);
}

struct Scratch {
  float* partials{nullptr};
  unsigned* counters{nullptr};
  std::size_t floats{1U << 22};
  std::size_t words{1U << 14};
  Scratch() {
    HipOk(hipMalloc(&partials, floats * sizeof(float)));
    HipOk(hipMalloc(&counters, words * sizeof(unsigned)));
    HipOk(hipMemset(counters, 0, words * sizeof(unsigned)));
  }
  ~Scratch() {
    (void)hipFree(partials);
    (void)hipFree(counters);
  }
};

// y = W x for each matrix of `mats` (one group launch per 8 rows).
std::vector<std::vector<float>> Run(std::vector<Mat*> mats, const float* d_x,
                                    int n, Scratch& s) {
  const int cols = mats[0]->cols;
  std::vector<float*> outs;
  for (Mat* m : mats) {
    float* o = nullptr;
    HipOk(hipMalloc(&o, static_cast<std::size_t>(n) * m->rows * sizeof(float)));
    outs.push_back(o);
  }
  // Twice: the second run checks that the arrival counters reset themselves.
  for (int rep = 0; rep < 2; ++rep) {
    for (int r = 0; r < n; r += 8) {
      rocm::HtGroupArgs g{};
      for (std::size_t i = 0; i < mats.size(); ++i)
        g.m[g.count++] = {mats[i]->d_codes,
                          mats[i]->d_su,
                          mats[i]->d_sv,
                          outs[i] + static_cast<std::size_t>(r) * mats[i]->rows,
                          mats[i]->rows,
                          mats[i]->rows};
      g.x = d_x + static_cast<std::size_t>(r) * cols;
      g.cols = cols;
      g.n_tokens = std::min(8, n - r);
      g.x_stride = cols;
      g.partials = s.partials;
      g.counters = s.counters;
      g.partial_capacity = s.floats;
      g.counter_capacity = s.words;
      if (!rocm::HtDenseGroup(g, nullptr)) {
        std::printf("group launch refused\n");
        std::exit(2);
      }
    }
  }
  HipOk(hipDeviceSynchronize());
  std::vector<std::vector<float>> ys;
  for (std::size_t i = 0; i < mats.size(); ++i) {
    ys.push_back(Down(outs[i], static_cast<std::size_t>(n) * mats[i]->rows));
    (void)hipFree(outs[i]);
  }
  return ys;
}

// Worst error relative to each token's largest reference output.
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
  Scratch s;
  // f16 rounding of the rotated input bounds the error near 1e-3 of peak.
  constexpr double kGate = 4e-3;
  char what[160];

  // Flash-Next shapes: split inputs (2560 columns), an unsplit narrow one,
  // the 6144-wide output projection.
  const int shapes[][2] = {{256, 2560}, {128, 2560}, {2560, 6144}, {512, 384}};
  for (const auto& sh : shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    for (const int n : {1, 2, 3, 5, 8, 13}) {
      const auto x = RandomRows(n, m.cols, rng);
      float* dx = Up(x);
      const auto y = Run({&m}, dx, n, s);
      const double e = Error(m, x, y[0], n);
      std::snprintf(what, sizeof(what), "rows=%d cols=%d n=%d", m.rows, m.cols,
                    n);
      Check(e < kGate, what, e);
      (void)hipFree(dx);
    }
    Free(m);
  }

  // Verify batches give bit for bit the single-token results, for every
  // projection shape of the v2 weights (split and unsplit inputs).
  // Rows by inputs: SSM and attention inputs, the shared expert (gate, up and
  // their pair, down), attention k and v, the outputs and the output head.
  const int verify_shapes[][2] = {
      {1024, 2560},  {128, 2560},   {256, 2560},  {6144, 2560},
      {10240, 2560}, {12288, 2560}, {640, 2560},  {1280, 2560},
      {512, 2560},   {2560, 640},   {2560, 6144}, {2560, 1024},
      {512, 384},    {248320, 2560}};
  for (const auto& sh : verify_shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    const auto x = RandomRows(8, m.cols, rng);
    float* dx = Up(x);
    const auto batch = Run({&m}, dx, 8, s)[0];
    int differ = 0;
    for (const int n : {1, 2, 3, 4, 5, 6, 7}) {
      const auto part = Run({&m}, dx, n, s)[0];
      for (std::size_t i = 0; i < part.size(); ++i)
        differ += part[i] != batch[i];
    }
    std::snprintf(what, sizeof(what),
                  "rows=%d cols=%d: batches of 1..7 equal the batch of 8",
                  sh[0], sh[1]);
    Check(differ == 0, what, differ);
    // Each row of the batch equals that row run alone (token slot 0), as a
    // decode step computes it.
    int slot_differ = 0;
    for (int i = 0; i < 8; ++i) {
      const auto one =
          Run({&m}, dx + static_cast<std::size_t>(i) * m.cols, 1, s)[0];
      for (int r = 0; r < m.rows; ++r)
        slot_differ +=
            one[r] != batch[static_cast<std::size_t>(i) * m.rows + r];
    }
    std::snprintf(what, sizeof(what),
                  "rows=%d cols=%d: each batch row equals the row alone", sh[0],
                  sh[1]);
    Check(slot_differ == 0, what, slot_differ);
    (void)hipFree(dx);
    Free(m);
  }

  // A group of matrices reading one input equals separate launches.
  {
    Mat a = MakeMat(1024, 2560, rng);
    Mat b = MakeMat(256, 2560, rng);
    Mat c = MakeMat(128, 2560, rng);
    const auto x = RandomRows(3, 2560, rng);
    float* dx = Up(x);
    const auto grouped = Run({&a, &b, &c}, dx, 3, s);
    const auto ya = Run({&a}, dx, 3, s)[0];
    const auto yb = Run({&b}, dx, 3, s)[0];
    const auto yc = Run({&c}, dx, 3, s)[0];
    Check(grouped[0] == ya && grouped[1] == yb && grouped[2] == yc,
          "a group of three equals separate launches bit for bit");
    (void)hipFree(dx);
    Free(a);
    Free(b);
    Free(c);
  }

  // Negative control: a corrupted payload must miss the CPU reference.
  {
    Mat m = MakeMat(256, 2560, rng, true);
    const auto x = RandomRows(1, m.cols, rng);
    float* dx = Up(x);
    const double e = Error(m, x, Run({&m}, dx, 1, s)[0], 1);
    Check(e > 0.05, "negative control (corrupted codes) is caught", e);
    (void)hipFree(dx);
    Free(m);
  }

  // Wide passes: the folded f16 decode against the CPU weights.
  for (const auto& sh : shapes) {
    Mat m = MakeMat(sh[0], sh[1], rng);
    const int ld = sh[1] + 32;
    void* d = nullptr;
    HipOk(hipMalloc(&d, static_cast<std::size_t>(m.rows) * ld * 2));
    if (!rocm::HtDecodeRotatedF16(m.d_codes, m.d_su, m.d_sv, m.rows, m.cols, d,
                                  ld, nullptr)) {
      std::printf("folded decode refused\n");
      std::exit(2);
    }
    HipOk(hipDeviceSynchronize());
    const auto h = Down(static_cast<const std::uint16_t*>(d),
                        static_cast<std::size_t>(m.rows) * ld);
    double peak = 0.0;
    double err = 0.0;
    for (int r = 0; r < m.rows; ++r) {
      for (int c = 0; c < m.cols; ++c) {
        const double ref = m.w[static_cast<std::size_t>(r) * m.cols + c];
        peak = std::max(peak, std::fabs(ref));
        err = std::max(
            err,
            std::fabs(ref - FromHalf(h[static_cast<std::size_t>(r) * ld + c])));
      }
    }
    // f16 rounding of the folded weights: below 1e-3 of the largest weight.
    std::snprintf(what, sizeof(what), "folded f16 decode rows=%d cols=%d",
                  m.rows, m.cols);
    Check(err / peak < 1e-3, what, err / peak);
    (void)hipFree(d);
    Free(m);
  }

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
