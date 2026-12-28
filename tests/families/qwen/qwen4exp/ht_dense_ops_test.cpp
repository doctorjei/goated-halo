// EXL3-5b projections on the GPU (rocm/ht_dense.hpp) against the CPU decoder
// (gufo_exl3_decode, exl3_format.hpp) on random payloads: the matrix-vector
// kernels at 1..8 token rows, split and unsplit inputs, grouped launches,
// verify batches bit for bit equal to single tokens (each row in every slot),
// the folded f16 decode of wide passes, and a corrupted payload as a negative
// control. Then the Q8_0 routes wide prompt passes take over those rows,
// with the stacking HtProjections::Q8Rows does rebuilt from the kernels: the
// Q8_0 decode
// against the f16 decode quantized on the host, parts decoded at their row
// offsets of one stacked matrix, the routes Executor::Dense picks for a Q8_0
// projection (DenseF16Gemm over Q8_0 weights, or W8A8Gemm) and the fused SSM
// input projection against the HT stage's own wide GEMM (UnquantizedF16Gemm
// over each part's f16 decode), and every output row independent of its
// batch position and of the batch width.

#include <gufo/tensor_codec.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/quant/format_ids.hpp"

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

// `count` f16 values (whole 32-value blocks) as GGUF Q8_0 blocks of 34 bytes,
// rounded as the GPU's wide-pass Q8_0 decode rounds (HtDecodeRotatedQ8):
// d = amax / 127 in f32, stored as f16; q = 127 x / amax rounded to the
// nearest integer, halves away from zero, decided exactly (lround(x * (1 /
// d)) can miss an exact tie by the rounding of 1 / d).
void QuantizeHalfToQ8_0(const std::uint16_t* f16, std::size_t count,
                        std::uint8_t* out) {
  for (std::size_t b = 0; b < count / 32; ++b) {
    float x[32];
    float amax = 0.0F;
    for (int j = 0; j < 32; ++j) {
      x[j] = FromHalf(f16[b * 32 + j]);
      amax = std::max(amax, std::fabs(x[j]));
    }
    const float d = amax / 127.0F;
    const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
    const std::uint16_t bits = HalfBits(d);
    std::uint8_t* block = out + b * 34;
    std::memcpy(block, &bits, 2);
    for (int j = 0; j < 32; ++j) {
      // x * (1 / d) rounds to within one code; the correction decides halves
      // exactly (127 x and k * amax are exact in f32 for f16 values and
      // |k| <= 127).
      long k = std::lround(x[j] * inverse);
      const float t = x[j] * 127.0F;
      const float twice = 2.0F * (t - static_cast<float>(k) * amax);
      if (twice > amax || (twice == amax && t > 0.0F))
        ++k;
      else if (twice < -amax || (twice == -amax && t < 0.0F))
        --k;
      const auto q = static_cast<std::int8_t>(k);
      std::memcpy(block + 2 + j, &q, 1);
    }
  }
}

// A random EXL3-5b matrix with its CPU-decoded weights and device copies.
struct Mat {
  int rows;
  int cols;
  std::vector<std::uint8_t> codes;
  std::vector<float> w;  // [rows][cols]; empty without the CPU decode
  std::vector<std::uint16_t> su;
  std::vector<std::uint16_t> sv;
  std::uint8_t* d_codes{nullptr};
  float* d_su{nullptr};
  float* d_sv{nullptr};
  static constexpr unsigned bits = 5;
  [[nodiscard]] static std::uint32_t Format() { return gufo::quant::kExl3b5; }
};

Mat MakeMat(int rows, int cols, std::mt19937& rng, bool corrupt = false,
            bool cpu_decode = true) {
  constexpr unsigned bits = Mat::bits;
  Mat m{rows, cols, {}, {}};
  m.codes.resize(static_cast<std::size_t>(rows) * cols * bits / 8);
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
  m.su = su;
  m.sv = sv;
  if (cpu_decode) {
    m.w.resize(static_cast<std::size_t>(rows) * cols);
  }
  if (cpu_decode &&
      gufo_exl3_decode({.bits = bits,
                        .rows = static_cast<std::size_t>(rows),
                        .cols = static_cast<std::size_t>(cols)},
                       m.codes.data(),
                       reinterpret_cast<const std::uint8_t*>(su.data()),
                       reinterpret_cast<const std::uint8_t*>(sv.data()),
                       m.w.data()) != GUFO_TENSOR_CODEC_OK) {
    std::printf("CPU decode failed\n");
    std::exit(2);
  }
  if (corrupt) {
    for (std::size_t i = m.codes.size() / 3;
         i < m.codes.size() / 3 + 4096 && i < m.codes.size(); ++i)
      m.codes[i] ^= 0x5A;
  }
  {
    // As a file stores them; the kernels read them by band.
    const auto stored = m.codes;
    const int half = rows / 256 * 128;
    for (const auto& [first, n] : {std::pair{0, half}, {half, rows - half}})
      if (n > 0)
        rocm::HtArrangeRows(
            m.Format(), stored.data(), cols, rows, first, n,
            m.codes.data() + std::size_t(first) * cols * bits / 8);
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
      g.format = mats[0]->Format();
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

// --- The Q8_0 routes over decoded rows (wide prompt passes) ---

// Zeroed bytes after a decoded matrix, as HtProjections leaves them.
constexpr std::size_t kTail = 4096;

// `parts` (one width) decoded to f16 at their row offsets of one buffer.
void* DecodeStacked(const std::vector<Mat*>& parts) {
  const int cols = parts[0]->cols;
  std::size_t rows = 0;
  for (const Mat* m : parts)
    rows += m->rows;
  void* d = nullptr;
  HipOk(hipMalloc(&d, rows * cols * 2 + kTail));
  HipOk(hipMemset(d, 0, rows * cols * 2 + kTail));
  std::size_t row0 = 0;
  for (const Mat* m : parts) {
    if (!rocm::HtDecodeRotatedF16(
            m->d_codes, m->d_su, m->d_sv, m->rows, cols,
            static_cast<std::uint8_t*>(d) + row0 * cols * 2, cols, nullptr,
            m->Format())) {
      std::printf("stacked decode refused\n");
      std::exit(2);
    }
    row0 += m->rows;
  }
  return d;
}

// `parts` (one width) decoded to Q8_0 blocks at their row offsets of one
// buffer, as HtProjections::Q8Rows stacks them.
void* DecodeStackedQ8(const std::vector<Mat*>& parts) {
  const int cols = parts[0]->cols;
  std::size_t rows = 0;
  for (const Mat* m : parts)
    rows += m->rows;
  const std::size_t bytes = rocm::HtQ8Bytes(rows, cols);
  void* d = nullptr;
  HipOk(hipMalloc(&d, bytes + kTail));
  HipOk(hipMemset(d, 0, bytes + kTail));
  std::size_t offset = 0;
  for (const Mat* m : parts) {
    if (!rocm::HtDecodeRotatedQ8(m->d_codes, m->d_su, m->d_sv, m->rows, cols,
                                 static_cast<std::uint8_t*>(d) + offset,
                                 nullptr, m->Format())) {
      std::printf("stacked Q8_0 decode refused\n");
      std::exit(2);
    }
    offset += rocm::HtQ8Bytes(m->rows, cols);
  }
  return d;
}

std::vector<_Float16> HalfRows(int n, int cols, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::vector<_Float16> x(static_cast<std::size_t>(n) * cols);
  for (auto& v : x)
    v = static_cast<_Float16>(nd(rng));
  return x;
}

const __half* AsHalf(const void* p) {
  return static_cast<const __half*>(p);
}

// One batch of input rows on the device: f16 for the F16 kernels, and the
// same values in f32 for the W8A8 route's activation quantization.
struct Input {
  _Float16* half{nullptr};
  float* f32{nullptr};
  explicit Input(const std::vector<_Float16>& x) {
    half = Up(x);
    std::vector<float> wide(x.begin(), x.end());
    f32 = Up(wide);
  }
  ~Input() {
    (void)hipFree(half);
    (void)hipFree(f32);
  }
  Input(const Input&) = delete;
  Input& operator=(const Input&) = delete;
};

// The HT stage's own wide pass (HtProjections::Wide): each part decoded
// alone and run through UnquantizedF16Gemm; the outputs interleaved as the
// stacked projection writes them ([n][sum of rows]).
std::vector<float> StageRoute(const std::vector<Mat*>& parts, const void* dx,
                              int n) {
  const int cols = parts[0]->cols;
  std::size_t total = 0;
  for (const Mat* m : parts)
    total += m->rows;
  std::vector<float> y(static_cast<std::size_t>(n) * total);
  std::size_t row0 = 0;
  for (Mat* m : parts) {
    void* w = DecodeStacked({m});
    float* out = nullptr;
    HipOk(hipMalloc(&out, static_cast<std::size_t>(n) * m->rows * 4));
    if (!rocm::UnquantizedF16Gemm(w, AsHalf(dx), out, n, m->rows, cols,
                                  nullptr)) {
      std::printf("UnquantizedF16Gemm refused\n");
      std::exit(2);
    }
    HipOk(hipDeviceSynchronize());
    const auto part = Down(out, static_cast<std::size_t>(n) * m->rows);
    for (int t = 0; t < n; ++t)
      std::memcpy(y.data() + t * total + row0,
                  part.data() + static_cast<std::size_t>(t) * m->rows,
                  m->rows * sizeof(float));
    (void)hipFree(out);
    (void)hipFree(w);
    row0 += m->rows;
  }
  return y;
}

// Whether Executor::Dense runs a wide Q8_0 projection of this shape on the
// F16 GEMM (DenseF16Route: from kDenseF16MinRows rows, up to
// kDenseF16MaxCols columns) rather than W8A8.
bool HalfShape(std::size_t m, int cols) {
  return m >= 2048 && cols <= 2560;
}

// Executor::Dense on a wide Q8_0 projection (its view of the stacked rows):
// the F16 GEMM over Q8_0 weights for HalfShape, else the activations
// quantized into the tiled layout and the W8A8 GEMM. `epilogue`: the SSM
// output projection's call over the GDN epilogue's f16 rows (the F16 GEMM;
// `stride` > 0 for its padded rows from 1,024 rows).
std::vector<float> Q8Route(const void* w, std::size_t m, int cols,
                           const void* dh, const float* df, int n,
                           bool epilogue = false, std::size_t stride = 0) {
  float* out = nullptr;
  HipOk(hipMalloc(&out, static_cast<std::size_t>(n) * m * 4));
  if (epilogue || HalfShape(m, cols)) {
    if (!rocm::DenseF16Gemm(rocm::DenseWeights::kQ8_0, w, AsHalf(dh), out, n, m,
                            cols, nullptr, stride)) {
      std::printf("DenseF16Gemm refused %zux%d n=%d stride=%zu\n", m, cols, n,
                  stride);
      std::exit(2);
    }
  } else {
    void* tiled = nullptr;
    HipOk(hipMalloc(&tiled, rocm::Q8TiledBytes(n, cols)));
    rocm::QuantizeQ8Tiled(df, tiled, n, cols, nullptr);
    if (!rocm::W8A8Gemm(w, tiled, out, n, m, cols, nullptr)) {
      std::printf("W8A8Gemm refused %zux%d n=%d\n", m, cols, n);
      std::exit(2);
    }
    HipOk(hipDeviceSynchronize());
    (void)hipFree(tiled);
  }
  HipOk(hipDeviceSynchronize());
  auto y = Down(out, static_cast<std::size_t>(n) * m);
  (void)hipFree(out);
  return y;
}

// Worst difference per token relative to that token's largest output of
// `ref`; rows [r0, r1) of each token (all when r1 == 0).
double Gap(const std::vector<float>& ref, const std::vector<float>& got,
           std::size_t width, int n, std::size_t r0 = 0, std::size_t r1 = 0) {
  if (r1 == 0)
    r1 = width;
  double worst = 0.0;
  for (int t = 0; t < n; ++t) {
    double peak = 0.0;
    double err = 0.0;
    for (std::size_t r = r0; r < r1; ++r) {
      const float a = ref[t * width + r];
      const float b = got[t * width + r];
      if (!std::isfinite(a) || !std::isfinite(b))
        return INFINITY;
      peak = std::max(peak, std::fabs(static_cast<double>(a)));
      err = std::max(err, std::fabs(static_cast<double>(a) - b));
    }
    worst = std::max(worst, err / peak);
  }
  return worst;
}

// Rows of `a` ([rows][width]) that differ from `b` rows `offset` later.
int RowsDiffer(const std::vector<float>& a, const std::vector<float>& b,
               std::size_t width, int rows, int offset = 0) {
  int differ = 0;
  for (int t = 0; t < rows; ++t)
    differ += std::memcmp(a.data() + t * width, b.data() + (t + offset) * width,
                          width * sizeof(float)) != 0;
  return differ;
}

// A route's output rows for a batch rotated by `shift` rows, rotated back.
template<typename Route>
std::vector<float> Rotated(const std::vector<_Float16>& x, int n, int cols,
                           std::size_t width, int shift, Route&& route) {
  std::vector<_Float16> r(x.size());
  for (int t = 0; t < n; ++t)
    std::memcpy(r.data() + static_cast<std::size_t>((t + shift) % n) * cols,
                x.data() + static_cast<std::size_t>(t) * cols,
                cols * sizeof(_Float16));
  const Input in(r);
  const auto y = route(in, n);
  std::vector<float> back(y.size());
  for (int t = 0; t < n; ++t)
    std::memcpy(back.data() + t * width,
                y.data() + static_cast<std::size_t>((t + shift) % n) * width,
                width * sizeof(float));
  return back;
}

// The Q8_0 routes against the HT stage's f16 GEMM: Q8_0 rounding of the
// weights and, on the W8A8 shapes, of the activations. A CPU model of
// random rows put the worst token at 0.9e-2 (weights) and 1.3e-2 (W8A8) of
// its peak output; a wrong block layout lands near 1.
constexpr double kQ8RouteGate = 3e-2;
// Batch widths across the tile plans: below 96, 96-1023, from 1,024.
constexpr int kWidths[] = {33, 200, 1088};

// The Q8_0 decode of `parts` (stacked) against the host's Q8_0 rounding of
// their f16 decode (QuantizeHalfToQ8_0): every code and scale
// must be equal.
void Q8DecodeCase(const std::vector<Mat*>& parts, const char* role) {
  const int cols = parts[0]->cols;
  std::size_t rows = 0;
  for (const Mat* m : parts)
    rows += m->rows;
  void* h = DecodeStacked(parts);
  void* q = DecodeStackedQ8(parts);
  HipOk(hipDeviceSynchronize());
  const auto half =
      Down(static_cast<const std::uint16_t*>(h), rows * std::size_t(cols));
  const std::size_t bytes = rocm::HtQ8Bytes(rows, cols);
  const auto got = Down(static_cast<const std::uint8_t*>(q), bytes + kTail);
  std::vector<std::uint8_t> ref(bytes);
  QuantizeHalfToQ8_0(half.data(), half.size(), ref.data());
  std::size_t scales_off = 0;
  std::size_t codes_off = 0;
  bool within = true;
  for (std::size_t b = 0; b < bytes / 34; ++b) {
    const std::uint8_t* g = got.data() + b * 34;
    const std::uint8_t* r = ref.data() + b * 34;
    std::uint16_t gd = 0;
    std::uint16_t rd = 0;
    std::memcpy(&gd, g, 2);
    std::memcpy(&rd, r, 2);
    if (gd != rd) {
      ++scales_off;
      within = within && (gd > rd ? gd - rd : rd - gd) <= 1;
    }
    for (int j = 2; j < 34; ++j) {
      const int dq =
          static_cast<std::int8_t>(g[j]) - static_cast<std::int8_t>(r[j]);
      if (dq != 0 && codes_off < 6) {
        // The first mismatching codes in full: the value, its block's amax,
        // and x / d against x * (1 / d).
        float amax = 0.0F;
        for (int k = 0; k < 32; ++k)
          amax = std::max(amax, std::fabs(FromHalf(half[b * 32 + k])));
        const std::uint16_t bits = half[b * 32 + (j - 2)];
        const float x = FromHalf(bits);
        const float d = amax / 127.0F;
        std::printf(
            "MISMATCH %s block %zu j %d: x %.9g (bits %04x) amax %.9g "
            "d %.9g x/d %.9g x*(1/d) %.9g gpu %d host %d\n",
            role, b, j - 2, x, static_cast<unsigned>(bits), amax, d, x / d,
            x * (1.0F / d), static_cast<int>(static_cast<std::int8_t>(g[j])),
            static_cast<int>(static_cast<std::int8_t>(r[j])));
      }
      codes_off += dq != 0;
      within = within && dq >= -1 && dq <= 1;
    }
  }
  char what[200];
  std::snprintf(what, sizeof(what),
                "%s %zux%d: Q8_0 decode equals the host's Q8_0 rounding of the "
                "f16 decode (value: codes off; %zu scales off)",
                role, rows, cols, scales_off);
  Check(within && codes_off == 0 && scales_off == 0, what,
        static_cast<double>(codes_off));
  // Each part's blocks are the bytes of its decode alone.
  if (parts.size() > 1) {
    std::size_t offset = 0;
    bool same = true;
    for (Mat* m : parts) {
      void* alone = DecodeStackedQ8({m});
      HipOk(hipDeviceSynchronize());
      const std::size_t part = rocm::HtQ8Bytes(m->rows, cols);
      const auto a = Down(static_cast<const std::uint8_t*>(alone), part);
      same = same && std::equal(a.begin(), a.end(), got.begin() + offset);
      (void)hipFree(alone);
      offset += part;
    }
    std::snprintf(what, sizeof(what),
                  "%s: stacked Q8_0 decode equals each part decoded alone bit "
                  "for bit",
                  role);
    Check(same, what);
  }
  (void)hipFree(h);
  (void)hipFree(q);
}

// A dense projection of encoded `part_rows` (stacked), every width of kWidths.
void DenseRouteCase(const std::vector<int>& part_rows, int cols,
                    std::mt19937& rng, const char* role) {
  std::vector<Mat> mats;
  mats.reserve(part_rows.size());
  for (const int r : part_rows)
    mats.push_back(MakeMat(r, cols, rng, false, false));
  std::vector<Mat*> parts;
  std::size_t m = 0;
  for (Mat& mat : mats) {
    parts.push_back(&mat);
    m += mat.rows;
  }
  Q8DecodeCase(parts, role);
  void* w = DecodeStackedQ8(parts);
  const int widest = kWidths[2];
  const auto x = HalfRows(widest, cols, rng);
  const Input in(x);
  const char* kernel = HalfShape(m, cols) ? "F16 GEMM" : "W8A8";
  char what[200];
  std::vector<float> full;
  for (const int n : kWidths) {
    const auto stage = StageRoute(parts, in.half, n);
    const auto q8 = Q8Route(w, m, cols, in.half, in.f32, n);
    const double e = Gap(stage, q8, m, n);
    std::snprintf(what, sizeof(what),
                  "%s %zux%d n=%d: Q8_0 route (%s) matches the HT stage's GEMM",
                  role, m, cols, n, kernel);
    Check(e < kQ8RouteGate, what, e);
    if (n == widest)
      full = q8;
  }
  // Each row is the same bytes at every batch width and position.
  for (const int n : {kWidths[0], kWidths[1]}) {
    const int differ =
        RowsDiffer(Q8Route(w, m, cols, in.half, in.f32, n), full, m, n);
    std::snprintf(what, sizeof(what),
                  "%s %zux%d: the first %d rows of %d equal a batch of %d",
                  role, m, cols, n, widest, n);
    Check(differ == 0, what, differ);
  }
  const auto rotated =
      Rotated(x, widest, cols, m, 77, [&](const Input& r, int n) {
        return Q8Route(w, m, cols, r.half, r.f32, n);
      });
  std::snprintf(what, sizeof(what),
                "%s %zux%d: each row is the same at another batch position",
                role, m, cols);
  {
    const int differ = RowsDiffer(rotated, full, m, widest);
    Check(differ == 0, what, differ);
  }
  (void)hipFree(w);
  for (Mat& mat : mats)
    Free(mat);
}

// A stack of encoded and plain Q8_0 parts, as HtProjections::Q8Rows builds
// it when only some parts are encoded (attn_q encoded, attn_k and attn_v
// Q8_0): an encoded part decoded to Q8_0 blocks, a Q8_0 part copied. The
// stack holds each part's own bytes at its row offset, and its Q8_0 route
// matches each part's f16 GEMM (the encoded part's f16 decode, the Q8_0
// part's values).
void MixedQ8StackCase(int encoded_rows, const std::vector<int>& plain_rows,
                      int cols, std::mt19937& rng, const char* role) {
  Mat enc = MakeMat(encoded_rows, cols, rng, false, false);
  std::normal_distribution<float> nd(0.0F, 0.02F);
  std::vector<std::vector<std::uint8_t>> plain;
  std::vector<std::vector<std::uint16_t>> values;
  std::size_t m = enc.rows;
  for (const int r : plain_rows) {
    std::vector<std::uint16_t> h(static_cast<std::size_t>(r) * cols);
    for (auto& v : h)
      v = HalfBits(nd(rng));
    std::vector<std::uint8_t> q(rocm::HtQ8Bytes(r, cols));
    QuantizeHalfToQ8_0(h.data(), h.size(), q.data());
    // The Q8_0 part's own values, d * q, which its f16 GEMM reads.
    for (std::size_t b = 0; b < h.size() / 32; ++b) {
      std::uint16_t d = 0;
      std::memcpy(&d, q.data() + b * 34, 2);
      for (int j = 0; j < 32; ++j)
        h[b * 32 + j] = HalfBits(
            FromHalf(d) *
            static_cast<float>(static_cast<std::int8_t>(q[b * 34 + 2 + j])));
    }
    plain.push_back(std::move(q));
    values.push_back(std::move(h));
    m += r;
  }
  const std::size_t bytes = rocm::HtQ8Bytes(m, cols);
  void* stack = nullptr;
  HipOk(hipMalloc(&stack, bytes + kTail));
  HipOk(hipMemset(stack, 0, bytes + kTail));
  auto* base = static_cast<std::uint8_t*>(stack);
  if (!rocm::HtDecodeRotatedQ8(enc.d_codes, enc.d_su, enc.d_sv, enc.rows, cols,
                               base, nullptr, enc.Format())) {
    std::printf("stacked Q8_0 decode refused\n");
    std::exit(2);
  }
  std::size_t offset = rocm::HtQ8Bytes(enc.rows, cols);
  std::vector<std::uint8_t*> plain_dev;
  for (const auto& q : plain) {
    plain_dev.push_back(Up(q));
    HipOk(hipMemcpy(base + offset, plain_dev.back(), q.size(),
                    hipMemcpyDeviceToDevice));
    offset += q.size();
  }
  HipOk(hipDeviceSynchronize());
  // Bytes: the encoded part's decode alone, then each Q8_0 part as stored.
  const auto got = Down(static_cast<const std::uint8_t*>(stack), bytes);
  void* alone = DecodeStackedQ8({&enc});
  HipOk(hipDeviceSynchronize());
  const std::size_t enc_bytes = rocm::HtQ8Bytes(enc.rows, cols);
  const auto a = Down(static_cast<const std::uint8_t*>(alone), enc_bytes);
  bool same = std::equal(a.begin(), a.end(), got.begin());
  offset = enc_bytes;
  for (const auto& q : plain) {
    same = same && std::equal(q.begin(), q.end(), got.begin() + offset);
    offset += q.size();
  }
  char what[200];
  std::snprintf(what, sizeof(what),
                "%s %zux%d: mixed stack holds each part's own Q8_0 bytes", role,
                m, cols);
  Check(same, what);
  // Route: the stack's Q8_0 GEMM against each part's own f16 GEMM.
  std::vector<std::pair<void*, int>> weights;
  weights.emplace_back(DecodeStacked({&enc}), enc.rows);
  for (std::size_t i = 0; i < values.size(); ++i)
    weights.emplace_back(Up(values[i]), plain_rows[i]);
  const auto x = HalfRows(kWidths[1], cols, rng);
  const Input in(x);
  for (const int n : {kWidths[0], kWidths[1]}) {
    std::vector<float> ref(static_cast<std::size_t>(n) * m);
    std::size_t row0 = 0;
    for (const auto& [w, rows] : weights) {
      float* out = nullptr;
      HipOk(hipMalloc(&out, static_cast<std::size_t>(n) * rows * 4));
      if (!rocm::UnquantizedF16Gemm(w, AsHalf(in.half), out, n, rows, cols,
                                    nullptr)) {
        std::printf("UnquantizedF16Gemm refused\n");
        std::exit(2);
      }
      HipOk(hipDeviceSynchronize());
      const auto part = Down(out, static_cast<std::size_t>(n) * rows);
      for (int t = 0; t < n; ++t)
        std::memcpy(ref.data() + t * m + row0,
                    part.data() + static_cast<std::size_t>(t) * rows,
                    rows * sizeof(float));
      (void)hipFree(out);
      row0 += rows;
    }
    const auto q8 = Q8Route(stack, m, cols, in.half, in.f32, n);
    const double e = Gap(ref, q8, m, n);
    std::snprintf(what, sizeof(what),
                  "%s %zux%d n=%d: mixed stack's Q8_0 route (%s) matches each "
                  "part's f16 GEMM",
                  role, m, cols, n, HalfShape(m, cols) ? "F16 GEMM" : "W8A8");
    Check(e < kQ8RouteGate, what, e);
  }
  for (auto& [w, rows] : weights)
    (void)hipFree(w);
  for (std::uint8_t* d : plain_dev)
    (void)hipFree(d);
  (void)hipFree(alone);
  (void)hipFree(stack);
  Free(enc);
}

// The SSM output projection's padded rows (from 1,024 rows) against its
// unpadded rows below that: the same bytes per row.
void PaddedOutputCase(int rows, int cols, std::mt19937& rng) {
  Mat mat = MakeMat(rows, cols, rng, false, false);
  void* w = DecodeStackedQ8({&mat});
  const int n = kWidths[2];
  const std::size_t stride = cols + 32;
  const auto x = HalfRows(n, cols, rng);
  std::vector<_Float16> padded(static_cast<std::size_t>(n) * stride);
  for (int t = 0; t < n; ++t)
    std::memcpy(padded.data() + t * stride,
                x.data() + static_cast<std::size_t>(t) * cols,
                cols * sizeof(_Float16));
  const Input in(x);
  _Float16* dp = Up(padded);
  const auto strided = Q8Route(w, rows, cols, dp, nullptr, n, true, stride);
  char what[200];
  std::snprintf(what, sizeof(what),
                "ssm_out %dx%d n=%d padded rows: Q8_0 route matches the HT "
                "stage's GEMM",
                rows, cols, n);
  const double e = Gap(StageRoute({&mat}, in.half, n), strided, rows, n);
  Check(e < kQ8RouteGate, what, e);
  const int narrow = kWidths[1];
  const int differ =
      RowsDiffer(Q8Route(w, rows, cols, in.half, nullptr, narrow, true),
                 strided, rows, narrow);
  std::snprintf(
      what, sizeof(what),
      "ssm_out %dx%d: unpadded rows of a batch of %d equal the padded "
      "rows of %d",
      rows, cols, narrow, n);
  Check(differ == 0, what, differ);
  (void)hipFree(dp);
  (void)hipFree(w);
  Free(mat);
}

// The fused SSM input projection (DenseF16SsmGemm over Q8_0 rows: convolved
// q|k|v rows, z rows passed through) on the stacked qkv + z decode, against
// the HT stage's GEMM over each part and a CPU convolution of its qkv rows
// (zero history). Qwen4-35B-A3B's geometry: 8192 + 4096 rows of 2048.
void SsmInputCase(std::mt19937& rng) {
  constexpr int kChannels = 8192;
  constexpr int kZ = 4096;
  constexpr int kCols = 2048;
  constexpr std::size_t kM = kChannels + kZ;
  Mat qkv = MakeMat(kChannels, kCols, rng, false, false);
  Mat z = MakeMat(kZ, kCols, rng, false, false);
  void* w = DecodeStackedQ8({&qkv, &z});
  std::vector<float> taps(std::size_t{kChannels} * 4);
  std::uniform_real_distribution<float> tap(-0.5F, 0.5F);
  for (auto& v : taps)
    v = tap(rng);
  float* d_taps = Up(taps);
  float* history = nullptr;
  HipOk(hipMalloc(&history, std::size_t{3} * kChannels * 4));
  HipOk(hipMemset(history, 0, std::size_t{3} * kChannels * 4));
  const int widest = kWidths[2];
  const auto x = HalfRows(widest, kCols, rng);
  _Float16* dx = Up(x);
  // Raw z rows (and boundary q|k|v rows) at [n][kM]; convolved [n][channels].
  const auto fused = [&](const void* d, int n) {
    float* qkvz = nullptr;
    float* conv = nullptr;
    HipOk(hipMalloc(&qkvz, static_cast<std::size_t>(n) * kM * 4));
    HipOk(hipMalloc(&conv, static_cast<std::size_t>(n) * kChannels * 4));
    if (!rocm::DenseF16SsmGemm(rocm::DenseWeights::kQ8_0, w, AsHalf(d), d_taps,
                               history, qkvz, conv, n, kM, kCols, kChannels, 4,
                               nullptr)) {
      std::printf("DenseF16SsmGemm refused n=%d\n", n);
      std::exit(2);
    }
    HipOk(hipDeviceSynchronize());
    std::pair<std::vector<float>, std::vector<float>> r{
        Down(qkvz, static_cast<std::size_t>(n) * kM),
        Down(conv, static_cast<std::size_t>(n) * kChannels)};
    (void)hipFree(qkvz);
    (void)hipFree(conv);
    return r;
  };
  char what[200];
  std::vector<float> full_z;
  std::vector<float> full_conv;
  for (const int n : kWidths) {
    const auto stage = StageRoute({&qkv, &z}, dx, n);
    const auto [raw, conv] = fused(dx, n);
    std::snprintf(what, sizeof(what),
                  "ssm_in n=%d: fused z rows (Q8_0) match the HT stage's GEMM",
                  n);
    const double ez = Gap(stage, raw, kM, n, kChannels, kM);
    Check(ez < kQ8RouteGate, what, ez);
    // silu(w0 x[t-3] + w1 x[t-2] + w2 x[t-1] + w3 x[t]) of the stage's rows.
    std::vector<float> ref(static_cast<std::size_t>(n) * kChannels);
    for (int t = 0; t < n; ++t) {
      for (int c = 0; c < kChannels; ++c) {
        double acc = 0.0;
        for (int j = 0; j < 4; ++j) {
          const int src = t - 3 + j;
          if (src >= 0)
            acc +=
                static_cast<double>(taps[static_cast<std::size_t>(c) * 4 + j]) *
                stage[static_cast<std::size_t>(src) * kM + c];
        }
        ref[static_cast<std::size_t>(t) * kChannels + c] =
            static_cast<float>(acc / (1.0 + std::exp(-acc)));
      }
    }
    const double e = Gap(ref, conv, kChannels, n);
    std::snprintf(what, sizeof(what),
                  "ssm_in n=%d: fused convolved rows (Q8_0) match the HT "
                  "stage's GEMM and a CPU convolution",
                  n);
    Check(e < kQ8RouteGate, what, e);
    if (n == widest) {
      full_z = raw;
      full_conv = conv;
    }
  }
  for (const int n : {kWidths[0], kWidths[1]}) {
    const auto [raw, conv] = fused(dx, n);
    int differ = RowsDiffer(conv, full_conv, kChannels, n);
    for (int t = 0; t < n; ++t)
      differ += std::memcmp(raw.data() + t * kM + kChannels,
                            full_z.data() + t * kM + kChannels,
                            kZ * sizeof(float)) != 0;
    std::snprintf(what, sizeof(what),
                  "ssm_in: the first %d rows of %d equal a batch of %d", n,
                  widest, n);
    Check(differ == 0, what, differ);
  }
  (void)hipFree(dx);
  (void)hipFree(history);
  (void)hipFree(d_taps);
  (void)hipFree(w);
  Free(qkv);
  Free(z);
}

// EXL3-5b on Qwen4's shapes: products at every token count, verify batches
// equal to rows alone, and the f16 and Q8_0 decodes against the CPU weights.
void Exl3Cases(std::mt19937& rng, Scratch& s) {
  char what[160];
  for (const auto& [rows, cols] : {std::pair{12288, 2048},
                                   {8192, 2048},
                                   {512, 2048},
                                   {2048, 512},
                                   {2048, 4096}}) {
    Mat m = MakeMat(rows, cols, rng);
    const auto x = RandomRows(8, cols, rng);
    float* dx = Up(x);
    const auto batch = Run({&m}, dx, 8, s)[0];
    std::snprintf(what, sizeof(what), "EXL3 rows=%d cols=%d", rows, cols);
    const double e = Error(m, x, batch, 8);
    Check(e < 4e-3, what, e);
    int differ = 0;
    for (const int n : {1, 2, 3, 5, 6}) {
      const auto part = Run({&m}, dx, n, s)[0];
      for (std::size_t i = 0; i < part.size(); ++i)
        differ += part[i] != batch[i];
    }
    Check(differ == 0, "EXL3 smaller batches equal the batch of 8", differ);
    (void)hipFree(dx);

    const std::size_t n = m.w.size();
    void* f16 = DecodeStacked({&m});
    void* q8 = DecodeStackedQ8({&m});
    HipOk(hipDeviceSynchronize());
    const auto h = Down(static_cast<const std::uint16_t*>(f16), n);
    const auto q =
        Down(static_cast<const std::uint8_t*>(q8), rocm::HtQ8Bytes(rows, cols));
    double peak = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      peak = std::max(peak, std::fabs(static_cast<double>(m.w[i])));
      err = std::max(err,
                     std::fabs(static_cast<double>(m.w[i]) - FromHalf(h[i])));
    }
    Check(err / peak < 1e-3, "EXL3 f16 decode matches the CPU", err / peak);
    std::vector<std::uint8_t> want(q.size());
    QuantizeHalfToQ8_0(h.data(), n, want.data());
    Check(q == want, "EXL3 Q8_0 decode is its f16 decode, quantized");
    (void)hipFree(f16);
    (void)hipFree(q8);
    Free(m);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(20261207);
  Scratch s;
  // f16 rounding of the rotated input bounds the error near 1e-3 of peak.
  constexpr double kGate = 4e-3;
  char what[160];

  Exl3Cases(rng, s);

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
      {1024, 2560},  {128, 2560},  {256, 2560},  {6144, 2560},  {10240, 2560},
      {12288, 2560}, {640, 2560},  {1280, 2560}, {512, 2560},   {2560, 640},
      {2560, 6144},  {2560, 1024}, {512, 384},   {248320, 2560}};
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
                                  ld, nullptr, m.Format())) {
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

  // Parts decoded at their row offsets of one matrix: each part's rows are
  // the bytes of its decode alone, and match the CPU decoder.
  {
    Mat a = MakeMat(256, 2048, rng);
    Mat b = MakeMat(128, 2048, rng);
    void* stacked = DecodeStacked({&a, &b});
    void* alone_a = DecodeStacked({&a});
    void* alone_b = DecodeStacked({&b});
    HipOk(hipDeviceSynchronize());
    const std::size_t na = std::size_t{256} * 2048;
    const std::size_t nb = std::size_t{128} * 2048;
    const auto s16 = Down(static_cast<const std::uint16_t*>(stacked), na + nb);
    const auto a16 = Down(static_cast<const std::uint16_t*>(alone_a), na);
    const auto b16 = Down(static_cast<const std::uint16_t*>(alone_b), nb);
    Check(std::equal(a16.begin(), a16.end(), s16.begin()) &&
              std::equal(b16.begin(), b16.end(), s16.begin() + na),
          "stacked f16 decode equals each part decoded alone bit for bit");
    std::vector<std::uint16_t> cpu(na + nb);
    for (std::size_t i = 0; i < na; ++i)
      cpu[i] = HalfBits(a.w[i]);
    for (std::size_t i = 0; i < nb; ++i)
      cpu[na + i] = HalfBits(b.w[i]);
    double peak = 0.0;
    double gap = 0.0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
      peak = std::max(peak, std::fabs(static_cast<double>(FromHalf(cpu[i]))));
      gap = std::max(gap, std::fabs(static_cast<double>(FromHalf(cpu[i])) -
                                    FromHalf(s16[i])));
    }
    // One f16 rounding each side of the f32 decode: within 1e-3 of the
    // largest weight, as the folded decode above.
    Check(gap / peak < 1e-3, "stacked f16 decode matches the CPU f16 decode",
          gap / peak);
    (void)hipFree(stacked);
    (void)hipFree(alone_a);
    (void)hipFree(alone_b);
    Free(a);
    Free(b);
  }

  // The Q8_0 routes at Qwen4-35B-A3B's projection shapes.
  DenseRouteCase({2048}, 4096, rng, "ssm_out/attn_out");
  DenseRouteCase({512}, 2048, rng, "shexp gate/up, indexer_q");
  DenseRouteCase({128}, 2048, rng, "indexer_k");
  DenseRouteCase({2048}, 512, rng, "shexp down");
  DenseRouteCase({8192, 4096}, 2048, rng, "ssm_in unfused");
  DenseRouteCase({8192, 512, 512}, 2048, rng, "attn_qkv unfused");
  MixedQ8StackCase(8192, {512, 512}, 2048, rng, "attn q encoded, k/v Q8_0");
  MixedQ8StackCase(512, {512}, 2048, rng, "encoded + Q8_0, W8A8 shape");
  PaddedOutputCase(2048, 4096, rng);
  SsmInputCase(rng);

  std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}
