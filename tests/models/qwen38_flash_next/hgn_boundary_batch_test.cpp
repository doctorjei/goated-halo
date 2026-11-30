// Batched halogen-form decode boundary (HgnDecodeDownBatch / HgnDecodeUpMixBatch) against
// the one-token kernels, token by token: every output must match bit for bit. Then the time
// per mixer at 1 to 8 tokens over 97 distinct weight sets (as in a forward), batched against
// the one-token kernels launched for all tokens.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace q = gufo::models::qwen38_flash_next::rocm;
namespace {
#define HIP_OK(x)                                                                         \
  do {                                                                                    \
    hipError_t e_ = (x);                                                                  \
    if (e_ != hipSuccess) { std::printf("HIP error %s line %d\n", hipGetErrorString(e_), __LINE__); std::exit(2); } \
  } while (0)
std::size_t RowBytes(int K) { return (static_cast<std::size_t>(13) * K / 16 + 15) / 16 * 16; }
std::uint16_t HalfBits(float f) {
  _Float16 h = static_cast<_Float16>(f); std::uint16_t b; std::memcpy(&b, &h, 2); return b;
}
std::vector<std::uint8_t> Payload(int N, int K, std::mt19937& rng) {
  const std::size_t S = RowBytes(K);
  std::vector<std::uint8_t> p(static_cast<std::size_t>(N) * S, 0);
  std::uniform_real_distribution<float> sc(0.0005f, 0.004f), bi(-0.1f, 0.0f);
  for (int r = 0; r < N; ++r) {
    std::uint8_t* row = p.data() + static_cast<std::size_t>(r) * S;
    for (int i = 0; i < 3 * K / 4; ++i) row[i] = static_cast<std::uint8_t>(rng());
    for (int g = 0; g < K / 64; ++g) {
      const std::uint16_t hs = HalfBits(sc(rng)), hb = HalfBits(bi(rng));
      std::memcpy(row + 3 * K / 4 + 4 * g, &hs, 2);
      std::memcpy(row + 3 * K / 4 + 4 * g + 2, &hb, 2);
    }
  }
  return p;
}
template <typename T> T* Up(const std::vector<T>& h) {
  T* d = nullptr; HIP_OK(hipMalloc(&d, h.size() * sizeof(T) + 4096));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice)); return d;
}
template <typename T> std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n); HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return h;
}
std::uint16_t Bf16Bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return static_cast<std::uint16_t>(u >> 16); }
}  // namespace

int main() {
  constexpr std::uint32_t H = 2560, K = 4 * H, R = 320, W = 4;
  const float c = 0.25f;
  std::mt19937 rng(11);
  int fails = 0;
  auto down = Payload(R, K, rng), inject = Payload(W, K, rng), up = Payload(K, R, rng);
  auto* dd = Up(down); auto* di = Up(inject); auto* du = Up(up);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::uint16_t> xn(8 * K);
  for (auto& v : xn) v = Bf16Bits(nd(rng));
  auto* dx = Up(xn);
  float *lo1, *w1, *m1, *lob, *wb, *mb;
  for (float** p : {&lo1, &w1, &m1, &lob, &wb, &mb}) HIP_OK(hipMalloc(p, 8 * K * sizeof(float)));
  for (int n : {2, 3, 5, 8}) {
    for (int t = 0; t < n; ++t) {
      // Activations are bf16 bits: token t's R values start at 16-bit index t * R.
      float* lo_t = reinterpret_cast<float*>(reinterpret_cast<std::uint16_t*>(lo1) + t * R);
      if (!q::HgnDecodeDown(dd, di, dx + t * K, lo_t, w1 + t * W, 1, R, W, K, c, nullptr)) std::exit(3);
      if (!q::HgnDecodeUpMix(du, lo_t, dx + t * K, m1 + t * H, nullptr, 1, H, R, nullptr)) std::exit(3);
    }
    if (!q::HgnDecodeDownBatch(dd, di, dx, lob, wb, n, R, W, K, c, nullptr)) std::exit(3);
    if (!q::HgnDecodeUpMixBatch(du, lob, dx, mb, nullptr, n, H, R, nullptr)) std::exit(3);
    HIP_OK(hipDeviceSynchronize());
    auto cmp = [&](const float* a, const float* b, std::size_t cnt, const char* what) {
      auto ha = Down(a, cnt), hb = Down(b, cnt); int d = 0;
      for (std::size_t i = 0; i < cnt; ++i) d += std::memcmp(&ha[i], &hb[i], 4) != 0;
      std::printf("%s n=%d %s: %d of %zu differ\n", d ? "FAIL" : "PASS", n, what, d, cnt);
      fails += d != 0;
    };
    cmp(lo1, lob, n * R / 2, "activations (bf16 pairs)");
    cmp(w1, wb, n * W, "stream weights");
    cmp(m1, mb, n * H, "mixed");
  }
  std::printf("%s\n", fails ? "FAILURES" : "ALL PASS");
  // Timing: 97 mixers, distinct weights.
  const int kM = 97;
  std::vector<std::uint8_t*> ds, is, us;
  for (int i = 0; i < kM; ++i) { ds.push_back(Up(Payload(R, K, rng))); is.push_back(Up(Payload(W, K, rng))); us.push_back(Up(Payload(K, R, rng))); }
  hipEvent_t e0, e1; HIP_OK(hipEventCreate(&e0)); HIP_OK(hipEventCreate(&e1));
  for (int n : {1, 4, 8}) {
    for (int batched = 0; batched < 2; ++batched) {
      float best = 1e9f;
      for (int rep = 0; rep < 3; ++rep) {
        HIP_OK(hipEventRecord(e0, nullptr));
        for (int it = 0; it < 5; ++it)
          for (int i = 0; i < kM; ++i) {
            if (batched) {
              q::HgnDecodeDownBatch(ds[i], is[i], dx, lob, wb, n, R, W, K, c, nullptr);
              q::HgnDecodeUpMixBatch(us[i], lob, dx, mb, nullptr, n, H, R, nullptr);
            } else {
              q::HgnDecodeDown(ds[i], is[i], dx, lo1, w1, n, R, W, K, c, nullptr);
              q::HgnDecodeUpMix(us[i], lo1, dx, m1, nullptr, n, H, R, nullptr);
            }
          }
        HIP_OK(hipEventRecord(e1, nullptr)); HIP_OK(hipEventSynchronize(e1));
        float ms = 0; HIP_OK(hipEventElapsedTime(&ms, e0, e1)); best = ms < best ? ms : best;
      }
      std::printf("TIME n=%d %s: %.1f us per mixer (down + up/mix)\n", n, batched ? "batched" : "one-token kernels",
                  best * 1000 / (5 * kM));
    }
  }
  return fails ? 1 : 0;
}
