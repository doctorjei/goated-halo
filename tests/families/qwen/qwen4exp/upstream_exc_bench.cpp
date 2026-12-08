#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/blaslt.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

void* Zeros(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes), "hipMemset");
  return p;
}

// Q8_0 rows: per 32 codes a F16 scale near 1/256 and random codes.
std::vector<std::uint8_t> Q8Weights(std::size_t rows, std::size_t k,
                                    std::uint32_t seed) {
  const std::size_t blocks = rows * (k / 32);
  std::vector<std::uint8_t> w(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(
        (1.0F + static_cast<float>(Next(&seed) % 64) / 64.0F) / 256.0F);
    std::memcpy(&w[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      w[b * 34 + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
  }
  return w;
}

std::vector<__half> Activations(std::size_t count, std::uint32_t seed) {
  std::vector<__half> x(count);
  for (auto& v : x)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F);
  return x;
}

std::uint64_t Hash(const void* device, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  CheckHip(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : host)
    h = (h ^ c) * 1099511628211ULL;
  return h;
}

double MedianMs(const std::function<void()>& launch, int reps) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  for (int i = 0; i < 2; ++i)
    launch();
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
  }
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

std::vector<__half> F16Weights(std::size_t count, std::uint32_t seed) {
  std::vector<__half> w(count);
  for (auto& v : w)
    v = __float2half(
        (static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
         1000.0F) * 0.05F);
  return w;
}

}  // namespace

namespace gufo::models::qwen4exp::rocm {
void ScratchSetRasterGroup(unsigned tokens);
}

// Scratch bench (not for upstream): upstream main with and without #1759's
// full-row-group exception. Group 0 = main's rule; 256 = the byte rule.
int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 15;
  for (const std::uint32_t tokens : {14336U, 8192U, 4096U, 2048U, 1024U}) {
    for (const auto& s : {std::pair{"hcmix-qwen4", std::pair{2048U, 256U}}, std::pair{"hcmix-flash", std::pair{2560U, 320U}}}) {
      const std::uint32_t hidden = s.second.first, rank = s.second.second;
      auto* w = Upload(Q8Weights(4 * hidden, rank, 51U));
      auto* low = Upload(Activations(std::size_t{tokens} * rank, 52U));
      auto* xn = Upload(Activations(std::size_t{tokens} * 4 * hidden, 53U));
      auto* mixed = static_cast<__half*>(Zeros(std::size_t{tokens} * hidden * sizeof(__half)));
      const std::size_t q8_bytes = ((tokens + 15) / 16) * std::size_t{hidden / 32} * 576;
      auto* mixed_q8 = Zeros(q8_bytes);
      std::uint64_t ref = 0;
      for (const unsigned g : {0U, 256U, 4096U}) {
        q::ScratchSetRasterGroup(g);
        const double ms = MedianMs([&] {
          if (!q::HcMixF16Gemm(w, low, xn, nullptr, nullptr, mixed, mixed_q8, nullptr, tokens, hidden, rank, nullptr))
            throw std::runtime_error("HcMixF16Gemm");
        }, reps);
        const std::uint64_t h = Hash(mixed, std::size_t{tokens} * hidden * sizeof(__half)) ^ Hash(mixed_q8, q8_bytes);
        if (g == 0) ref = h;
        std::printf("%-12s tokens %5u group %5u  %8.3f ms %s\n", s.first, tokens, g, ms, h == ref ? "" : "HASH-DIFFERS");
      }
      q::ScratchSetRasterGroup(0);
      for (void* p : {static_cast<void*>(w), static_cast<void*>(low), static_cast<void*>(xn), static_cast<void*>(mixed), mixed_q8})
        CheckHip(hipFree(p), "hipFree");
    }
    for (const bool padded : {false, true}) {
      const std::size_t m = 2560, k = 6144, stride = padded ? k + 32 : 0;
      auto* w = Upload(Q8Weights(m, k, 11U));
      auto* x = Upload(Activations(std::size_t{tokens} * k, 12U));
      __half* xin = x;
      if (padded) {
        xin = static_cast<__half*>(Zeros(std::size_t{tokens} * stride * sizeof(__half)));
        CheckHip(hipMemcpy2D(xin, stride * sizeof(__half), x, k * sizeof(__half), k * sizeof(__half), tokens,
                             hipMemcpyDeviceToDevice), "pad");
      }
      auto* y = static_cast<float*>(Zeros(std::size_t{tokens} * m * sizeof(float)));
      std::uint64_t ref = 0;
      for (const unsigned g : {0U, 4096U}) {
        q::ScratchSetRasterGroup(g);
        bool ok = true;
        const double ms = MedianMs([&] { ok = ok && q::DenseF16Gemm(w, xin, y, tokens, m, k, nullptr, stride); }, reps);
        const std::uint64_t h = Hash(y, std::size_t{tokens} * m * sizeof(float));
        if (g == 0) ref = h;
        std::printf("%-12s tokens %5u group %5u  %8.3f ms %s%s\n", padded ? "out-q8s" : "out-q8", tokens, g, ms,
                    ok ? "" : "REFUSED ", h == ref ? "" : "HASH-DIFFERS");
      }
      q::ScratchSetRasterGroup(0);
      CheckHip(hipFree(w), "hipFree");
      CheckHip(hipFree(x), "hipFree");
      if (padded) CheckHip(hipFree(xin), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
