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

// Scratch bench (not for upstream): F16-weight projections of Flash-Next at the
// shapes the HT4 wide route runs, on UnquantizedF16Gemm (the route today) and
// DenseF16Gemm(kF16) (main's tuned plans for Q8_0/F16 projections).
int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  struct Shape { const char* name; std::size_t m, k; };
  const Shape shapes[] = {{"qkv", 10240, 2560}, {"q", 12288, 2560}, {"gate", 6144, 2560},
                          {"out", 2560, 6144}, {"shexp-gu", 1280, 2560}, {"shexp-dn", 2560, 640},
                          {"kv", 512, 2560}, {"hcup", 10240, 320}};
  for (const std::uint32_t tokens : {14336U, 4096U}) {
    for (const Shape& s : shapes) {
      auto* w = Upload(F16Weights(s.m * s.k, 11U));
      auto* x = Upload(Activations(std::size_t{tokens} * s.k, 12U));
      auto* y = static_cast<float*>(Zeros(std::size_t{tokens} * s.m * sizeof(float)));
      const double flops = 2.0 * tokens * s.m * s.k;
      const auto run = [&](const char* route, const std::function<bool()>& f) {
        bool ok = true;
        const double ms = MedianMs([&] { ok = ok && f(); }, reps);
        std::printf("%-9s tokens %5u  m %5zu k %5zu  %-10s %s %8.3f ms %6.2f TFLOPS hash %016llx\n", s.name,
                    tokens, s.m, s.k, route, ok ? "ok " : "REF", ms, flops / ms / 1e9,
                    static_cast<unsigned long long>(Hash(y, std::size_t{tokens} * s.m * sizeof(float))));
      };
      run("unquant", [&] { return q::UnquantizedF16Gemm(w, x, y, tokens, s.m, s.k, nullptr); });
      run("dense-f16", [&] { return q::DenseF16Gemm(q::DenseWeights::kF16, w, x, y, tokens, s.m, s.k, nullptr); });
      if (s.k == 6144) {
        const std::size_t stride = s.k + 32;
        auto* padded = static_cast<__half*>(Zeros(std::size_t{tokens} * stride * sizeof(__half)));
        CheckHip(hipMemcpy2D(padded, stride * sizeof(__half), x, s.k * sizeof(__half), s.k * sizeof(__half),
                             tokens, hipMemcpyDeviceToDevice), "pad");
        run("dense-f16s", [&] {
          return q::DenseF16Gemm(q::DenseWeights::kF16, w, padded, y, tokens, s.m, s.k, nullptr, stride);
        });
        CheckHip(hipFree(padded), "hipFree");
      }
      CheckHip(hipFree(w), "hipFree");
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
