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

// Scratch bench (not for upstream): dense GEMM time per raster group size.
int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  struct Shape { const char* name; std::size_t m, k; bool q8; bool padded; };
  const Shape shapes[] = {{"out-f16s", 2560, 6144, false, true}, {"out-q8", 2560, 6144, true, false},
                          {"out-q8s", 2560, 6144, true, true},   {"qkv-f16", 10240, 2560, false, false},
                          {"q-f16", 12288, 2560, false, false},  {"gate-f16", 6144, 2560, false, false},
                          {"qkv-q8", 10240, 2560, true, false},  {"hcup4-f16", 8192, 256, false, false},
                          {"hcup-f16", 10240, 320, false, false}, {"hcup-q8", 10240, 320, true, false}};
  const unsigned groups[] = {0, 128, 256, 512, 1024, 2048, 4096, 16384};
  for (const std::uint32_t tokens : {14336U, 8192U, 4096U, 2048U}) {
    for (const Shape& s : shapes) {
      void* w = s.q8 ? static_cast<void*>(Upload(Q8Weights(s.m, s.k, 11U)))
                     : static_cast<void*>(Upload(F16Weights(s.m * s.k, 11U)));
      auto* x = Upload(Activations(std::size_t{tokens} * s.k, 12U));
      const std::size_t stride = s.padded ? s.k + 32 : 0;
      __half* xin = x;
      if (s.padded) {
        xin = static_cast<__half*>(Zeros(std::size_t{tokens} * stride * sizeof(__half)));
        CheckHip(hipMemcpy2D(xin, stride * sizeof(__half), x, s.k * sizeof(__half), s.k * sizeof(__half), tokens,
                             hipMemcpyDeviceToDevice), "pad");
      }
      auto* y = static_cast<float*>(Zeros(std::size_t{tokens} * s.m * sizeof(float)));
      const double flops = 2.0 * tokens * s.m * s.k;
      std::uint64_t ref = 0;
      for (const unsigned g : groups) {
        q::ScratchSetRasterGroup(g);
        bool ok = true;
        const double ms = MedianMs([&] {
          if (s.q8 || s.padded || std::string(s.name).rfind("hcup", 0) == 0)
            ok = ok && q::DenseF16Gemm(s.q8 ? q::DenseWeights::kQ8_0 : q::DenseWeights::kF16, w, xin, y, tokens, s.m,
                                       s.k, nullptr, stride);
          else
            ok = ok && q::UnquantizedF16Gemm(w, xin, y, tokens, s.m, s.k, nullptr);
        }, reps);
        const std::uint64_t h = Hash(y, std::size_t{tokens} * s.m * sizeof(float));
        if (g == 0) ref = h;
        std::printf("%-9s tokens %5u group %5u  %8.3f ms %6.2f TFLOPS %s%s\n", s.name, tokens, g, ms,
                    flops / ms / 1e9, ok ? "" : "REFUSED ", h == ref ? "" : "HASH-DIFFERS");
      }
      q::ScratchSetRasterGroup(0);
      CheckHip(hipFree(w), "hipFree");
      CheckHip(hipFree(x), "hipFree");
      if (s.padded) CheckHip(hipFree(xin), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
