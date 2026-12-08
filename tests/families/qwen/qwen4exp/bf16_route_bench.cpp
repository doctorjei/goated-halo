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

// Scratch bench (not for upstream): the kernels Qwen4 UD-Q8_K_XL's BF16
// projections (uploaded as F16) run on, each with F16 weights against the same
// kernel with Q8_0 weights (the format its plans were tuned for), and the plain
// UnquantizedF16Gemm where the kernel is a plain GEMM.
int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  constexpr std::uint32_t kHidden = 2048;
  for (const std::uint32_t tokens : {14336U, 4096U}) {
    const auto report = [&](const char* name, const char* route, double flops,
                            bool ok, double ms) {
      std::printf("%-10s tokens %5u  %-10s %s %8.3f ms %6.2f TFLOPS\n", name,
                  tokens, route, ok ? "ok " : "REF", ms, flops / ms / 1e9);
    };
    // Plain GEMMs: SSM out [2048, 4096], attention out [2048, 4096], shared
    // expert gate/up [512, 2048] and down [2048, 512].
    struct Shape { const char* name; std::size_t m, k; };
    for (const Shape s : {Shape{"ssm-out", 2048, 4096}, Shape{"attn-out", 2048, 4096},
                          Shape{"shexp-gu", 512, 2048}, Shape{"shexp-dn", 2048, 512}}) {
      auto* wf = Upload(F16Weights(s.m * s.k, 11U));
      auto* wq = Upload(Q8Weights(s.m, s.k, 13U));
      auto* x = Upload(Activations(std::size_t{tokens} * s.k, 12U));
      auto* y = static_cast<float*>(Zeros(std::size_t{tokens} * s.m * sizeof(float)));
      const double flops = 2.0 * tokens * s.m * s.k;
      const auto run = [&](const char* route, const std::function<bool()>& f) {
        bool ok = true;
        const double ms = MedianMs([&] { ok = ok && f(); }, reps);
        report(s.name, route, flops, ok, ms);
      };
      run("q8-dense", [&] { return q::DenseF16Gemm(q::DenseWeights::kQ8_0, wq, x, y, tokens, s.m, s.k, nullptr); });
      run("f16-dense", [&] { return q::DenseF16Gemm(q::DenseWeights::kF16, wf, x, y, tokens, s.m, s.k, nullptr); });
      run("f16-plain", [&] { return q::UnquantizedF16Gemm(wf, x, y, tokens, s.m, s.k, nullptr); });
      CheckHip(hipFree(wf), "hipFree");
      CheckHip(hipFree(wq), "hipFree");
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
    // Fused SSM input projection [12288 = 8192 qkv + 4096 z, 2048] with the
    // convolution epilogue.
    {
      constexpr std::uint32_t m = 12288, channels = 8192, taps = 4;
      auto* wf = Upload(F16Weights(std::size_t{m} * kHidden, 21U));
      auto* wq = Upload(Q8Weights(m, kHidden, 23U));
      auto* x = Upload(Activations(std::size_t{tokens} * kHidden, 22U));
      std::vector<float> conv(std::size_t{channels} * taps);
      std::uint32_t seed = 5U;
      for (auto& v : conv) v = static_cast<float>(static_cast<int>(Next(&seed) % 201) - 100) / 400.0F;
      auto* conv_w = Upload(conv);
      auto* history = static_cast<float*>(Zeros(std::size_t{channels} * taps * sizeof(float)));
      auto* qkvz = static_cast<float*>(Zeros(std::size_t{tokens} * m * sizeof(float)));
      auto* convolved = static_cast<float*>(Zeros(std::size_t{tokens} * channels * sizeof(float)));
      const double flops = 2.0 * tokens * m * kHidden;
      for (const bool f16 : {false, true}) {
        bool ok = true;
        const double ms = MedianMs([&] {
          ok = ok && q::DenseF16SsmGemm(f16 ? q::DenseWeights::kF16 : q::DenseWeights::kQ8_0,
                                        f16 ? static_cast<const void*>(wf) : wq, x, conv_w, history,
                                        qkvz, convolved, tokens, m, kHidden, channels, taps, nullptr);
        }, reps);
        report("ssm-in", f16 ? "f16-fused" : "q8-fused", flops, ok, ms);
      }
      CheckHip(hipFree(wf), "hipFree"); CheckHip(hipFree(wq), "hipFree"); CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(conv_w), "hipFree"); CheckHip(hipFree(history), "hipFree");
      CheckHip(hipFree(qkvz), "hipFree"); CheckHip(hipFree(convolved), "hipFree");
    }
    // Fused attention projection [(2 x 16 + 4) x 256 = 9216, 2048] with head
    // norms and RoPE.
    {
      constexpr std::uint32_t heads = 16, m = (2 * heads + 4) * 256;
      auto* wf = Upload(F16Weights(std::size_t{m} * kHidden, 31U));
      auto* wq = Upload(Q8Weights(m, kHidden, 33U));
      auto* x = Upload(Activations(std::size_t{tokens} * kHidden, 32U));
      auto* gamma = Upload(std::vector<float>(256, 1.0F));
      std::vector<std::uint32_t> pos(tokens);
      for (std::uint32_t i = 0; i < tokens; ++i) pos[i] = i;
      auto* position = Upload(pos);
      auto* query = static_cast<float*>(Zeros(std::size_t{tokens} * heads * 256 * sizeof(float)));
      auto* gate = static_cast<float*>(Zeros(std::size_t{tokens} * heads * 256 * sizeof(float)));
      auto* keys = static_cast<__half*>(Zeros(std::size_t{tokens} * 2 * 256 * sizeof(__half)));
      auto* values = static_cast<__half*>(Zeros(std::size_t{tokens} * 2 * 256 * sizeof(__half)));
      const double flops = 2.0 * tokens * m * kHidden;
      for (const bool f16 : {false, true}) {
        bool ok = true;
        const double ms = MedianMs([&] {
          ok = ok && q::AttentionF16Gemm(f16 ? q::DenseWeights::kF16 : q::DenseWeights::kQ8_0,
                                         f16 ? static_cast<const void*>(wf) : wq, x, gamma, gamma,
                                         query, gate, keys, values, tokens, position, 1.0e7F, 1.0e-6F,
                                         heads, kHidden, nullptr);
        }, reps);
        report("attn-qkv", f16 ? "f16-fused" : "q8-fused", flops, ok, ms);
      }
      CheckHip(hipFree(wf), "hipFree"); CheckHip(hipFree(wq), "hipFree"); CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(gamma), "hipFree"); CheckHip(hipFree(position), "hipFree");
      CheckHip(hipFree(query), "hipFree"); CheckHip(hipFree(gate), "hipFree");
      CheckHip(hipFree(keys), "hipFree"); CheckHip(hipFree(values), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
