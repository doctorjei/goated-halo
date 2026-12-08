#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "tests/families/qwen/qwen4exp/f16_tile_sweep.hpp"

// Scratch sweep (not for upstream): the fused SSM input and attention QKV
// projections with F16 weights (how UD-Q8_K_XL's BF16 projections are
// uploaded) over alternative tile plans of the same kernel template, at
// Qwen4-35B-A3B and Flash-Next shapes, 4,096 and 14,336 tokens. Every plan's
// outputs are compared bit for bit with today's kF16 plan; Q8_0 weights in the
// production plan and the production F16 entry are timed beside them.
//
// Output lines:
//   <model> <kernel> tokens <n> <variant> <exact|DIFF n|n/a> <ms> <TFLOPS>
//       <vs current F16> <vs Q8_0>
// then one "best" line per model, kernel and token count.

namespace {

namespace q = gufo::models::qwen4exp::rocm;
namespace sweep = gufo::models::qwen4exp::rocm::f16_tile_sweep;

// Every launch, fill and timing event runs on this one stream.
hipStream_t g_stream = nullptr;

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

/// A device buffer with a byte count, so outputs can be reset and read back.
struct Buffer {
  void* p = nullptr;
  std::size_t bytes = 0;
  explicit Buffer(std::size_t n) : bytes(n) {
    CheckHip(hipMalloc(&p, n), "hipMalloc");
  }
  ~Buffer() { (void)hipFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template<typename T>
  T* as() const { return static_cast<T*>(p); }
  /// Rows a fused epilogue leaves unwritten keep this pattern in every run.
  void Fill() const {
    CheckHip(hipMemsetAsync(p, 0x5A, bytes, g_stream), "hipMemsetAsync");
  }
  std::vector<std::uint8_t> Read() const {
    std::vector<std::uint8_t> h(bytes);
    CheckHip(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost),
             "hipMemcpy");
    return h;
  }
};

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

std::vector<__half> Uniform(std::size_t count, float scale,
                            std::uint32_t seed) {
  std::vector<__half> x(count);
  for (auto& v : x)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F * scale);
  return x;
}

double MedianMs(const std::function<void()>& launch, int reps) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  // Five warm-ups: clocks ramp after the readback gaps between plans.
  for (int i = 0; i < 5; ++i)
    launch();
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    CheckHip(hipEventRecord(start, g_stream), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, g_stream), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
  }
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(stop), "hipEventDestroy");
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

/// Differing 4-byte words between two readbacks of the same buffers.
std::size_t DiffWords(const std::vector<std::vector<std::uint8_t>>& a,
                      const std::vector<std::vector<std::uint8_t>>& b) {
  std::size_t diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(a[i].data(), b[i].data(), a[i].size()) == 0)
      continue;
    for (std::size_t j = 0; j + 4 <= a[i].size(); j += 4)
      diff += std::memcmp(&a[i][j], &b[i][j], 4) != 0;
  }
  return diff;
}

struct Model {
  const char* name;
  std::uint32_t hidden, heads, ssm_v_heads;
};

/// Times and checks one kernel's plans at one shape. `run(i)` launches plan
/// i (false when the plan does not fit the shape); `outputs` are every
/// buffer the kernel writes.
void Sweep(const Model& model, const char* kernel, std::uint32_t tokens,
           double flops, int reps, int count,
           const std::function<sweep::Variant(int)>& variant,
           const std::function<std::string(int)>& label,
           const std::function<bool(int)>& run,
           const std::function<bool()>& run_q8,
           const std::function<bool()>& run_production,
           const std::vector<const Buffer*>& outputs) {
  const auto read_after = [&](const std::function<bool()>& f, bool* ok) {
    for (const Buffer* b : outputs) b->Fill();
    *ok = f();
    CheckHip(hipGetLastError(), "launch");
    CheckHip(hipStreamSynchronize(g_stream), "run");
    std::vector<std::vector<std::uint8_t>> all;
    for (const Buffer* b : outputs) all.push_back(b->Read());
    return all;
  };
  int current = 0;
  for (int i = 0; i < count; ++i)
    if (variant(i).current) current = i;
  bool ok = false;
  const auto reference = read_after([&] { return run(current); }, &ok);
  if (!ok) throw std::runtime_error("current plan rejected the shape");
  // A reference left at the fill pattern would make failed variants match.
  for (const auto& out : reference) {
    bool all_fill = !out.empty();
    for (std::uint8_t v : out) all_fill = all_fill && v == 0x5A;
    if (all_fill) throw std::runtime_error("current plan wrote no output");
  }

  const auto time = [&](const std::function<bool()>& f) {
    bool good = true;
    const double ms = MedianMs([&] { good = f() && good; }, reps);
    return good ? ms : -1.0;
  };
  const double q8_ms = time(run_q8);
  const double current_ms = time([&] { return run(current); });
  const auto line = [&](const std::string& name, const std::string& state,
                        double ms) {
    if (ms < 0) {
      std::printf("%-10s %-8s tokens %5u  %-14s %-10s\n", model.name, kernel,
                  tokens, name.c_str(), state.c_str());
      return;
    }
    std::printf(
        "%-10s %-8s tokens %5u  %-14s %-10s %8.3f ms %6.2f TFLOPS  "
        "%6.3fx cur  %6.3fx q8\n",
        model.name, kernel, tokens, name.c_str(), state.c_str(), ms,
        flops / ms / 1e9, ms / current_ms, ms / q8_ms);
  };
  line("q8-current", "timing", q8_ms);
  {
    const auto out = read_after(run_production, &ok);
    const std::size_t d = DiffWords(reference, out);
    line("f16-production", !ok ? "REJECTED" : d == 0 ? "exact"
                                 : "DIFF " + std::to_string(d),
         ok ? time(run_production) : -1.0);
  }
  int best = -1;
  double best_ms = 0;
  for (int i = 0; i < count; ++i) {
    const auto out = read_after([&] { return run(i); }, &ok);
    if (!ok) {
      line(label(i), "n/a", -1.0);
      continue;
    }
    const std::size_t d = DiffWords(reference, out);
    const double ms = i == current ? current_ms : time([&] { return run(i); });
    line(label(i) + (i == current ? "*" : ""),
         d == 0 ? "exact" : "DIFF " + std::to_string(d), ms);
    if (d == 0 && (best < 0 || ms < best_ms)) {
      best = i;
      best_ms = ms;
    }
  }
  if (best < 0) {
    std::printf("%-10s %-8s tokens %5u  best exact: none\n", model.name,
                kernel, tokens);
    return;
  }
  std::printf(
      "%-10s %-8s tokens %5u  best exact %s: %.3f ms vs current F16 %.3f ms "
      "(%.3fx) vs Q8_0 %.3f ms (%.3fx)\n",
      model.name, kernel, tokens, label(best).c_str(), best_ms, current_ms,
      best_ms / current_ms, q8_ms, best_ms / q8_ms);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  CheckHip(hipStreamCreate(&g_stream), "hipStreamCreate");
  hipEvent_t z_start = nullptr;
  CheckHip(hipEventCreateWithFlags(&z_start, hipEventDisableTiming),
           "hipEventCreate");
  // Qwen4-35B-A3B and Qwen3.8-Flash-Next (kQwen4_35B_A3BGeometry,
  // kFlashNextGeometry).
  for (const Model model : {Model{"qwen4", 2048, 16, 32},
                            Model{"flashnext", 2560, 24, 48}}) {
    const std::uint32_t hidden = model.hidden;
    for (const std::uint32_t tokens : {4096U, 14336U}) {
      auto* x = Upload(Uniform(std::size_t{tokens} * hidden, 1.0F, 12U));
      // SSM input [conv + z, hidden] with the four-tap convolution.
      {
        const std::uint32_t channels = 2 * 2048 + model.ssm_v_heads * 128;
        const std::uint32_t m = channels + model.ssm_v_heads * 128;
        auto* wf = Upload(Uniform(std::size_t{m} * hidden, 0.05F, 21U));
        auto* wq = Upload(Q8Weights(m, hidden, 23U));
        std::vector<float> conv(std::size_t{channels} * 4);
        std::uint32_t seed = 5U;
        for (auto& v : conv)
          v = static_cast<float>(static_cast<int>(Next(&seed) % 201) - 100) /
              400.0F;
        auto* conv_w = Upload(conv);
        std::vector<float> hist(std::size_t{channels} * 4);
        for (auto& v : hist)
          v = static_cast<float>(static_cast<int>(Next(&seed) % 201) - 100) /
              100.0F;
        auto* history = Upload(hist);
        const Buffer qkvz(std::size_t{tokens} * m * sizeof(float));
        const Buffer convolved(std::size_t{tokens} * channels * sizeof(float));
        const double flops = 2.0 * tokens * m * hidden;
        for (const bool split : {true, false}) {
          // split: the production route's QKV and Z launches (z_stream),
          // here serialized on one stream; otherwise a single launch (the
          // earlier route bench's form).
          const char* kernel = split ? "ssm-in" : "ssm-in-1";
          Sweep(
              model, kernel, tokens, flops, reps, sweep::SsmVariantCount(),
              sweep::SsmVariant,
              [](int i) {
                const auto v = sweep::SsmVariant(i);
                return "bk" + std::to_string(v.bk) + "-rg" +
                       std::to_string(v.row_group);
              },
              [&](int i) {
                return sweep::SsmF16Variant(i, split, wf, x, conv_w, history,
                                            qkvz.as<float>(),
                                            convolved.as<float>(), tokens, m,
                                            hidden, channels, g_stream);
              },
              [&] {
                return q::DenseF16SsmGemm(
                    q::DenseWeights::kQ8_0, wq, x, conv_w, history,
                    qkvz.as<float>(), convolved.as<float>(), tokens, m, hidden,
                    channels, 4, g_stream, {}, split ? g_stream : nullptr,
                    split ? z_start : nullptr);
              },
              [&] {
                return q::DenseF16SsmGemm(
                    q::DenseWeights::kF16, wf, x, conv_w, history,
                    qkvz.as<float>(), convolved.as<float>(), tokens, m, hidden,
                    channels, 4, g_stream, {}, split ? g_stream : nullptr,
                    split ? z_start : nullptr);
              },
              {&qkvz, &convolved});
        }
        CheckHip(hipFree(wf), "hipFree");
        CheckHip(hipFree(wq), "hipFree");
        CheckHip(hipFree(conv_w), "hipFree");
        CheckHip(hipFree(history), "hipFree");
      }
      // Attention QKV [(2 heads + 4) x 256, hidden], head norms and RoPE.
      {
        const std::uint32_t heads = model.heads;
        const std::uint32_t m = (2 * heads + 4) * 256;
        auto* wf = Upload(Uniform(std::size_t{m} * hidden, 0.05F, 31U));
        auto* wq = Upload(Q8Weights(m, hidden, 33U));
        std::vector<float> g(256);
        std::uint32_t seed = 7U;
        for (auto& v : g)
          v = 0.5F + static_cast<float>(Next(&seed) % 1001) / 1000.0F;
        auto* q_gamma = Upload(g);
        for (auto& v : g)
          v = 0.5F + static_cast<float>(Next(&seed) % 1001) / 1000.0F;
        auto* k_gamma = Upload(g);
        auto* position = Upload(std::vector<std::uint32_t>{0U});
        const Buffer query(std::size_t{tokens} * heads * 256 * sizeof(float));
        const Buffer gate(std::size_t{tokens} * heads * 256 * sizeof(float));
        const Buffer keys(std::size_t{tokens} * 512 * sizeof(__half));
        const Buffer values(std::size_t{tokens} * 512 * sizeof(__half));
        const double flops = 2.0 * tokens * m * hidden;
        Sweep(
            model, "attn-qkv", tokens, flops, reps,
            sweep::AttentionVariantCount(), sweep::AttentionVariant,
            [](int i) {
              const auto v = sweep::AttentionVariant(i);
              return "bk" + std::to_string(v.bk) + "-rg" +
                     std::to_string(v.row_group);
            },
            [&](int i) {
              return sweep::AttentionF16Variant(
                  i, wf, x, q_gamma, k_gamma, query.as<float>(),
                  gate.as<float>(), keys.as<__half>(), values.as<__half>(),
                  tokens, position, 1.0e7F, 1.0e-6F, heads, hidden, g_stream);
            },
            [&] {
              return q::AttentionF16Gemm(
                  q::DenseWeights::kQ8_0, wq, x, q_gamma, k_gamma,
                  query.as<float>(), gate.as<float>(), keys.as<__half>(),
                  values.as<__half>(), tokens, position, 1.0e7F, 1.0e-6F,
                  heads, hidden, g_stream);
            },
            [&] {
              return q::AttentionF16Gemm(
                  q::DenseWeights::kF16, wf, x, q_gamma, k_gamma,
                  query.as<float>(), gate.as<float>(), keys.as<__half>(),
                  values.as<__half>(), tokens, position, 1.0e7F, 1.0e-6F,
                  heads, hidden, g_stream);
            },
            {&query, &gate, &keys, &values});
        CheckHip(hipFree(wf), "hipFree");
        CheckHip(hipFree(wq), "hipFree");
        CheckHip(hipFree(q_gamma), "hipFree");
        CheckHip(hipFree(k_gamma), "hipFree");
        CheckHip(hipFree(position), "hipFree");
      }
      CheckHip(hipFree(x), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
