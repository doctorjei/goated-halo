// Scratch benchmark (not for upstream): Qwen4-35B-A3B hyper-connection mixers
// at decode widths (1, 2, 4, 8 token rows), stock Q8_0 route against Q6G64
// projections read in place.
//
// Stock Q4_K_M: hc_*_up is BF16 and re-encoded to Q8_0 at upload,
// hc_*_down_inject is Q8_0 (down rows uploaded as is, inject rows expanded to
// F32). At decode the executor then runs, per mixer:
//   fused  - HcMixQ8Fused, one launch (combine + Q8_0 down + SiLU + Q8_0 up +
//            epilogue): every FFN mixer and every attention mixer whose
//            previous combine normed for it;
//   five   - HcCombineQ8_1, Q8_0 down (dense_vec_preq), SiluScaleQ8_1, Q8_0
//            up (dense_vec_preq), HcMixEpilogue: attention mixers after a pass
//            start or before the PLE layer;
//   head   - RmsNormRows, quantize_q8_1, Q8_0 down, SiluScaleQ8_1, Q8_0 up,
//            HcMixEpilogue without inject: output_hc.
// With Q6G64 down and up the fused launch is refused (FusedMixer wants Q8_0),
// so every mixer takes the separate kernels with Q6g64Dense for both
// projections and F32 SiluScale between them.
//
// Weights rotate through `copies` sets so each launch reads them from DRAM
// (Q8_0: ~4.5 MB a set, Q6G64: ~3.4 MB a set, well past the 32 MiB MALL).
// Each measurement is a captured graph of `launches` consecutive launches,
// replayed `replays` times; the median replay over seven alternating rounds
// is reported per launch.
//
// q6g64_mixer_bench [launches] [copies] [replays] [layers] [unfused_attn]
//   defaults: 80 16 21 40 2 (layer 0 and the PLE layer's attention mixers
//   run unfused when the PLE layer is layer 1)
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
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
#include "src/families/qwen/qwen4exp_engine/rocm/q6g64_dense.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

// Qwen4-35B-A3B geometry (kQwen4_35B_A3BGeometry).
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kRank = 256;
constexpr std::uint32_t kDim = kHidden * kStreams;  // 8192
constexpr std::uint32_t kMaxTokens = 8;
constexpr float kEps = 1e-6F;
constexpr float kScale = 1.0F / kStreams;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

void CheckRc(int rc, const char* operation) {
  if (rc != 0)
    throw std::runtime_error(std::string(operation) + " refused");
}

void CheckOk(bool ok, const char* operation) {
  if (!ok)
    throw std::runtime_error(std::string(operation) + " refused");
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

void* Device(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes + 256), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes + 256), "hipMemset");
  return p;
}

void* Upload(const std::vector<std::uint8_t>& host) {
  void* p = Device(host.size());
  CheckHip(hipMemcpy(p, host.data(), host.size(), hipMemcpyHostToDevice),
           "weights");
  return p;
}

std::uint16_t HalfBits(float v) {
  const __half h = __float2half_rn(v);
  std::uint16_t b = 0;
  std::memcpy(&b, &h, 2);
  return b;
}

// Q8_0 [rows][cols]: 34-byte blocks (f16 scale, 32 int8 codes).
std::size_t Q8Bytes(std::uint32_t rows, std::uint32_t cols) {
  return std::size_t{rows} * cols / 32 * 34;
}

void* Q8Weights(std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
  const std::size_t blocks = std::size_t{rows} * cols / 32;
  std::vector<std::uint8_t> host(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint16_t d =
        HalfBits(static_cast<float>(1 + Next(&seed) % 13) / 2048.0F);
    std::memcpy(host.data() + b * 34, &d, sizeof(d));
    for (std::size_t j = 0; j < 32; ++j)
      host[b * 34 + 2 + j] =
          static_cast<std::uint8_t>(static_cast<int>(Next(&seed) % 255) - 127);
  }
  return Upload(host);
}

// Q6G64 [rows][cols] (src/runtime/quant/q6g64_store.hpp): a row is cols/2
// low-nibble bytes, cols/4 high-pair bytes, cols/64 (f16 scale, f16 bias)
// records, padded to 16 bytes. Random codes with plausible records.
std::size_t Q6RowBytes(std::uint32_t cols) {
  return (std::size_t{13} * cols / 16 + 15) / 16 * 16;
}

std::size_t Q6Bytes(std::uint32_t rows, std::uint32_t cols) {
  return std::size_t{rows} * Q6RowBytes(cols);
}

void* Q6Weights(std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
  const std::size_t row_bytes = Q6RowBytes(cols);
  std::vector<std::uint8_t> host(row_bytes * rows, 0);
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::uint8_t* p = host.data() + r * row_bytes;
    for (std::uint32_t i = 0; i < 3 * cols / 4; ++i)
      p[i] = static_cast<std::uint8_t>(Next(&seed));
    for (std::uint32_t g = 0; g < cols / 64; ++g) {
      const float scale =
          0.0005F + 0.0015F * static_cast<float>(Next(&seed) % 1024) / 1024.0F;
      const float bias =
          -0.04F * static_cast<float>(Next(&seed) % 1024) / 1024.0F;
      const std::uint16_t rec[2] = {HalfBits(scale), HalfBits(bias)};
      std::memcpy(p + 3 * cols / 4 + 4 * g, rec, 4);
    }
  }
  return Upload(host);
}

float* Values(std::size_t count, std::uint32_t seed, float scale,
              float offset = 0.0F) {
  std::vector<float> host(count);
  for (float& v : host)
    v = offset +
        scale *
            static_cast<float>(static_cast<int>(Next(&seed) & 0xFFFF) - 32768) /
            32768.0F;
  auto* p = static_cast<float*>(Device(count * sizeof(float)));
  CheckHip(
      hipMemcpy(p, host.data(), count * sizeof(float), hipMemcpyHostToDevice),
      "values");
  return p;
}

double MedianMicros(hipGraphExec_t exec, hipStream_t stream, int replays,
                    int launches) {
  hipEvent_t start, stop;
  CheckHip(hipEventCreate(&start), "event");
  CheckHip(hipEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i)
    CheckHip(hipGraphLaunch(exec, stream), "warm replay");
  std::vector<double> times;
  for (int i = 0; i < replays; ++i) {
    CheckHip(hipEventRecord(start, stream), "record");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipEventRecord(stop, stream), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
    times.push_back(1000.0 * ms / launches);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

hipGraphExec_t Capture(hipStream_t stream, const std::function<void()>& body) {
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  body();
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  (void)hipGraphDestroy(graph);
  return exec;
}

struct Case {
  const char* name;
  std::size_t weight_bytes;  ///< projection weight bytes read per launch
  std::function<void(int copy, std::uint32_t n)> launch;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const int launches = argc > 1 ? std::atoi(argv[1]) : 80;
    const int copies = argc > 2 ? std::atoi(argv[2]) : 64;
    const int replays = argc > 3 ? std::atoi(argv[3]) : 21;
    const int layers = argc > 4 ? std::atoi(argv[4]) : 40;
    const int unfused = argc > 5 ? std::atoi(argv[5]) : 2;
    if (launches < 1 || copies < 1 || replays < 1 || layers < 1 ||
        unfused < 0 || unfused > layers)
      throw std::runtime_error("bad arguments");
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");

    // down: [rank][dim] (cols = 8192, rows = 256); up: [dim][rank]
    // (cols = 256, rows = 8192).
    std::vector<void*> down8(copies), up8(copies), down6(copies), up6(copies);
    for (int i = 0; i < copies; ++i) {
      down8[i] = Q8Weights(kRank, kDim, 0x1000U + i);
      up8[i] = Q8Weights(kDim, kRank, 0x2000U + i);
      down6[i] = Q6Weights(kRank, kDim, 0x3000U + i);
      up6[i] = Q6Weights(kDim, kRank, 0x4000U + i);
    }
    const std::size_t down8_bytes = Q8Bytes(kRank, kDim);
    const std::size_t up8_bytes = Q8Bytes(kDim, kRank);
    const std::size_t down6_bytes = Q6Bytes(kRank, kDim);
    const std::size_t up6_bytes = Q6Bytes(kDim, kRank);

    const std::uint32_t parts = q::HcInjectParts(kHidden);
    const auto lo_cols =
        static_cast<std::uint32_t>(qwen4exp_mmq_q8_1_bytes(1, kRank) / 36 * 32);
    float* res = Values(std::size_t{kMaxTokens} * kDim, 1, 1.0F);
    float* block_out = Values(std::size_t{kMaxTokens} * kHidden, 2, 0.01F);
    float* inject = Values(std::size_t{kMaxTokens} * kStreams * parts, 3, 0.0F);
    float* gamma = Values(kDim, 4, 0.25F, 1.0F);
    float* inject_w = Values(std::size_t{kStreams} * kDim, 5, 0.02F);
    float* xn = Values(std::size_t{kMaxTokens} * kDim, 6, 1.0F);
    void* xn_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kDim));
    CheckRc(qwen4exp_mmq_quantize_q8_1(xn, xn_q8, kMaxTokens, kDim, stream),
            "quantize xn");
    float* lo = Values(std::size_t{kMaxTokens} * kRank, 7, 1.0F);
    void* lo_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kRank));
    CheckOk(q::SiluScaleQ8_1(lo, kScale, kMaxTokens, kRank, lo_cols, lo_q8,
                             stream),
            "SiluScaleQ8_1");
    auto* gate = static_cast<float*>(Device(sizeof(float) * kMaxTokens * kDim));
    auto* mixed =
        static_cast<float*>(Device(sizeof(float) * kMaxTokens * kHidden));
    void* mixed_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kHidden));
    const q::Qwen4expOps& ops = q::testing::OpsForHidden(kHidden);
    void* state = Device(ops.hc_mix_q8_fused_state_bytes());
    CheckHip(hipStreamSynchronize(stream), "setup");

    const auto q6 = [&](const void* w, const float* x, float* out, int rows,
                        int cols, std::uint32_t n) {
      const q::Q6g64Args a{static_cast<const std::uint8_t*>(w),
                           x,
                           out,
                           rows,
                           cols,
                           static_cast<int>(n),
                           cols,
                           rows};
      CheckOk(q::Q6g64Dense(a, stream), "Q6g64Dense");
    };

    // Projections alone. Inputs are prepared once (the stock route's
    // producers write the Q8_1 rows; the Q6G64 kernel reads F32).
    const std::vector<Case> projections = {
        {"down Q8_0 vec_preq", down8_bytes,
         [&](int c, std::uint32_t n) {
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(down8[c], nullptr, xn_q8,
                                                    lo, kRank,
                                                    static_cast<int>(n), kDim,
                                                    stream),
                   "Q8_0 down");
         }},
        {"down Q6G64 Q6g64Dense", down6_bytes,
         [&](int c, std::uint32_t n) {
           q6(down6[c], xn, lo, kRank, kDim, n);
         }},
        {"up Q8_0 vec_preq", up8_bytes,
         [&](int c, std::uint32_t n) {
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(up8[c], nullptr, lo_q8,
                                                    gate, kDim,
                                                    static_cast<int>(n), kRank,
                                                    stream),
                   "Q8_0 up");
         }},
        {"up Q6G64 Q6g64Dense", up6_bytes,
         [&](int c, std::uint32_t n) { q6(up6[c], lo, gate, kDim, kRank, n); }},
        // Decode may prefetch the next mixer's down projection into cache:
        // the same matrix every launch.
        {"down Q8_0 warm (prefetched)", down8_bytes,
         [&](int, std::uint32_t n) {
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(down8[0], nullptr, xn_q8,
                                                    lo, kRank,
                                                    static_cast<int>(n), kDim,
                                                    stream),
                   "Q8_0 down");
         }},
        {"down Q6G64 warm (prefetched)", down6_bytes,
         [&](int, std::uint32_t n) { q6(down6[0], xn, lo, kRank, kDim, n); }},
    };

    // Whole mixers as the executor runs them at decode.
    const std::vector<Case> mixers = {
        {"stock fused HcMixQ8Fused", down8_bytes + up8_bytes,
         [&](int c, std::uint32_t n) {
           const q::HcFusedMix mix{down8[c],  up8[c],   res,      block_out,
                                   inject,    parts,    gamma,    xn,
                                   xn_q8,     lo,       lo_q8,    lo_cols,
                                   inject_w,  mixed,    mixed_q8, inject,
                                   kHidden,   kStreams, kRank,    kEps,
                                   kScale};
           CheckOk(ops.hc_mix_q8_fused(state, mix, n, stream), "fused mixer");
         }},
        {"stock five-launch Q8_0", down8_bytes + up8_bytes,
         [&](int c, std::uint32_t n) {
           CheckOk(q::HcCombineQ8_1(res, block_out, inject, parts, gamma, xn,
                                    xn_q8, n, kHidden, kStreams, kEps, stream),
                   "HcCombineQ8_1");
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(down8[c], nullptr, xn_q8,
                                                    lo, kRank,
                                                    static_cast<int>(n), kDim,
                                                    stream),
                   "Q8_0 down");
           CheckOk(
               q::SiluScaleQ8_1(lo, kScale, n, kRank, lo_cols, lo_q8, stream),
               "SiluScaleQ8_1");
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(up8[c], nullptr, lo_q8,
                                                    gate, kDim,
                                                    static_cast<int>(n), kRank,
                                                    stream),
                   "Q8_0 up");
           q::HcMixEpilogue(xn, gate, inject_w, mixed, inject, n, kHidden,
                            kStreams, stream, mixed_q8);
         }},
        {"Q6G64 five-launch", down6_bytes + up6_bytes,
         [&](int c, std::uint32_t n) {
           CheckOk(q::HcCombineQ8_1(res, block_out, inject, parts, gamma, xn,
                                    xn_q8, n, kHidden, kStreams, kEps, stream),
                   "HcCombineQ8_1");
           q6(down6[c], xn, lo, kRank, kDim, n);
           q::SiluScale(lo, kScale, std::size_t{n} * kRank, stream);
           q6(up6[c], lo, gate, kDim, kRank, n);
           q::HcMixEpilogue(xn, gate, inject_w, mixed, inject, n, kHidden,
                            kStreams, stream, mixed_q8);
         }},
        {"stock head (output_hc)", down8_bytes + up8_bytes,
         [&](int c, std::uint32_t n) {
           q::RmsNormRows(res, gamma, xn, n, kDim, kStreams, kEps, stream);
           CheckRc(qwen4exp_mmq_quantize_q8_1(xn, xn_q8, static_cast<int>(n),
                                              kDim, stream),
                   "quantize");
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(down8[c], nullptr, xn_q8,
                                                    lo, kRank,
                                                    static_cast<int>(n), kDim,
                                                    stream),
                   "Q8_0 down");
           CheckOk(
               q::SiluScaleQ8_1(lo, kScale, n, kRank, lo_cols, lo_q8, stream),
               "SiluScaleQ8_1");
           CheckRc(qwen4exp_mmq_q8_0_dense_vec_preq(up8[c], nullptr, lo_q8,
                                                    gate, kDim,
                                                    static_cast<int>(n), kRank,
                                                    stream),
                   "Q8_0 up");
           q::HcMixEpilogue(xn, gate, nullptr, mixed, nullptr, n, kHidden,
                            kStreams, stream, mixed_q8);
         }},
        {"Q6G64 head (output_hc)", down6_bytes + up6_bytes,
         [&](int c, std::uint32_t n) {
           q::RmsNormRows(res, gamma, xn, n, kDim, kStreams, kEps, stream);
           q6(down6[c], xn, lo, kRank, kDim, n);
           q::SiluScale(lo, kScale, std::size_t{n} * kRank, stream);
           q6(up6[c], lo, gate, kDim, kRank, n);
           q::HcMixEpilogue(xn, gate, nullptr, mixed, nullptr, n, kHidden,
                            kStreams, stream, mixed_q8);
         }},
    };

    const auto measure = [&](const std::vector<Case>& cases, std::uint32_t n) {
      std::vector<hipGraphExec_t> execs;
      for (const Case& k : cases) {
        execs.push_back(Capture(stream, [&] {
          for (int m = 0; m < launches; ++m)
            k.launch(m % copies, n);
        }));
      }
      // Alternating rounds share whatever else loads the memory system.
      std::vector<std::vector<double>> rounds(cases.size());
      for (int round = 0; round < 7; ++round)
        for (std::size_t i = 0; i < cases.size(); ++i)
          rounds[i].push_back(MedianMicros(execs[i], stream, replays, launches));
      std::vector<double> us;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        std::sort(rounds[i].begin(), rounds[i].end());
        us.push_back(rounds[i][rounds[i].size() / 2]);
        (void)hipGraphExecDestroy(execs[i]);
      }
      return us;
    };

    std::printf(
        "Qwen4-35B-A3B HC mixers: hidden %u, streams %u, rank %u; down "
        "%ux%u, up %ux%u (rows x cols)\n",
        kHidden, kStreams, kRank, kRank, kDim, kDim, kRank);
    std::printf(
        "weight bytes per launch: down Q8_0 %zu, Q6G64 %zu; up Q8_0 %zu, "
        "Q6G64 %zu\n",
        down8_bytes, down6_bytes, up8_bytes, up6_bytes);
    std::printf("launches/graph %d, copies %d, replays %d, layers %d, "
                "unfused attention mixers %d\n\n",
                launches, copies, replays, layers, unfused);

    const int mixers_per_step = 2 * layers;  // hc_attn + hc_ffn per layer
    const int fused_per_step = mixers_per_step - unfused;
    std::vector<std::string> summary;
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
      const auto p = measure(projections, n);
      const auto m = measure(mixers, n);
      std::printf("== %u token row%s\n", n, n == 1 ? "" : "s");
      std::printf("%-28s %10s %12s %8s\n", "kernel / sequence", "us/launch",
                  "weight_KiB", "GB/s");
      for (std::size_t i = 0; i < projections.size(); ++i)
        std::printf("%-28s %10.2f %12.1f %8.1f\n", projections[i].name, p[i],
                    projections[i].weight_bytes / 1024.0,
                    projections[i].weight_bytes / (p[i] * 1e3));
      for (std::size_t i = 0; i < mixers.size(); ++i)
        std::printf("%-28s %10.2f %12.1f %8.1f\n", mixers[i].name, m[i],
                    mixers[i].weight_bytes / 1024.0,
                    mixers[i].weight_bytes / (m[i] * 1e3));
      // Per decode step: trunk mixers plus the output_hc head (MTP block
      // excluded). Stock: fused except the unfused attention mixers.
      const double stock_us =
          fused_per_step * m[0] + unfused * m[1] + m[3];
      const double q6_us = mixers_per_step * m[2] + m[4];
      const double proj8_us = (mixers_per_step + 1) * (p[0] + p[2]);
      const double proj6_us = (mixers_per_step + 1) * (p[1] + p[3]);
      char line[512];
      std::snprintf(
          line, sizeof(line),
          "%6u  %10.4f %10.4f %+8.4f %9.4f   %10.4f %10.4f %+8.4f", n,
          stock_us / 1e3, q6_us / 1e3, (q6_us - stock_us) / 1e3,
          (q6_us - stock_us) / 1e3 / n, proj8_us / 1e3, proj6_us / 1e3,
          (proj6_us - proj8_us) / 1e3);
      summary.emplace_back(line);
      std::printf("\n");
    }
    std::printf(
        "== per decode step, all %d trunk mixers + output_hc head (ms)\n"
        "   stock = %d fused + %d five-launch + head; Q6G64 = %d five-launch "
        "+ head\n"
        "   proj = down + up projections alone, x%d\n",
        mixers_per_step, fused_per_step, unfused, mixers_per_step,
        mixers_per_step + 1);
    std::printf("%6s  %10s %10s %8s %9s   %10s %10s %8s\n", "tokens",
                "stock_ms", "q6g64_ms", "delta", "delta/tok", "proj_q8_ms",
                "proj_q6_ms", "delta");
    for (const std::string& s : summary)
      std::printf("%s\n", s.c_str());
    std::printf(
        "   q6g64_ms is a LOWER BOUND on the Q6G64 cost: it leaves out the MoE "
        "epilogue\n   launch per layer and the next-weight prefetch that only "
        "the fused Q8_0 mixer does.\n");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
