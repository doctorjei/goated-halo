// Indexer block scoring over one prompt turn at a given depth, chunked as the
// executor does. Prints time per new token per layer; writes the masks to OUT
// so two modes (GUFO_SELECT_ROWS) can be compared byte for byte.
// Usage: qwen4exp_select_bench DEPTH NEW_TOKENS OUT
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: qwen4exp_select_bench DEPTH NEW OUT\n");
    return 1;
  }
  const std::uint32_t depth = std::strtoul(argv[1], nullptr, 10);
  const std::uint32_t n_new = std::strtoul(argv[2], nullptr, 10);
  const std::uint32_t ratio = 4, heads = 4, dim = 128, budget = 2048 / ratio;
  const std::uint32_t blocks = (depth + n_new + ratio - 1) / ratio;
  const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
  const std::uint32_t mask_words = max_blocks / 32;
  const std::size_t score_floats = std::max<std::size_t>(
      8U * max_blocks, std::min<std::size_t>(5U << 20, 512U * max_blocks));
  const auto chunk = static_cast<std::uint32_t>(
      std::min<std::size_t>(512, score_floats / max_blocks));
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::vector<float> qv(std::size_t{n_new} * heads * dim);
  for (auto& x : qv)
    x = nd(rng);
  std::vector<__half> kv(std::size_t{max_blocks} * dim);
  for (auto& x : kv)
    x = __float2half(nd(rng) * 0.5F);
  float* dq = nullptr;
  __half* dk = nullptr;
  float* ds = nullptr;
  std::uint32_t* dm = nullptr;
  std::uint32_t* dpos = nullptr;
  (void)hipMalloc(&dq, qv.size() * 4);
  (void)hipMalloc(&dk, kv.size() * 2);
  (void)hipMalloc(&ds, score_floats * 4);
  (void)hipMalloc(&dm, std::size_t{n_new} * mask_words * 4);
  (void)hipMalloc(&dpos, 4);
  (void)hipMemcpy(dq, qv.data(), qv.size() * 4, hipMemcpyHostToDevice);
  (void)hipMemcpy(dk, kv.data(), kv.size() * 2, hipMemcpyHostToDevice);
  (void)hipMemcpy(dpos, &depth, 4, hipMemcpyHostToDevice);
  (void)hipMemset(dm, 0, std::size_t{n_new} * mask_words * 4);
  auto turn = [&] {
    for (std::uint32_t t0 = 0; t0 < n_new; t0 += chunk) {
      const std::uint32_t n = std::min(chunk, n_new - t0);
      q::SelectBlocks(dq + std::size_t{t0} * heads * dim, dk,
                      dm + std::size_t{t0} * mask_words, ds, n, dpos, t0, heads,
                      dim, ratio, budget, mask_words, max_blocks, nullptr,
                      (depth + t0 + n) / ratio);
    }
  };
  turn();
  (void)hipDeviceSynchronize();
  hipEvent_t a, b;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  (void)hipEventRecord(a, nullptr);
  for (int i = 0; i < 3; ++i)
    turn();
  (void)hipEventRecord(b, nullptr);
  (void)hipEventSynchronize(b);
  float ms = 0;
  (void)hipEventElapsedTime(&ms, a, b);
  std::vector<std::uint32_t> m(std::size_t{n_new} * mask_words);
  (void)hipMemcpy(m.data(), dm, m.size() * 4, hipMemcpyDeviceToHost);
  FILE* f = std::fopen(argv[3], "wb");
  std::fwrite(m.data(), 4, m.size(), f);
  std::fclose(f);
  const char* mode = std::getenv("GUFO_SELECT_ROWS");
  std::printf(
      "rows=%s depth %u new %u chunk %u: %.2f ms per turn per layer "
      "(%.2f us per new token per layer)\n",
      mode ? mode : "16", depth, n_new, chunk, ms / 3, ms / 3 * 1000 / n_new);
  return hipGetLastError() == hipSuccess ? 0 : 2;
}
