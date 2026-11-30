// ht dense decode microbenchmark (manual; needs a GPU): time per launch at 1
// and 8 tokens for the v2 decode shapes, with random ht payloads, for a list
// of split plans (ht_dense_set_min_blocks). Distinct weight copies per call
// so the weights come from memory as in a forward. GUFO_HT_TREE=1 in the
// environment selects the tree reduction of the 8 waves (experiment).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "src/core/quant/ht_dense.hpp"

#define HIP_OK(x)                                                                          \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      std::printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);           \
      std::exit(2);                                                                        \
    }                                                                                      \
  } while (0)

struct Shape {
  const char* name;
  int rows, cols, copies;
};

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  const Shape shapes[] = {{"shexp down", 2560, 640, 48},   {"out proj", 2560, 6144, 48},
                          {"indexer", 640, 2560, 12},      {"lin qkv", 10240, 2560, 8},
                          {"attn q+gate", 12288, 2560, 6}, {"head", 248320, 2560, 1}};
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (const Shape& s : shapes) {
    const std::size_t bytes = static_cast<std::size_t>(s.rows) * s.cols / 2;
    std::vector<unsigned char> h(bytes);
    for (auto& b : h) b = static_cast<unsigned char>(byte(rng));
    std::vector<unsigned char*> codes(s.copies);
    for (auto& c : codes) {
      HIP_OK(hipMalloc(&c, bytes));
      HIP_OK(hipMemcpy(c, h.data(), bytes, hipMemcpyHostToDevice));
    }
    std::vector<float> su(s.cols), sv(s.rows), x(8 * s.cols);
    for (auto& v : su) v = nd(rng) > 0 ? 1.0f : -1.0f;
    for (auto& v : sv) v = 0.01f * (nd(rng) > 0 ? 1.0f : -1.0f);
    for (auto& v : x) v = nd(rng);
    float *dsu, *dsv, *dx, *dout, *dpart;
    unsigned* dcnt;
    HIP_OK(hipMalloc(&dsu, s.cols * 4));
    HIP_OK(hipMalloc(&dsv, s.rows * 4));
    HIP_OK(hipMalloc(&dx, 8 * s.cols * 4));
    HIP_OK(hipMalloc(&dout, static_cast<std::size_t>(8) * s.rows * 4));
    // Scratch for the largest split any tried plan uses (ht_dense_partial_floats per plan).
    std::size_t part_max = 1;
    for (int mb : {7, 0, 1, 2, 3, 5, 10, 20}) {
      ht_dense_set_min_blocks(mb);
      part_max = std::max(part_max, ht_dense_partial_floats(s.rows, s.cols));
    }
    HIP_OK(hipMalloc(&dpart, part_max * 4));
    HIP_OK(hipMalloc(&dcnt, (s.rows / 128) * 4));
    HIP_OK(hipMemset(dcnt, 0, (s.rows / 128) * 4));
    HIP_OK(hipMemcpy(dsu, su.data(), s.cols * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsv, sv.data(), s.rows * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dx, x.data(), 8 * s.cols * 4, hipMemcpyHostToDevice));
    for (int mb : {7, 0, 1, 2, 3, 5, 10, 20}) {
      ht_dense_set_min_blocks(mb);
      const int splits = ht_dense_splits(s.rows, s.cols);
      std::printf("SHAPE %-12s %6dx%-5d min_blocks %2d splits %2d (workgroups %d):", s.name, s.rows, s.cols, mb,
                  splits, s.rows / 128 * splits);
      for (int n : {1, 8}) {
        HtDenseArgs a{codes[0], dsu, dsv, dx, dout, dpart, dcnt, s.rows, s.cols, n, s.cols, s.rows};
        const auto run = [&](int i) {
          a.codes = codes[i % s.copies];
          if (!ht_dense_gemv(&a, nullptr)) {
            std::printf(" refused");
            std::exit(3);
          }
        };
        for (int i = 0; i < s.copies; ++i) run(i);
        hipEvent_t e0, e1;
        HIP_OK(hipEventCreate(&e0));
        HIP_OK(hipEventCreate(&e1));
        const int reps = std::max(48, s.copies * 4);
        HIP_OK(hipEventRecord(e0, nullptr));
        for (int i = 0; i < reps; ++i) run(i);
        HIP_OK(hipEventRecord(e1, nullptr));
        HIP_OK(hipEventSynchronize(e1));
        float ms = 0;
        HIP_OK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("  n=%d %7.1f us", n, 1000.0f * ms / reps);
      }
      std::printf("\n");
    }
    for (auto c : codes) HIP_OK(hipFree(c));
    HIP_OK(hipFree(dsu)); HIP_OK(hipFree(dsv)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dout));
    HIP_OK(hipFree(dpart)); HIP_OK(hipFree(dcnt));
  }
  return 0;
}
