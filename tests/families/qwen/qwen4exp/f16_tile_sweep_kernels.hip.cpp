// Scratch (not for upstream): instantiates DenseF16GEMMKernel's fused SSM
// input and attention QKV epilogues with F16 weights over alternative tile
// plans. The kernel template is defined only in kernels_gemm.hip.cpp, so this
// file compiles its own copy of that file (with the engine's flags, see
// CMakeLists.txt). The bench's objects then define every symbol of
// kernels_gemm's object, so the linker never pulls that member from the
// engine archive and nothing is defined twice; the bench's Q8_0 and
// production F16 calls run this copy, built the same way.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp"
#include "tests/families/qwen/qwen4exp/f16_tile_sweep.hpp"

namespace gufo::models::qwen4exp::rocm::f16_tile_sweep {
namespace {

// Attention: BK 1 or 2 (BK 4 needs 96 KB of LDS, over the 64 KB a block
// may hold); row groups dividing both 36 (Qwen4) and 52 (Flash-Next) row
// tiles. Today's kF16 plan: BK 2, row group 4 (Q8_0: BK 1, row group 4).
constexpr Variant kAttention[] = {
    {2, 4, true}, {1, 4, false}, {2, 2, false},
    {1, 2, false}, {2, 1, false}, {1, 1, false},
};

// SSM input: the convolution epilogue requires BK 2; row groups dividing
// 48/64 row tiles (one launch) and 32+16 / 40+24 (QKV + Z launches).
// Today's plan: row group 2 (the same for Q8_0).
constexpr Variant kSsm[] = {
    {2, 2, true}, {2, 1, false}, {2, 4, false}, {2, 8, false},
};

template<int kBK, int kRowGroup>
bool Attention(const void* weights, const __half* input, const float* q_gamma,
               const float* k_gamma, float* query, float* gate, __half* keys,
               __half* values, std::uint32_t n_tokens,
               const std::uint32_t* position, float theta, float eps,
               std::uint32_t heads, std::uint32_t hidden, hipStream_t stream) {
  const unsigned row_tiles = 2 * heads + 4;
  if (row_tiles % kRowGroup != 0 || hidden % 32 != 0 || n_tokens == 0)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma, query, gate,
                                         keys,    values,  position, theta,
                                         eps,     nullptr, YarnRope{}};
  LaunchDense<DenseKernel<true, 256, 128, kBK, 8, 1, kRowGroup, false, false,
                          true>>(
      dim3((n_tokens + 127) / 128, row_tiles), dim3(kThreads), stream, weights,
      input, nullptr, n_tokens, std::size_t{row_tiles} * 256, hidden, nullptr,
      nullptr, nullptr, nullptr, nullptr, output);
  return true;
}

template<int kRowGroup>
bool Ssm(bool split, const void* w, const __half* x, const float* conv_w,
         const float* history, float* qkvz, float* convolved,
         std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
         std::uint32_t channels, hipStream_t stream) {
  const unsigned token_tiles = (n_tokens + 127) / 128;
  const unsigned qkv_tiles = split ? channels / 256 : m / 256;
  const unsigned z_tiles = m / 256 - qkv_tiles;
  if (n_tokens == 0 || qkv_tiles % kRowGroup != 0 ||
      z_tiles % kRowGroup != 0)
    return false;
  LaunchDense<DenseKernel<true, 256, 128, 2, 8, 1, kRowGroup, false, true>>(
      dim3(token_tiles, qkv_tiles), dim3(kThreads), stream, w, x, qkvz,
      n_tokens, m, k, nullptr, nullptr, nullptr, conv_w, convolved,
      AttentionProjectionOutput{}, PassCheckpoints{}, 0, 0, channels);
  if (z_tiles != 0)
    LaunchDense<DenseKernel<true, 256, 128, 2, 8, 1, kRowGroup, false, true>>(
        dim3(token_tiles, z_tiles), dim3(kThreads), stream, w, x, qkvz,
        n_tokens, m, k, nullptr, nullptr, nullptr, conv_w, convolved,
        AttentionProjectionOutput{}, PassCheckpoints{}, 0, qkv_tiles,
        channels);
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

}  // namespace

int AttentionVariantCount() {
  return static_cast<int>(sizeof(kAttention) / sizeof(kAttention[0]));
}
Variant AttentionVariant(int index) { return kAttention[index]; }

bool AttentionF16Variant(int index, const void* weights, const __half* input,
                         const float* q_gamma, const float* k_gamma,
                         float* query, float* gate, __half* keys,
                         __half* values, std::uint32_t n_tokens,
                         const std::uint32_t* position, float theta, float eps,
                         std::uint32_t heads, std::uint32_t hidden,
                         hipStream_t stream) {
#define GUFO_SWEEP_ATTENTION(I, BK, RG)                                       \
  case I: {                                                                   \
    static_assert(kAttention[I].bk == BK && kAttention[I].row_group == RG);   \
    return Attention<BK, RG>(weights, input, q_gamma, k_gamma, query, gate,   \
                             keys, values, n_tokens, position, theta, eps,    \
                             heads, hidden, stream);                          \
  }
  switch (index) {
    GUFO_SWEEP_ATTENTION(0, 2, 4)
    GUFO_SWEEP_ATTENTION(1, 1, 4)
    GUFO_SWEEP_ATTENTION(2, 2, 2)
    GUFO_SWEEP_ATTENTION(3, 1, 2)
    GUFO_SWEEP_ATTENTION(4, 2, 1)
    GUFO_SWEEP_ATTENTION(5, 1, 1)
    default:
      return false;
  }
#undef GUFO_SWEEP_ATTENTION
}

int SsmVariantCount() {
  return static_cast<int>(sizeof(kSsm) / sizeof(kSsm[0]));
}
Variant SsmVariant(int index) { return kSsm[index]; }

bool SsmF16Variant(int index, bool split, const void* w, const __half* x,
                   const float* conv_w, const float* history, float* qkvz,
                   float* convolved, std::uint32_t n_tokens, std::uint32_t m,
                   std::uint32_t k, std::uint32_t channels,
                   hipStream_t stream) {
#define GUFO_SWEEP_SSM(I, RG)                                                 \
  case I: {                                                                   \
    static_assert(kSsm[I].bk == 2 && kSsm[I].row_group == RG);                \
    return Ssm<RG>(split, w, x, conv_w, history, qkvz, convolved, n_tokens,   \
                   m, k, channels, stream);                                   \
  }
  switch (index) {
    GUFO_SWEEP_SSM(0, 2)
    GUFO_SWEEP_SSM(1, 1)
    GUFO_SWEEP_SSM(2, 4)
    GUFO_SWEEP_SSM(3, 8)
    default:
      return false;
  }
#undef GUFO_SWEEP_SSM
}

}  // namespace gufo::models::qwen4exp::rocm::f16_tile_sweep
