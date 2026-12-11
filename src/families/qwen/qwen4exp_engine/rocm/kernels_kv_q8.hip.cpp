// Re-rotation of q8_0 key rows (RerotateKeysQ8): dynamic YaRN and native
// captures change the rotary frequencies of keys already in the cache.
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kv_q8.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

// RerotateKeysKernel over q8_0 rows: dequantize, rotate in f32, requantize
// the rotated blocks; the blocks past `rotary` keep their codes and scales.
// A null destination plane is not written (a copy may want one plane).
// half (rotary / 2) is a multiple of 32, so each wave holds whole blocks.
template<bool kFrom, bool kTo>
__global__ void RerotateKeysQ8Kernel(
    const std::int8_t* source, const __half* source_scales,
    std::int8_t* destination, __half* destination_scales,
    std::uint32_t first_row, std::uint32_t row_width, std::uint32_t head_dim,
    std::uint32_t rotary, std::uint32_t pos_stride, float theta,
    const qwen::vision::DeviceRope* rope, [[maybe_unused]] YarnRope from,
    [[maybe_unused]] YarnRope to) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, p = threadIdx.x;
  const std::uint32_t half = rotary / 2;
  const float base =
      powf(theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary));
  const float position =
      qwen::vision::RopePosition(rope, (first_row + r) * pos_stride, p);
  float fa = base, fb = base;
  if constexpr (kFrom)
    fa = YarnFrequency(base, p, from);
  if constexpr (kTo)
    fb = YarnFrequency(base, p, to);
  float sa = 0.0f, ca = 0.0f, sb = 0.0f, cb = 0.0f;
  qwen::vision::RopeSinCos(position * fa, &sa, &ca);
  qwen::vision::RopeSinCos(position * fb, &sb, &cb);
  if constexpr (kFrom)
    YarnScale(sa, ca, from);
  if constexpr (kTo)
    YarnScale(sb, cb, to);
  const std::size_t offset = static_cast<std::size_t>(r) * row_width +
                             static_cast<std::size_t>(h) * head_dim;
  const float lo =
      KvQ8Value(source[offset + p], source_scales[(offset + p) / kKvQ8Block]);
  const float hi = KvQ8Value(source[offset + p + half],
                             source_scales[(offset + p + half) / kKvQ8Block]);
  const float norm = ca * ca + sa * sa;
  const float a = (lo * ca + hi * sa) / norm;
  const float b = (hi * ca - lo * sa) / norm;
  const float values[2] = {__fmaf_rn(a, cb, -__fmul_rn(b, sb)),
                           __fmaf_rn(a, sb, __fmul_rn(b, cb))};
#pragma unroll
  for (std::uint32_t k = 0; k < 2; ++k)
    KvQ8StoreBlock(values[k], destination, destination_scales,
                   offset + p + k * half);
  if (destination != nullptr && destination != source)
    for (std::uint32_t i = rotary + p; i < head_dim; i += half)
      destination[offset + i] = source[offset + i];
  if (destination_scales != nullptr && destination_scales != source_scales)
    for (std::uint32_t i = rotary / kKvQ8Block + p; i < head_dim / kKvQ8Block;
         i += half)
      destination_scales[offset / kKvQ8Block + i] =
          source_scales[offset / kKvQ8Block + i];
}

}  // namespace

bool RerotateKeysQ8(const std::int8_t* source, const __half* source_scales,
                    std::int8_t* destination, __half* destination_scales,
                    std::uint32_t first_row, std::uint32_t n_rows,
                    std::uint32_t heads, std::uint32_t head_dim,
                    std::uint32_t rotary, std::uint32_t pos_stride, float theta,
                    const qwen::vision::DeviceRope* rope, const YarnRope& from,
                    const YarnRope& to, hipStream_t stream) {
  if (rotary == 0 || rotary % (2 * kKvQ8Block) != 0 || rotary > head_dim ||
      head_dim % kKvQ8Block != 0)
    return false;
  if (n_rows == 0 || heads == 0)
    return true;
  const dim3 grid(n_rows, heads), block(rotary / 2);
  const std::uint32_t width = heads * head_dim;
  const auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, grid, block, 0, stream, source, source_scales,
                       destination, destination_scales, first_row, width,
                       head_dim, rotary, pos_stride, theta, rope, from, to);
  };
  if (from.enabled != 0 && to.enabled != 0)
    launch(RerotateKeysQ8Kernel<true, true>);
  else if (from.enabled != 0)
    launch(RerotateKeysQ8Kernel<true, false>);
  else if (to.enabled != 0)
    launch(RerotateKeysQ8Kernel<false, true>);
  else
    launch(RerotateKeysQ8Kernel<false, false>);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
