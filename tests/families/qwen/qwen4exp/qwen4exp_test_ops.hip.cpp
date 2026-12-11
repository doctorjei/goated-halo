#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/hip_common/rope.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kv_q8.hip.hpp"
#include "src/families/qwen/qwen4exp_kernels/qwen4exp_default_ops.hip.hpp"

namespace gufo::models::qwen4exp::rocm::testing {
namespace {

__global__ void RopeSinCosCompareKernel(const float* values,
                                        std::uint8_t* differs,
                                        std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float sine = 0.0F, cosine = 0.0F, s = 0.0F, c = 0.0F;
  sincosf(values[i], &sine, &cosine);
  qwen::vision::RopeSinCos(values[i], &s, &c);
  differs[i] = __builtin_bit_cast(std::uint32_t, sine) !=
                   __builtin_bit_cast(std::uint32_t, s) ||
               __builtin_bit_cast(std::uint32_t, cosine) !=
                   __builtin_bit_cast(std::uint32_t, c);
}

// One thread per block, as plain as possible: the writers' wave reductions
// of amax are exact, so only the shared arithmetic is under test.
__global__ void KvQ8QuantizeKernel(const float* values, std::int8_t* codes,
                                   std::uint16_t* scales, std::size_t blocks) {
  const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks)
    return;
  const float* x = values + b * kKvQ8Block;
  float amax = 0.0F;
  for (int i = 0; i < kKvQ8Block; ++i)
    amax = fmaxf(amax, fabsf(x[i]));
  const float d = KvQ8Scale(amax);
  const float inverse = KvQ8InverseScale(d);
  for (int i = 0; i < kKvQ8Block; ++i)
    codes[b * kKvQ8Block + i] = KvQ8Code(x[i], inverse);
  scales[b] = __builtin_bit_cast(std::uint16_t, KvQ8StoredScale(d));
}

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

}  // namespace

const Qwen4expOps& OpsForHidden(std::uint32_t hidden) {
  static constexpr Qwen4expOps kFlashNext = DefaultOps<kFlashNextGeometry>();
  static constexpr Qwen4expOps kQwen4 = DefaultOps<kQwen4_35B_A3BGeometry>();
  if (hidden == kFlashNextGeometry.hidden)
    return kFlashNext;
  if (hidden == kQwen4_35B_A3BGeometry.hidden)
    return kQwen4;
  throw std::invalid_argument("no known qwen4exp geometry is this wide");
}

std::size_t RopeSinCosMismatches(const float* values, std::size_t count) {
  if (count == 0)
    return 0;
  float* device_values = nullptr;
  std::uint8_t* device_differs = nullptr;
  Check(hipMalloc(&device_values, count * sizeof(float)));
  Check(hipMalloc(&device_differs, count));
  Check(hipMemcpy(device_values, values, count * sizeof(float),
                  hipMemcpyHostToDevice));
  RopeSinCosCompareKernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(
      device_values, device_differs, count);
  Check(hipGetLastError());
  std::vector<std::uint8_t> differs(count);
  Check(
      hipMemcpy(differs.data(), device_differs, count, hipMemcpyDeviceToHost));
  Check(hipFree(device_values));
  Check(hipFree(device_differs));
  std::size_t mismatches = 0;
  for (const std::uint8_t value : differs)
    mismatches += value;
  return mismatches;
}

void KvQ8Quantize(const float* values, std::size_t blocks, std::int8_t* codes,
                  std::uint16_t* scales) {
  if (blocks == 0)
    return;
  const std::size_t count = blocks * kKvQ8Block;
  float* device_values = nullptr;
  std::int8_t* device_codes = nullptr;
  std::uint16_t* device_scales = nullptr;
  Check(hipMalloc(&device_values, count * sizeof(float)));
  Check(hipMalloc(&device_codes, count));
  Check(hipMalloc(&device_scales, blocks * sizeof(std::uint16_t)));
  Check(hipMemcpy(device_values, values, count * sizeof(float),
                  hipMemcpyHostToDevice));
  KvQ8QuantizeKernel<<<static_cast<unsigned>((blocks + 63) / 64), 64>>>(
      device_values, device_codes, device_scales, blocks);
  Check(hipGetLastError());
  Check(hipMemcpy(codes, device_codes, count, hipMemcpyDeviceToHost));
  Check(hipMemcpy(scales, device_scales, blocks * sizeof(std::uint16_t),
                  hipMemcpyDeviceToHost));
  Check(hipFree(device_values));
  Check(hipFree(device_codes));
  Check(hipFree(device_scales));
}

}  // namespace gufo::models::qwen4exp::rocm::testing
