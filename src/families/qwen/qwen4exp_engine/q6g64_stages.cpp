#include "src/families/qwen/qwen4exp_engine/q6g64_stages.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <string>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/q6g64_dense.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

namespace rocm = ::gufo::models::qwen4exp::rocm;

std::size_t Align(std::size_t bytes) {
  return (bytes + 255) / 256 * 256;
}

}  // namespace

Tensor UploadQ6g64Dense(const TensorRef& t, UploadContext& upload) {
  const std::size_t bytes = t.SizeBytes();
  void* data = nullptr;
  if (bytes == 0 || !upload.Allocate(&data, bytes)) {
    upload.Fail("Q6G64 allocation failed");
    return {};
  }
  if (upload.Measuring())
    return {};
  if (!upload.CopyFromRegion(t.shard, t.file_offset, bytes, data) ||
      !upload.Finish()) {
    upload.Fail("Q6G64 upload failed for " + std::string(t.name));
    return {};
  }
  return Tensor(data, t.type, static_cast<std::uint32_t>(t.cols),
                static_cast<std::uint32_t>(t.rows), 1, t.format_state);
}

std::size_t Q6g64Projections::ScratchBytes(std::size_t mixer_elems,
                                           std::size_t max_cols,
                                           std::uint32_t max_batch) {
  w16_elems_ = mixer_elems;
  x16_elems_ = mixer_elems == 0 ? 0 : std::size_t{max_batch} * max_cols;
  return mixer_elems == 0 ? 0 : Align(w16_elems_ * 2) + Align(x16_elems_ * 2);
}

void Q6g64Projections::Attach(void* scratch) noexcept {
  auto* p = static_cast<std::uint8_t*>(scratch);
  w16_ = p;
  x16_ = p + Align(w16_elems_ * 2);
}

bool Q6g64Projections::Run(const StageContext& ctx, const LinearJob& job,
                           const LinearInput& in) const {
  const Tensor& w = job.w;
  const std::uint32_t cols = w.cols();
  const auto fail = [&](const char* why) {
    if (ctx.error != nullptr)
      *ctx.error = why;
    return false;
  };
  if (in.ids != nullptr || in.slots != 1)
    return fail("Q6G64 projections are dense");
  const std::uint32_t piece =
      static_cast<std::uint32_t>(x16_elems_ / std::max<std::uint32_t>(cols, 1));
  const bool wide = MatrixPass(ctx.phase, in.rows) &&
                    (piece > 0 || in.x_half != nullptr) && w16_ != nullptr &&
                    std::size_t{w.rows()} * cols <= w16_elems_;
  const auto* codes = static_cast<const std::uint8_t*>(w.data());
  if (!wide) {
    if (in.x == nullptr)
      return fail("Q6G64 projection without F32 rows on the kernel");
    for (std::uint32_t r = 0; r < in.rows; r += rocm::kQ6g64MaxTokens) {
      const rocm::Q6g64Args a{
          codes,
          in.x + std::size_t{r} * cols,
          job.out + std::size_t{r} * w.rows(),
          static_cast<int>(w.rows()),
          static_cast<int>(cols),
          static_cast<int>(std::min(rocm::kQ6g64MaxTokens, in.rows - r)),
          static_cast<int>(cols),
          static_cast<int>(w.rows())};
      if (!rocm::Q6g64Dense(a, ctx.stream))
        return fail("Q6G64 matrix-vector launch failed");
    }
    return true;
  }
  if (!rocm::Q6g64DecodeF16(codes, static_cast<int>(w.rows()),
                            static_cast<int>(cols), w16_, ctx.stream))
    return fail("Q6G64 decode for a wide pass failed");
  // A producer's F16 rows (the combine's norm) are read as they are.
  if (in.x_half != nullptr) {
    if (in.half_stride != 0 && in.half_stride != cols)
      return fail("Q6G64 F16 rows must be unpadded");
    if (!rocm::UnquantizedF16Gemm(w16_, static_cast<const __half*>(in.x_half),
                                  job.out, in.rows, w.rows(), cols, ctx.stream))
      return fail("Q6G64 wide GEMM refused");
    return true;
  }
  auto* x16 = static_cast<__half*>(x16_);
  for (std::uint32_t r0 = 0; r0 < in.rows; r0 += piece) {
    const std::uint32_t rows = std::min(piece, in.rows - r0);
    rocm::NarrowActivations(in.x + std::size_t{r0} * cols, x16, false,
                            std::size_t{rows} * cols, ctx.stream);
    if (!rocm::UnquantizedF16Gemm(w16_, x16,
                                  job.out + std::size_t{r0} * w.rows(), rows,
                                  w.rows(), cols, ctx.stream))
      return fail("Q6G64 wide GEMM refused");
  }
  return true;
}

}  // namespace gufo::ext::qwen::qwen4exp
