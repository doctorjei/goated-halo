#include "src/families/qwen/qwen4exp_engine/ht_stages.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/ht_dense.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/quant/ht4_store.hpp"

namespace gufo::ext::qwen::qwen4exp {

using ::gufo::models::qwen4exp::EncodedDense;

namespace {

namespace rocm = ::gufo::models::qwen4exp::rocm;

const EncodedDense& State(const Tensor& t) {
  return *static_cast<const EncodedDense*>(t.format_state());
}

float HalfToFloat(std::uint16_t h) {
  const float sign = (h & 0x8000U) != 0 ? -1.0F : 1.0F;
  const int e = (h >> 10) & 0x1F;
  const int m = h & 0x3FF;
  if (e == 0)
    return sign * std::ldexp(static_cast<float>(m), -24);
  if (e == 31)
    return m == 0 ? sign * INFINITY : NAN;
  return sign * std::ldexp(static_cast<float>(1024 + m), e - 25);
}

// The f16 vector of `t` as f32, copied to `device`.
bool UploadVector(const TensorRef& t, void* device) {
  std::vector<float> v(t.cols);
  const auto* h = static_cast<const std::uint8_t*>(t.data);
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, h + 2 * i, 2);
    v[i] = HalfToFloat(bits);
  }
  return hipMemcpy(device, v.data(), v.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess;
}

constexpr TensorId kDense[] = {
    TensorId::kSsmQkv,    TensorId::kSsmGate,  TensorId::kSsmOut,
    TensorId::kAttnQ,     TensorId::kAttnK,    TensorId::kAttnV,
    TensorId::kAttnOut,   TensorId::kIndexerQ, TensorId::kIndexerK,
    TensorId::kShexpGate, TensorId::kShexpUp,  TensorId::kShexpDown};

std::size_t Align(std::size_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// Zeroed bytes after each decoded Q8_0 matrix, as after every uploaded
// tensor (kTailMargin in device_model.cpp): the executor's Q8_0 routes read
// these rows as they read an uploaded Q8_0 matrix.
constexpr std::size_t kQ8Tail = 4096;

bool IsHt4(const Tensor& t) {
  return t.format_state() != nullptr && State(t).type == core::GgmlType::kHT4;
}

// The stacked mixer inputs whose parts Q8Rows may decode together.
constexpr TensorId kSsmInput[] = {TensorId::kSsmQkv, TensorId::kSsmGate};
constexpr TensorId kAttnInput[] = {TensorId::kAttnQ, TensorId::kAttnK,
                                   TensorId::kAttnV};

}  // namespace

Tensor UploadHtDense(const TensorRef& t, UploadContext& upload) {
  auto& s = *static_cast<EncodedDense*>(const_cast<void*>(t.format_state));
  void* data = nullptr;
  void* su = nullptr;
  void* sv = nullptr;
  if (!upload.Allocate(&data, t.rows * t.cols / 2) ||
      !upload.Allocate(&su, t.cols * sizeof(float)) ||
      !upload.Allocate(&sv, t.rows * sizeof(float))) {
    upload.Fail("HT4 allocation failed");
    return {};
  }
  if (upload.Measuring())
    return {};
  if (!upload.CopyFromRegion(t.shard, t.file_offset, t.rows * t.cols / 2,
                             data) ||
      !upload.Finish() || !UploadVector(s.su, su) || !UploadVector(s.sv, sv)) {
    upload.Fail("HT4 upload failed for " + std::string(t.name));
    return {};
  }
  s.su_device = static_cast<const float*>(su);
  s.sv_device = static_cast<const float*>(sv);
  return Tensor(data, t.type, static_cast<std::uint32_t>(t.cols),
                static_cast<std::uint32_t>(t.rows), 1, &s);
}

bool HtDraftHeadQ8(const void* codes, const EncodedDense& state,
                   std::uint32_t rows, std::uint32_t cols, void** device,
                   std::string* error) {
  constexpr std::size_t kBlockBytes = 34;
  constexpr std::size_t kChunkRows = 1024;  // whole 128-row bands
  const std::size_t blocks = cols / 32;
  const std::size_t bytes = std::size_t{rows} * blocks * kBlockBytes;
  std::vector<std::uint8_t> host(bytes);
  std::vector<float> values(kChunkRows * cols);
  const auto* su = static_cast<const std::uint16_t*>(state.su.data);
  const auto* sv = static_cast<const std::uint16_t*>(state.sv.data);
  for (std::size_t r0 = 0; r0 < rows; r0 += kChunkRows) {
    const std::size_t n = std::min<std::size_t>(kChunkRows, rows - r0);
    if (!::gufo::quant::DecodeHt4(
            static_cast<const std::uint8_t*>(codes) + r0 * cols / 2, cols, n,
            su, sv + r0, values.data(), error))
      return false;
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t b = 0; b < blocks; ++b) {
        const float* x = values.data() + r * cols + b * 32;
        float amax = 0.0F;
        for (std::size_t j = 0; j < 32; ++j)
          amax = std::max(amax, std::fabs(x[j]));
        const float scale = amax / 127.0F;
        const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
        std::uint8_t* o = host.data() + ((r0 + r) * blocks + b) * kBlockBytes;
        const auto half = static_cast<_Float16>(scale);
        std::memcpy(o, &half, 2);
        auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
        for (std::size_t j = 0; j < 32; ++j)
          qs[j] = static_cast<std::int8_t>(std::lround(x[j] * inverse));
      }
    }
  }
  constexpr std::size_t kMargin = 256;  // tail reads past the last row
  if (hipMalloc(device, bytes + kMargin) != hipSuccess) {
    *device = nullptr;
    *error = "device allocation failed for the Q8_0 draft head";
    return false;
  }
  if (hipMemcpy(*device, host.data(), bytes, hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemset(static_cast<std::uint8_t*>(*device) + bytes, 0, kMargin) !=
          hipSuccess) {
    *error = "Q8_0 draft head upload failed";
    return false;
  }
  return true;
}

std::size_t HtProjections::ScratchBytes(const Limits& limits) {
  std::size_t partials = 0;
  std::size_t counters = 0;
  std::size_t max_cols = 0;
  w16_elems_ = 0;
  stack_elems_ = 0;
  const auto add = [&](const Tensor& t, std::size_t& p, std::size_t& c) {
    if (t.empty() || t.format_state() == nullptr)
      return false;
    const int rows = static_cast<int>(t.rows());
    p += rocm::HtDensePartialFloats(rows, static_cast<int>(t.cols()));
    c += rocm::HtDenseCounters(rows);
    max_cols = std::max<std::size_t>(max_cols, t.cols());
    return true;
  };
  // A group never spans layers, so each layer's sum bounds its groups.
  const auto layer = [&](const Layer& l) {
    std::size_t p = 0;
    std::size_t c = 0;
    for (const TensorId id : kDense) {
      const Tensor t = l.tensor(id);
      if (add(t, p, c))
        w16_elems_ =
            std::max<std::size_t>(w16_elems_, std::size_t{t.rows()} * t.cols());
    }
    partials = std::max(partials, p);
    counters = std::max(counters, c);
    // A mixer input whose parts are all HT4 of one width, stacked.
    const auto stack = [&](std::span<const TensorId> ids) {
      std::size_t rows = 0;
      const Tensor first = l.tensor(ids[0]);
      for (const TensorId id : ids) {
        const Tensor t = l.tensor(id);
        if (t.empty() || !IsHt4(t) || t.cols() != first.cols())
          return;
        rows += t.rows();
      }
      stack_elems_ = std::max(stack_elems_, rows * first.cols());
    };
    stack(kSsmInput);
    stack(kAttnInput);
  };
  for (const Layer& l : limits.layers)
    layer(l);
  if (limits.mtp.valid())
    layer(limits.mtp);
  // The output head only runs on the kernels (its decoded rows would be
  // the largest buffer here).
  std::size_t p = 0;
  std::size_t c = 0;
  add(limits.output, p, c);
  partials = std::max(partials, p);
  counters = std::max(counters, c);
  if (counters == 0)
    return 0;
  partial_floats_ = partials;
  counters_ = counters;
  // Room for padded rows (HtInputStride).
  x16_elems_ = std::size_t{limits.max_batch} * (max_cols + 32);
  return Align(counters_ * sizeof(unsigned)) +
         Align(partial_floats_ * sizeof(float)) + Align(w16_elems_ * 2) +
         Align(x16_elems_ * 2) + StackBytes();
}

std::size_t HtProjections::StackBytes() const noexcept {
  return stack_elems_ != 0
             ? Align(stack_elems_ / 32 * rocm::kHtQ8BlockBytes + kQ8Tail)
             : 0;
}

void HtProjections::Attach(void* scratch) noexcept {
  auto* p = static_cast<std::uint8_t*>(scratch);
  counter_words_ = reinterpret_cast<unsigned*>(p);
  p += Align(counters_ * sizeof(unsigned));
  partials_ = reinterpret_cast<float*>(p);
  p += Align(partial_floats_ * sizeof(float));
  w16_ = p;
  p += Align(w16_elems_ * 2);
  x16_ = p;
  p += Align(x16_elems_ * 2);
  stack_q8_ = stack_elems_ != 0 ? p : nullptr;
}

bool HtProjections::HasQ8Rows(std::span<const Tensor> parts,
                              DenseSlot slot) const {
  if (parts.empty())
    return false;
  const std::uint32_t cols = parts[0].cols();
  std::size_t elems = 0;
  for (const Tensor& t : parts) {
    if (t.empty() || !IsHt4(t) || t.experts() != 1 || t.cols() != cols ||
        t.rows() % 128 != 0 || cols % 128 != 0)
      return false;
    elems += std::size_t{t.rows()} * cols;
  }
  // kProjection shares Wide's f16 region, which a Q8_0 matrix and its tail
  // fit with room to spare.
  const std::size_t capacity =
      slot == DenseSlot::kMixerInput ? StackBytes() : w16_elems_ * 2;
  return elems / 32 * rocm::kHtQ8BlockBytes + kQ8Tail <= capacity;
}

const void* HtProjections::Q8Rows(const StageContext& ctx,
                                  std::span<const Tensor> parts,
                                  DenseSlot slot) const {
  auto* base = static_cast<std::uint8_t*>(
      slot == DenseSlot::kMixerInput ? stack_q8_ : w16_);
  if (base == nullptr || !HasQ8Rows(parts, slot)) {
    if (ctx.error != nullptr)
      *ctx.error = "HT4 Q8_0 rows do not fit their scratch";
    return nullptr;
  }
  const std::uint32_t cols = parts[0].cols();
  std::size_t offset = 0;
  for (const Tensor& t : parts) {
    if (!rocm::HtDecodeRotatedQ8(
            static_cast<const std::uint8_t*>(t.data()), State(t).su_device,
            State(t).sv_device, static_cast<int>(t.rows()),
            static_cast<int>(cols), base + offset, ctx.stream)) {
      if (ctx.error != nullptr)
        *ctx.error = "HT4 decode to Q8_0 rows failed";
      return nullptr;
    }
    offset += rocm::HtQ8Bytes(t.rows(), cols);
  }
  // The region last held a larger matrix, or Wide's f16 rows.
  if (hipMemsetAsync(base + offset, 0, kQ8Tail, ctx.stream) != hipSuccess) {
    if (ctx.error != nullptr)
      *ctx.error = "HT4 Q8_0 rows: clearing the tail failed";
    return nullptr;
  }
  return base;
}

bool HtProjections::Run(const StageContext& ctx,
                        std::span<const LinearJob> jobs,
                        const LinearInput& in) const {
  if (in.ids != nullptr || in.slots != 1 || counter_words_ == nullptr) {
    if (ctx.error != nullptr)
      *ctx.error = "HT4 projections are dense and need their scratch";
    return false;
  }
  bool wide = in.rows >= kWideRows && x16_elems_ >= jobs[0].w.cols();
  for (const LinearJob& j : jobs)
    wide = wide && std::size_t{j.w.rows()} * j.w.cols() <= w16_elems_;
  if (!wide && in.x == nullptr) {
    if (ctx.error != nullptr)
      *ctx.error = "HT4 projection without F32 rows on the kernels";
    return false;
  }
  return wide ? Wide(ctx, jobs, in) : Narrow(ctx, jobs, in);
}

bool HtProjections::Narrow(const StageContext& ctx,
                           std::span<const LinearJob> jobs,
                           const LinearInput& in) const {
  const std::uint32_t cols = jobs[0].w.cols();
  for (std::size_t j0 = 0; j0 < jobs.size(); j0 += rocm::kHtMaxGroup) {
    const std::size_t count =
        std::min<std::size_t>(rocm::kHtMaxGroup, jobs.size() - j0);
    for (std::uint32_t r = 0; r < in.rows; r += rocm::kHtMaxTokens) {
      const std::uint32_t n = std::min(rocm::kHtMaxTokens, in.rows - r);
      rocm::HtGroupArgs g{};
      for (std::size_t i = 0; i < count; ++i) {
        const LinearJob& j = jobs[j0 + i];
        if (j.w.cols() != cols) {
          if (ctx.error != nullptr)
            *ctx.error = "HT4 group with mixed input widths";
          return false;
        }
        g.m[g.count++] =
            rocm::HtMatrix{static_cast<const std::uint8_t*>(j.w.data()),
                           State(j.w).su_device,
                           State(j.w).sv_device,
                           j.out + std::size_t{r} * j.w.rows(),
                           static_cast<int>(j.w.rows()),
                           static_cast<int>(j.w.rows())};
      }
      g.x = in.x + std::size_t{r} * cols;
      g.cols = static_cast<int>(cols);
      g.n_tokens = static_cast<int>(n);
      g.x_stride = static_cast<int>(cols);
      g.partials = partials_;
      g.counters = counter_words_;
      g.partial_capacity = partial_floats_;
      g.counter_capacity = counters_;
      if (!rocm::HtDenseGroup(g, ctx.stream)) {
        if (ctx.error != nullptr)
          *ctx.error = "HT4 matrix-vector launch failed";
        return false;
      }
    }
  }
  return true;
}

bool HtProjections::Wide(const StageContext& ctx,
                         std::span<const LinearJob> jobs,
                         const LinearInput& in) const {
  const auto fail = [&](const char* why) {
    if (ctx.error != nullptr)
      *ctx.error = why;
    return false;
  };
  const std::uint32_t cols = jobs[0].w.cols();
  // A producer's F16 rows are read as they are. Otherwise a lone output
  // projection reads padded rows (off the 12 KiB pitch) on DenseF16Gemm's
  // strided route, as main's own F16 output projections do.
  const bool given = in.x_half != nullptr;
  const std::size_t stride =
      given              ? in.half_stride
      : jobs.size() == 1 ? rocm::HtInputStride(jobs[0].w.rows(), cols, in.rows)
                         : 0;
  const std::size_t pitch = stride != 0 ? stride : cols;
  const std::uint32_t piece =
      given ? in.rows : static_cast<std::uint32_t>(x16_elems_ / pitch);
  const auto* xh = static_cast<const __half*>(given ? in.x_half : x16_);
  const auto narrow = [&](std::uint32_t r0, std::uint32_t rows) {
    const float* src = in.x + std::size_t{r0} * cols;
    if (stride != 0)
      rocm::HtNarrowRows(src, x16_, rows, cols, stride, ctx.stream);
    else
      rocm::NarrowActivations(src, x16_, false, std::size_t{rows} * cols,
                              ctx.stream);
  };
  // One input for every job when the pass fits the buffer.
  const bool once = given || in.rows <= piece;
  if (!given && once)
    narrow(0, in.rows);
  for (const LinearJob& j : jobs) {
    if (j.w.cols() != cols ||
        !rocm::HtDecodeRotatedF16(
            static_cast<const std::uint8_t*>(j.w.data()), State(j.w).su_device,
            State(j.w).sv_device, static_cast<int>(j.w.rows()),
            static_cast<int>(cols), w16_, static_cast<int>(cols), ctx.stream))
      return fail("HT4 decode for a wide pass failed");
    for (std::uint32_t r0 = 0; r0 < in.rows; r0 += piece) {
      const std::uint32_t rows = std::min(piece, in.rows - r0);
      if (!once)
        narrow(r0, rows);
      const __half* x = xh + (once ? std::size_t{r0} * pitch : 0);
      float* out = j.out + std::size_t{r0} * j.w.rows();
      const bool ok =
          stride != 0
              ? rocm::DenseF16Gemm(rocm::DenseWeights::kF16, w16_, x, out, rows,
                                   j.w.rows(), cols, ctx.stream, stride)
              : rocm::UnquantizedF16Gemm(w16_, x, out, rows, j.w.rows(), cols,
                                         ctx.stream);
      if (!ok)
        return fail("HT4 wide GEMM refused");
    }
  }
  return true;
}

}  // namespace gufo::ext::qwen::qwen4exp
