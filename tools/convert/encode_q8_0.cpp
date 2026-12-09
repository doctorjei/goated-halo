// q8_0: GGML Q8_0, 32-value blocks of an f16 scale and 32 int8 codes. The
// arithmetic is the qwen4exp loader's upload re-encoding of BF16 mixers
// (rocm/device_model.cpp CopyAsQ8_0): scale = amax / 127 rounded to f16 for
// storage, codes = lround(x * (1 / scale)) with the f32 scale. So a BF16
// tensor the loader re-encodes gives the same bytes when encoded here first.
// Rows are encoded independently. A row must be a whole number of blocks.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"
#include "tools/convert/encode_format.hpp"

namespace gufo::convert {
namespace {

constexpr std::uint64_t kBlock = 32;
constexpr std::uint64_t kBlockBytes = sizeof(quant::block_q8_0);

std::uint64_t Size(std::span<const std::uint64_t> dims) {
  if (dims[0] % kBlock != 0) {
    return 0;
  }
  std::uint64_t n = kBlockBytes;
  for (std::size_t i = 0; i < dims.size(); ++i) {
    const std::uint64_t d = i == 0 ? dims[0] / kBlock : dims[i];
    if (d > std::numeric_limits<std::uint64_t>::max() / n) {
      return 0;
    }
    n *= d;
  }
  return n;
}

bool EncodeRow(const float* x, std::uint8_t* out, std::uint64_t cols,
               std::string* error) {
  for (std::uint64_t b = 0; b < cols / kBlock; ++b) {
    const float* v = x + b * kBlock;
    float amax = 0.0F;
    for (std::uint64_t j = 0; j < kBlock; ++j) {
      if (!std::isfinite(v[j])) {
        *error = "value is not finite";
        return false;
      }
      amax = std::max(amax, std::fabs(v[j]));
    }
    const float scale = amax / 127.0F;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* o = out + b * kBlockBytes;
    const auto half = static_cast<_Float16>(scale);
    std::memcpy(o, &half, 2);
    auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
    for (std::uint64_t j = 0; j < kBlock; ++j) {
      qs[j] = static_cast<std::int8_t>(std::lround(v[j] * inverse));
    }
  }
  return true;
}

bool Encode(const EncodeJob& job, std::string* error) {
  const std::uint64_t cols = job.dims[0];
  const std::uint64_t row_bytes = cols / kBlock * kBlockBytes;
  const std::uint64_t chunk = ChunkRows(cols);
  unsigned threads =
      job.threads != 0 ? job.threads : std::thread::hardware_concurrency();
  threads = std::max(1U, threads);
  std::vector<float> rows(chunk * cols);
  std::vector<std::uint8_t> encoded(chunk * row_bytes);
  std::vector<std::string> errors(threads);
  for (std::uint64_t row = 0; row < job.source.rows(); row += chunk) {
    const std::uint64_t n = std::min(chunk, job.source.rows() - row);
    if (!job.source.ReadRows(row, n, rows.data(), error)) {
      return false;
    }
    // Thread t encodes rows t, t + used, ...
    const unsigned used =
        static_cast<unsigned>(std::min<std::uint64_t>(threads, n));
    const auto work = [&](unsigned t) {
      for (std::uint64_t r = t; r < n && errors[t].empty(); r += used) {
        if (!EncodeRow(rows.data() + r * cols, encoded.data() + r * row_bytes,
                       cols, &errors[t])) {
          errors[t] = "row " + std::to_string(row + r) + ": " + errors[t];
        }
      }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < used; ++t) {
      pool.emplace_back(work, t);
    }
    work(0);
    for (std::thread& th : pool) {
      th.join();
    }
    for (const std::string& e : errors) {
      if (!e.empty()) {
        *error = e;
        return false;
      }
    }
    if (!job.output.WriteAt(row * row_bytes, encoded.data(), n * row_bytes,
                            error)) {
      return false;
    }
  }
  return true;
}

bool Decode(const EncodedReader& in, std::span<const std::uint64_t> dims,
            const std::map<std::string, std::string>& /*options*/,
            std::uint64_t row, std::uint64_t count, float* out,
            std::string* error) {
  const std::uint64_t cols = dims[0];
  const std::uint64_t row_bytes = cols / kBlock * kBlockBytes;
  std::vector<std::uint8_t> encoded(count * row_bytes);
  if (!in.ReadAt(row * row_bytes, encoded.data(), encoded.size(), error)) {
    return false;
  }
  quant::DequantizeQ8_0(encoded.data(), out, count * cols);
  return true;
}

const FormatRegistrar kQ8_0({.name = "q8_0",
                             .type = core::GgmlType::kQ8_0,
                             .options = {},
                             .size = Size,
                             .encode = Encode,
                             .decode = Decode,
                             // About 0.004 on Gaussian weights; far above
                             // is a broken tensor.
                             .check_limit = 0.02});

}  // namespace
}  // namespace gufo::convert
