// q6_k: GGML Q6_K (src/runtime/quant/ggml_quantize's QuantizeQ6_K, ggml's
// reference quantizer without an importance matrix). Rows are encoded
// independently, so pieces of rows give the same bytes as the whole tensor.
// It has no options. A row must be a whole number of 256-value blocks.

#include <algorithm>
#include <limits>
#include <thread>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"
#include "src/runtime/quant/ggml_quantize.hpp"
#include "tools/convert/encode_format.hpp"

namespace gufo::convert {
namespace {

constexpr std::uint64_t kBlock = 256;
constexpr std::uint64_t kBlockBytes = sizeof(quant::block_q6_K);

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
        if (!quant::QuantizeQ6_K(rows.data() + r * cols,
                                 encoded.data() + r * row_bytes, cols,
                                 &errors[t])) {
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
  quant::DequantizeQ6_K(encoded.data(), out, count * cols);
  return true;
}

const FormatRegistrar kQ6K({.name = "q6_k",
                            .type = core::GgmlType::kQ6_K,
                            .options = {},
                            .size = Size,
                            .encode = Encode,
                            .decode = Decode,
                            // About 0.018 on Gaussian weights and 0.025 on
                            // heavy-tailed ones; far above is a broken tensor.
                            .check_limit = 0.05});

}  // namespace
}  // namespace gufo::convert
