// f32: the source decoded to F32, row-major. It has no options.

#include <algorithm>
#include <limits>
#include <vector>

#include "tools/convert/encode_format.hpp"

namespace gufo::convert {
namespace {

std::uint64_t Size(std::span<const std::uint64_t> dims) {
  std::uint64_t n = sizeof(float);
  for (const std::uint64_t d : dims) {
    if (d > std::numeric_limits<std::uint64_t>::max() / n) {
      return 0;
    }
    n *= d;
  }
  return n;
}

bool Encode(const EncodeJob& job, std::string* error) {
  const std::uint64_t cols = job.source.cols();
  const std::uint64_t chunk = ChunkRows(cols);
  std::vector<float> rows(chunk * cols);
  for (std::uint64_t row = 0; row < job.source.rows(); row += chunk) {
    const std::uint64_t n = std::min(chunk, job.source.rows() - row);
    if (!job.source.ReadRows(row, n, rows.data(), error) ||
        !job.output.WriteAt(row * cols * sizeof(float), rows.data(),
                            n * cols * sizeof(float), error)) {
      return false;
    }
  }
  return true;
}

bool Decode(const EncodedReader& in, std::span<const std::uint64_t> dims,
            const std::map<std::string, std::string>& /*options*/,
            std::uint64_t row, std::uint64_t count, float* out,
            std::string* error) {
  return in.ReadAt(row * dims[0] * sizeof(float), out,
                   count * dims[0] * sizeof(float), error);
}

const FormatRegistrar kF32({.name = "f32",
                            .type = core::GgmlType::kF32,
                            .options = {},
                            .size = Size,
                            .encode = Encode,
                            .decode = Decode});

}  // namespace
}  // namespace gufo::convert
