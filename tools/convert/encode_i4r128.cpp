// i4r128: routed-expert tensors [cols, rows(, experts)] as I4R128
// (src/runtime/quant/i4r128_store.hpp), each expert with the layer's signs.
// Options su (cols) and sv (rows) are the sign vectors as hex bits: bit i
// (byte i / 8, bit i % 8) set where sign i is -1. formats/i4r128.py draws them
// and writes them to the output as F16 side tensors.

#include <algorithm>
#include <vector>

#include "src/runtime/quant/i4r128_store.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "tools/convert/encode_format.hpp"

namespace gufo::convert {
namespace {

constexpr std::uint64_t kBlockBytes = 66;

std::uint64_t Size(std::span<const std::uint64_t> dims) {
  if (dims.size() < 2 || dims.size() > 3) {
    return 0;
  }
  const std::uint64_t expert = quant::I4r128Bytes(dims[0], dims[1]);
  const std::uint64_t experts = dims.size() == 3 ? dims[2] : 1;
  if (expert == 0 || experts > UINT64_MAX / expert) {
    return 0;
  }
  return expert * experts;
}

int HexDigit(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

// Option `key` as `n` signs of +-1.
bool ParseSigns(const std::map<std::string, std::string>& options,
                const std::string& key, std::uint64_t n,
                std::vector<float>* signs, std::string* error) {
  const auto it = options.find(key);
  if (it == options.end()) {
    *error = "needs option " + key;
    return false;
  }
  const std::string& hex = it->second;
  if (n % 8 != 0 || hex.size() != n / 4) {
    *error = key + " must be " + std::to_string(n / 4) + " hex digits";
    return false;
  }
  signs->assign(n, 1.0F);
  for (std::uint64_t i = 0; i < n / 4; ++i) {
    // Byte j is hex digits 2j (high nibble) and 2j + 1 (low nibble).
    const int d = HexDigit(hex[i]);
    if (d < 0) {
      *error = key + " has a character that is not a hex digit";
      return false;
    }
    const std::uint64_t first = i / 2 * 8 + (i % 2 == 0 ? 4 : 0);
    for (int b = 0; b < 4; ++b) {
      if ((d >> b) & 1) {
        (*signs)[first + b] = -1.0F;
      }
    }
  }
  return true;
}

// sv for global rows [row, row + count): each expert restarts it.
std::vector<float> RowSigns(const std::vector<float>& sv, std::uint64_t row,
                            std::uint64_t count) {
  std::vector<float> out(count);
  for (std::uint64_t i = 0; i < count; ++i) {
    out[i] = sv[(row + i) % sv.size()];
  }
  return out;
}

bool Encode(const EncodeJob& job, std::string* error) {
  const std::uint64_t cols = job.dims[0];
  std::vector<float> su;
  std::vector<float> sv;
  if (!ParseSigns(job.options, "su", cols, &su, error) ||
      !ParseSigns(job.options, "sv", job.dims[1], &sv, error)) {
    return false;
  }
  // 128-row bands never cross an expert, as the rows per expert are a
  // multiple of 128, so a piece may hold several experts.
  const std::uint64_t chunk = ChunkRows(cols, quant::kI4rBlock);
  const std::uint64_t row_bytes = cols / quant::kI4rBlock * kBlockBytes;
  std::vector<float> rows(chunk * cols);
  std::vector<std::uint8_t> encoded(chunk * row_bytes);
  for (std::uint64_t row = 0; row < job.source.rows(); row += chunk) {
    const std::uint64_t n = std::min(chunk, job.source.rows() - row);
    if (!job.source.ReadRows(row, n, rows.data(), error) ||
        !quant::EncodeI4r128(rows.data(), cols, n, su.data(),
                             RowSigns(sv, row, n).data(), encoded.data(), error,
                             job.threads) ||
        !job.output.WriteAt(row * row_bytes, encoded.data(), n * row_bytes,
                            error)) {
      return false;
    }
  }
  return true;
}

bool Decode(const EncodedReader& in, std::span<const std::uint64_t> dims,
            const std::map<std::string, std::string>& options,
            std::uint64_t row, std::uint64_t count, float* out,
            std::string* error) {
  const std::uint64_t cols = dims[0];
  std::vector<float> su;
  std::vector<float> sv;
  if (!ParseSigns(options, "su", cols, &su, error) ||
      !ParseSigns(options, "sv", dims[1], &sv, error)) {
    return false;
  }
  const std::uint64_t row_bytes = cols / quant::kI4rBlock * kBlockBytes;
  std::vector<std::uint8_t> encoded(count * row_bytes);
  return in.ReadAt(row * row_bytes, encoded.data(), encoded.size(), error) &&
         quant::DecodeI4r128(encoded.data(), cols, count, su.data(),
                             RowSigns(sv, row, count).data(), out, error);
}

const FormatRegistrar kI4r128({.name = "i4r128",
                               .type = core::GgmlType::kI4R128,
                               .options = {"su", "sv"},
                               .size = Size,
                               .encode = Encode,
                               .decode = Decode,
                               // 4-bit codes give about 0.1 on Gaussian
                               // weights; far above that is a broken tensor.
                               .check_limit = 0.2,
                               .row_group = quant::kI4rBlock});

}  // namespace
}  // namespace gufo::convert
