#include "tools/convert/source.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "src/platform/os/fs.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::convert {
namespace {

using core::GgmlType;

constexpr std::array kReadable = {
    GgmlType::kF32,   GgmlType::kF16,     GgmlType::kBF16,    GgmlType::kQ4_0,
    GgmlType::kQ4_1,  GgmlType::kQ5_0,    GgmlType::kQ5_1,    GgmlType::kQ8_0,
    GgmlType::kQ2_K,  GgmlType::kQ3_K,    GgmlType::kQ4_K,    GgmlType::kQ5_K,
    GgmlType::kQ6_K,  GgmlType::kQ8_K,    GgmlType::kIQ2_XXS, GgmlType::kIQ2_XS,
    GgmlType::kIQ2_S, GgmlType::kIQ3_XXS, GgmlType::kIQ3_S,   GgmlType::kIQ1_S,
    GgmlType::kIQ1_M, GgmlType::kIQ4_NL,  GgmlType::kIQ4_XS,  GgmlType::kI4R128,
};

}  // namespace

bool IsReadableSourceType(GgmlType type) noexcept {
  return std::find(kReadable.begin(), kReadable.end(), type) != kReadable.end();
}

std::span<const GgmlType> ReadableSourceTypes() noexcept {
  return kReadable;
}

SourceReader::~SourceReader() {
  if (file_ != platform::kInvalidFile) {
    platform::CloseFile(file_);
  }
}

bool SourceReader::Open(const std::filesystem::path& path, std::uint64_t offset,
                        GgmlType type, std::span<const std::uint64_t> dims,
                        std::string* error) {
  if (!IsReadableSourceType(type)) {
    *error = "cannot read source type " + std::string(core::ToString(type));
    return false;
  }
  if (dims.empty() || dims[0] == 0) {
    *error = "empty source shape";
    return false;
  }
  cols_ = dims[0];
  rows_ = 1;
  for (std::size_t i = 1; i < dims.size(); ++i) {
    if (dims[i] == 0 ||
        rows_ > std::numeric_limits<std::uint64_t>::max() / dims[i]) {
      *error = "bad source shape";
      return false;
    }
    rows_ *= dims[i];
  }
  row_bytes_ = core::EncodedSizeBytes(type, cols_);
  if (row_bytes_ == 0) {
    *error = "rows of " + std::to_string(cols_) + " values do not fit type " +
             std::string(core::ToString(type));
    return false;
  }
  file_ = platform::OpenReadFile(path, error);
  if (file_ == platform::kInvalidFile) {
    return false;
  }
  const auto size = platform::FileSizeBytes(file_);
  if (!size || *size < offset || (*size - offset) / row_bytes_ < rows_) {
    *error = "tensor runs past the end of the file";
    return false;
  }
  offset_ = offset;
  type_ = type;
  return true;
}

bool SourceReader::ReadRows(std::uint64_t row, std::uint64_t count, float* out,
                            std::string* error) {
  if (row > rows_ || count > rows_ - row) {
    *error = "row range past the end of the tensor";
    return false;
  }
  const std::uint64_t start = offset_ + row * row_bytes_;
  const std::size_t bytes = count * row_bytes_;
  buffer_.resize(bytes);
  std::size_t done = 0;
  while (done < bytes) {
    std::error_code ec;
    const std::size_t n = platform::ReadAt(
        file_, start + done, buffer_.data() + done, bytes - done, ec);
    if (ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      *error = "source read failed: " +
               (ec ? ec.message() : std::string("end of file"));
      return false;
    }
    done += n;
  }
  // Each source byte is read once; keeping it cached would only push out
  // pages other jobs still need.
  platform::Advise(file_, platform::AdviseHint::kDontNeed, start, bytes);
  for (std::uint64_t r = 0; r < count; ++r) {
    if (!quant::DequantizeRow(type_, buffer_.data() + r * row_bytes_,
                              out + r * cols_, cols_)) {
      *error = "cannot decode a source row";
      return false;
    }
  }
  return true;
}

}  // namespace gufo::convert
