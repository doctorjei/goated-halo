#ifndef GUFO_TOOLS_CONVERT_SOURCE_HPP_
#define GUFO_TOOLS_CONVERT_SOURCE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/platform/os/mapped_file.hpp"

namespace gufo::convert {

/// Whether SourceReader can read tensors of `type` (DequantizeRow's types).
[[nodiscard]] bool IsReadableSourceType(core::GgmlType type) noexcept;

/// The readable source types, for the worker's `formats` listing.
[[nodiscard]] std::span<const core::GgmlType> ReadableSourceTypes() noexcept;

/// Rows of one source tensor as f32, read in pieces with positional reads
/// (no mapping), so a source of hundreds of GB stays out of the address space
/// and, once read, out of the page cache.
class SourceReader {
public:
  SourceReader() = default;
  SourceReader(const SourceReader&) = delete;
  SourceReader& operator=(const SourceReader&) = delete;
  ~SourceReader();

  /// Opens the tensor of `type` and GGUF shape `dims` (ne0 first) whose data
  /// starts at byte `offset` of `path`.
  bool Open(const std::filesystem::path& path, std::uint64_t offset,
            core::GgmlType type, std::span<const std::uint64_t> dims,
            std::string* error);

  /// Row length (ne0) and row count (the product of the other dims).
  std::uint64_t cols() const noexcept { return cols_; }
  std::uint64_t rows() const noexcept { return rows_; }
  core::GgmlType type() const noexcept { return type_; }

  /// Reads rows [row, row + count) into `out` (count * cols() floats).
  bool ReadRows(std::uint64_t row, std::uint64_t count, float* out,
                std::string* error);

private:
  platform::PlatformFile file_ = platform::kInvalidFile;
  std::uint64_t offset_ = 0;
  std::uint64_t cols_ = 0;
  std::uint64_t rows_ = 0;
  std::size_t row_bytes_ = 0;
  core::GgmlType type_ = core::GgmlType::kF32;
  std::vector<std::uint8_t> buffer_;
};

}  // namespace gufo::convert

#endif  // GUFO_TOOLS_CONVERT_SOURCE_HPP_
