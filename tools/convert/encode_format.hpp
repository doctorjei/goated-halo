#ifndef GUFO_TOOLS_CONVERT_ENCODE_FORMAT_HPP_
#define GUFO_TOOLS_CONVERT_ENCODE_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "tools/convert/source.hpp"

namespace gufo::convert {

/// The planned output region of one tensor in a preallocated file. Writes
/// are positioned relative to the tensor's first byte and may come from any
/// thread.
class OutputWriter {
public:
  OutputWriter() = default;
  OutputWriter(const OutputWriter&) = delete;
  OutputWriter& operator=(const OutputWriter&) = delete;
  ~OutputWriter();

  /// Opens the existing `path` for writing `bytes` at `offset`.
  bool Open(const std::filesystem::path& path, std::uint64_t offset,
            std::uint64_t bytes, std::string* error);
  bool WriteAt(std::uint64_t pos, const void* data, std::size_t bytes,
               std::string* error);
  /// Flushes the written data to storage.
  bool Sync(std::string* error);
  std::uint64_t bytes() const noexcept { return bytes_; }

private:
  platform::PlatformFile file_ = platform::kInvalidFile;
  std::uint64_t offset_ = 0;
  std::uint64_t bytes_ = 0;
  std::mutex mutex_;
};

/// Positioned reads of an encoded tensor, for decode checks.
class EncodedReader {
public:
  EncodedReader(platform::PlatformFile file, std::uint64_t offset,
                std::uint64_t bytes)
      : file_(file), offset_(offset), bytes_(bytes) {}
  bool ReadAt(std::uint64_t pos, void* out, std::size_t bytes,
              std::string* error) const;
  std::uint64_t bytes() const noexcept { return bytes_; }

private:
  platform::PlatformFile file_;
  std::uint64_t offset_;
  std::uint64_t bytes_;
};

/// One tensor to encode: its source rows, its output region, its GGUF shape
/// and the format's KEY=VALUE options (only keys the format declares).
/// `state` is a file of this tensor's own (it may not exist yet) where a
/// format that resumes part way keeps its progress; empty without --state.
struct EncodeJob {
  SourceReader& source;
  OutputWriter& output;
  std::span<const std::uint64_t> dims;
  const std::map<std::string, std::string>& options;
  unsigned threads;
  std::filesystem::path state = {};
};

/// A format of the gguf_encode worker. Each encode_<name>.cpp defines one and
/// registers it with a static FormatRegistrar; GUFO_CONVERT_FORMATS in
/// tools/convert/CMakeLists.txt chooses which are built in.
struct Format {
  std::string_view name;
  core::GgmlType type;
  std::vector<std::string_view> options;
  /// Encoded bytes of a tensor of GGUF shape `dims`; 0 refuses the shape.
  std::uint64_t (*size)(std::span<const std::uint64_t> dims);
  bool (*encode)(const EncodeJob& job, std::string* error);
  /// Decodes rows [row, row + count) to f32 for --check; null skips the
  /// check. Decoded rows are compared with the source rows. `row` and
  /// `count` are multiples of `row_group`.
  bool (*decode)(const EncodedReader& in, std::span<const std::uint64_t> dims,
                 const std::map<std::string, std::string>& options,
                 std::uint64_t row, std::uint64_t count, float* out,
                 std::string* error) = nullptr;
  /// --check fails above this relative RMS error.
  double check_limit = 0.0;
  /// Rows the encoding couples: --check decodes whole groups of them.
  std::uint64_t row_group = 1;
};

void RegisterFormat(const Format& format);

struct FormatRegistrar {
  explicit FormatRegistrar(const Format& format) { RegisterFormat(format); }
};

/// Rows per piece: --chunk-rows, else so a piece of f32 rows stays near
/// 64 MiB; rounded down to a multiple of `group` rows, at least one group.
[[nodiscard]] std::uint64_t ChunkRows(std::uint64_t cols,
                                      std::uint64_t group = 1) noexcept;

}  // namespace gufo::convert

#endif  // GUFO_TOOLS_CONVERT_ENCODE_FORMAT_HPP_
