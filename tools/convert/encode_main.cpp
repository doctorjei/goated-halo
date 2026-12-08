// gguf_encode: the worker of tools/convert/convert.py. It encodes one tensor
// per run, reading the source in pieces and writing the encoded bytes in
// place into a preallocated output file:
//
//   gguf_encode formats
//   gguf_encode size FMT NE0 [NE1 ...]
//   gguf_encode encode FMT NE0 [NE1 ...] --in FILE:OFFSET:TYPE
//       --out FILE:OFFSET [--threads N] [--chunk-rows N] [--state FILE]
//       [--check] [KEY=VALUE ...]
//
// `formats` prints `source TYPE,...` (the readable source types) and one
// `format NAME TYPE KEY,...` line per built-in format. `size` prints the
// encoded byte count. `encode` prints `ok bytes=N seconds=S`, plus
// `rel_rmse=E max_abs=M` with --check. Errors go to stderr with a nonzero
// exit status. --state names a file where a format that resumes part way
// (fp8g) keeps its progress; a rerun with the same file continues.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/platform/os/fs.hpp"
#include "tools/convert/encode_format.hpp"
#include "tools/convert/source.hpp"

namespace gufo::convert {
namespace {

std::uint64_t chunk_rows = 0;  // --chunk-rows; 0: ChunkRows's default

std::vector<Format>& Registry() {
  static std::vector<Format> formats;
  return formats;
}

const Format* FindFormat(std::string_view name) {
  for (const Format& f : Registry()) {
    if (f.name == name) {
      return &f;
    }
  }
  return nullptr;
}

bool ParseU64(std::string_view text, std::uint64_t* out) {
  const auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return ec == std::errc() && end == text.data() + text.size();
}

int Fail(const std::string& message) {
  std::fprintf(stderr, "gguf_encode: %s\n", message.c_str());
  return 1;
}

int Usage() {
  std::fprintf(stderr,
               "usage: gguf_encode formats\n"
               "       gguf_encode size FMT NE0 [NE1 ...]\n"
               "       gguf_encode encode FMT NE0 [NE1 ...] --in "
               "FILE:OFFSET:TYPE --out FILE:OFFSET\n"
               "           [--threads N] [--chunk-rows N] [--state FILE] "
               "[--check]\n"
               "           [KEY=VALUE ...]\n");
  return 2;
}

// Splits FILE:N[:M] from the right, so FILE may itself contain colons.
bool SplitLocation(std::string_view text, int numbers, std::string* file,
                   std::vector<std::uint64_t>* values) {
  values->assign(numbers, 0);
  for (int i = numbers - 1; i >= 0; --i) {
    const auto colon = text.rfind(':');
    if (colon == std::string_view::npos ||
        !ParseU64(text.substr(colon + 1), &(*values)[i])) {
      return false;
    }
    text = text.substr(0, colon);
  }
  *file = std::string(text);
  return !file->empty();
}

int ListFormats() {
  std::string types;
  for (const core::GgmlType t : ReadableSourceTypes()) {
    types +=
        (types.empty() ? "" : ",") + std::to_string(static_cast<unsigned>(t));
  }
  std::printf("source %s\n", types.c_str());
  std::vector<const Format*> sorted;
  for (const Format& f : Registry()) {
    sorted.push_back(&f);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const Format* a, const Format* b) { return a->name < b->name; });
  for (const Format* f : sorted) {
    std::string keys;
    for (const std::string_view k : f->options) {
      keys += (keys.empty() ? "" : ",") + std::string(k);
    }
    std::printf("format %.*s %u %s\n", static_cast<int>(f->name.size()),
                f->name.data(), static_cast<unsigned>(f->type),
                keys.empty() ? "-" : keys.c_str());
  }
  return 0;
}

struct Arguments {
  const Format* format = nullptr;
  std::vector<std::uint64_t> dims;
  std::vector<std::string_view> rest;
};

// FMT NE0 [NE1 ...] then everything after the dims.
bool ParseFormatAndDims(int argc, char** argv, Arguments* args,
                        std::string* error) {
  if (argc < 4) {
    *error = "expected FMT and dims";
    return false;
  }
  args->format = FindFormat(argv[2]);
  if (args->format == nullptr) {
    *error = std::string("unknown format ") + argv[2];
    return false;
  }
  int i = 3;
  for (; i < argc; ++i) {
    std::uint64_t d = 0;
    if (!ParseU64(argv[i], &d)) {
      break;
    }
    if (d == 0) {
      *error = "a dim is zero";
      return false;
    }
    args->dims.push_back(d);
  }
  if (args->dims.empty()) {
    *error = "expected dims after the format";
    return false;
  }
  args->rest.assign(argv + i, argv + argc);
  return true;
}

int Size(int argc, char** argv) {
  Arguments args;
  std::string error;
  if (!ParseFormatAndDims(argc, argv, &args, &error)) {
    return Fail(error);
  }
  if (!args.rest.empty()) {
    return Usage();
  }
  const std::uint64_t bytes = args.format->size(args.dims);
  if (bytes == 0) {
    return Fail(std::string(args.format->name) + " refuses this shape");
  }
  std::printf("%llu\n", static_cast<unsigned long long>(bytes));
  return 0;
}

// Decodes the written tensor piece by piece and compares it with the source.
bool Check(const Format& format, SourceReader& source,
           const std::filesystem::path& out_path, std::uint64_t out_offset,
           std::uint64_t out_bytes, std::span<const std::uint64_t> dims,
           const std::map<std::string, std::string>& options, double* rel_rmse,
           double* max_abs, std::string* error) {
  const platform::PlatformFile file = platform::OpenReadFile(out_path, error);
  if (file == platform::kInvalidFile) {
    return false;
  }
  const EncodedReader reader(file, out_offset, out_bytes);
  const std::uint64_t cols = source.cols();
  const std::uint64_t chunk = ChunkRows(cols, format.row_group);
  std::vector<float> want(chunk * cols);
  std::vector<float> got(chunk * cols);
  double err = 0.0;
  double ref = 0.0;
  *max_abs = 0.0;
  bool ok = true;
  for (std::uint64_t row = 0; ok && row < source.rows(); row += chunk) {
    const std::uint64_t n = std::min(chunk, source.rows() - row);
    ok = source.ReadRows(row, n, want.data(), error) &&
         format.decode(reader, dims, options, row, n, got.data(), error);
    for (std::uint64_t i = 0; ok && i < n * cols; ++i) {
      if (!std::isfinite(got[i])) {
        *error = "decoded a non-finite value";
        ok = false;
      }
      const double d = static_cast<double>(got[i]) - want[i];
      err += d * d;
      ref += static_cast<double>(want[i]) * want[i];
      *max_abs = std::max(*max_abs, std::abs(d));
    }
  }
  platform::CloseFile(file);
  *rel_rmse = err == 0.0 ? 0.0 : ref == 0.0 ? INFINITY : std::sqrt(err / ref);
  return ok;
}

int Encode(int argc, char** argv) {
  Arguments args;
  std::string error;
  if (!ParseFormatAndDims(argc, argv, &args, &error)) {
    return Fail(error);
  }
  const Format& format = *args.format;
  std::string in_path;
  std::string out_path;
  std::vector<std::uint64_t> in;
  std::vector<std::uint64_t> out;
  unsigned threads = 0;
  std::string state;
  bool check = false;
  std::map<std::string, std::string> options;
  for (std::size_t i = 0; i < args.rest.size(); ++i) {
    const std::string_view a = args.rest[i];
    const bool has_value = i + 1 < args.rest.size();
    if (a == "--in" && has_value) {
      if (!SplitLocation(args.rest[++i], 2, &in_path, &in)) {
        return Fail("--in expects FILE:OFFSET:TYPE");
      }
    } else if (a == "--out" && has_value) {
      if (!SplitLocation(args.rest[++i], 1, &out_path, &out)) {
        return Fail("--out expects FILE:OFFSET");
      }
    } else if (a == "--threads" && has_value) {
      std::uint64_t n = 0;
      if (!ParseU64(args.rest[++i], &n) || n == 0 || n > 4096) {
        return Fail("--threads expects a count");
      }
      threads = static_cast<unsigned>(n);
    } else if (a == "--chunk-rows" && has_value) {
      if (!ParseU64(args.rest[++i], &chunk_rows) || chunk_rows == 0) {
        return Fail("--chunk-rows expects a count");
      }
    } else if (a == "--state" && has_value) {
      state = std::string(args.rest[++i]);
    } else if (a == "--check") {
      check = true;
    } else if (const auto eq = a.find('=');
               !a.starts_with("--") && eq != std::string_view::npos) {
      const std::string key(a.substr(0, eq));
      if (std::find(format.options.begin(), format.options.end(), key) ==
          format.options.end()) {
        return Fail(std::string(format.name) + " has no option " + key);
      }
      options[key] = std::string(a.substr(eq + 1));
    } else {
      return Usage();
    }
  }
  if (in_path.empty() || out_path.empty()) {
    return Usage();
  }
  const std::uint64_t bytes = format.size(args.dims);
  if (bytes == 0) {
    return Fail(std::string(format.name) + " refuses this shape");
  }
  if (check && format.decode == nullptr) {
    return Fail(std::string(format.name) + " has no decode check");
  }

  const auto start = std::chrono::steady_clock::now();
  SourceReader source;
  if (!source.Open(in_path, in[0], static_cast<core::GgmlType>(in[1]),
                   args.dims, &error)) {
    return Fail(in_path + ": " + error);
  }
  OutputWriter writer;
  if (!writer.Open(out_path, out[0], bytes, &error)) {
    return Fail(out_path + ": " + error);
  }
  const EncodeJob job{source, writer, args.dims, options, threads, state};
  if (!format.encode(job, &error) || !writer.Sync(&error)) {
    return Fail(std::string(format.name) + ": " + error);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::string result = "ok bytes=" + std::to_string(bytes) +
                       " seconds=" + std::to_string(seconds);
  if (check) {
    double rel_rmse = 0.0;
    double max_abs = 0.0;
    if (!Check(format, source, out_path, out[0], bytes, args.dims, options,
               &rel_rmse, &max_abs, &error)) {
      return Fail("check: " + error);
    }
    char text[96];
    std::snprintf(text, sizeof(text), " rel_rmse=%.6g max_abs=%.6g", rel_rmse,
                  max_abs);
    result += text;
    if (!(rel_rmse <= format.check_limit)) {
      return Fail("check failed:" + std::string(text));
    }
  }
  std::printf("%s\n", result.c_str());
  return 0;
}

}  // namespace

void RegisterFormat(const Format& format) {
  Registry().push_back(format);
}

std::uint64_t ChunkRows(std::uint64_t cols, std::uint64_t group) noexcept {
  const std::uint64_t rows =
      chunk_rows != 0 ? chunk_rows : (std::uint64_t{64} << 20) / 4 / cols;
  return std::max<std::uint64_t>(1, rows / group) * group;
}

OutputWriter::~OutputWriter() {
  if (file_ != platform::kInvalidFile) {
    platform::CloseFile(file_);
  }
}

bool OutputWriter::Open(const std::filesystem::path& path, std::uint64_t offset,
                        std::uint64_t bytes, std::string* error) {
  std::error_code ec;
  // The orchestrator preallocated the file; never create one here.
  if (!std::filesystem::is_regular_file(path, ec)) {
    *error = "no such output file";
    return false;
  }
  platform::Directory dir;
  const std::filesystem::path parent =
      path.has_parent_path() ? path.parent_path() : ".";
  if (!dir.Open(parent, ec)) {
    *error = ec.message();
    return false;
  }
  file_ = platform::OpenAt(dir, path.filename().string(),
                           platform::FileMode::kOpenOrCreate, ec);
  if (file_ == platform::kInvalidFile) {
    *error = ec.message();
    return false;
  }
  const std::uint64_t size = platform::SeekToEnd(file_, ec);
  if (ec || size < offset || size - offset < bytes) {
    *error = "the output file is too small for the planned tensor";
    return false;
  }
  offset_ = offset;
  bytes_ = bytes;
  return true;
}

bool OutputWriter::WriteAt(std::uint64_t pos, const void* data,
                           std::size_t bytes, std::string* error) {
  if (pos > bytes_ || bytes > bytes_ - pos) {
    *error = "write past the planned tensor size";
    return false;
  }
  const std::lock_guard lock(mutex_);
  std::error_code ec;
  if (!platform::SeekTo(file_, offset_ + pos, ec)) {
    *error = ec.message();
    return false;
  }
  const auto* p = static_cast<const std::uint8_t*>(data);
  while (bytes > 0) {
    const std::size_t n = platform::Write(file_, p, bytes, ec);
    if (ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      *error = "write failed: " + ec.message();
      return false;
    }
    p += n;
    bytes -= n;
  }
  return true;
}

bool OutputWriter::Sync(std::string* error) {
  std::error_code ec;
  if (!platform::SyncFile(file_, ec)) {
    *error = "sync failed: " + ec.message();
    return false;
  }
  return true;
}

bool EncodedReader::ReadAt(std::uint64_t pos, void* out, std::size_t bytes,
                           std::string* error) const {
  if (pos > bytes_ || bytes > bytes_ - pos) {
    *error = "read past the encoded tensor";
    return false;
  }
  auto* p = static_cast<std::uint8_t*>(out);
  while (bytes > 0) {
    std::error_code ec;
    const std::size_t n = platform::ReadAt(file_, offset_ + pos, p, bytes, ec);
    if (ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      *error = "read failed";
      return false;
    }
    p += n;
    pos += n;
    bytes -= n;
  }
  return true;
}

}  // namespace gufo::convert

int main(int argc, char** argv) {
  using namespace gufo::convert;
  if (argc < 2) {
    return Usage();
  }
  const std::string_view command = argv[1];
  if (command == "formats" && argc == 2) {
    return ListFormats();
  }
  if (command == "size") {
    return Size(argc, argv);
  }
  if (command == "encode") {
    return Encode(argc, argv);
  }
  return Usage();
}
