// fp8g: src/runtime/quant/fp8g_store's EncodeFp8g in two passes over the
// source, so a table larger than memory never has to fit in it: pass 1 finds
// the largest |v|, pass 2 encodes a piece of rows at a time with the scale
// that gives. The bytes equal one EncodeFp8g call over the whole tensor.
//
// With --state, pass 1's maximum and each piece of pass 2, once its codes
// are synced, are recorded there; a rerun skips what is recorded. The
// recipe's `file=` option is handled by tools/convert/formats/fp8g.py.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "src/platform/os/fs.hpp"
#include "src/runtime/quant/fp8g_store.hpp"
#include "tools/convert/encode_format.hpp"

namespace gufo::convert {
namespace {

using core::GgmlType;

// Read by fscanf and written by snprintf; max is printed as 8 hex digits.
constexpr const char* kStateFormat =
    "fp8g elements=%llu chunk_rows=%llu max=%08x done=%llu\n";

struct State {
  std::uint64_t elements = 0;
  std::uint64_t chunk_rows = 0;
  std::uint32_t max_bits = 0;  // the largest |v|, as f32 bits
  std::uint64_t done = 0;      // pieces of chunk_rows rows synced
};

// A missing or unreadable state reads as none: both passes then run again.
bool ReadState(const std::filesystem::path& path, State* state) {
  std::FILE* f = std::fopen(path.string().c_str(), "r");
  if (f == nullptr) {
    return false;
  }
  unsigned long long elements = 0;
  unsigned long long chunk = 0;
  unsigned bits = 0;
  unsigned long long done = 0;
  const bool ok =
      std::fscanf(f, kStateFormat, &elements, &chunk, &bits, &done) == 4;
  std::fclose(f);
  *state = {elements, chunk, bits, done};
  return ok;
}

// Replaces the state file whole, synced, so a crash leaves the old or the
// new record.
bool WriteState(const std::filesystem::path& path, const State& state,
                std::string* error) {
  char text[160];
  const int n = std::snprintf(text, sizeof(text), kStateFormat,
                              static_cast<unsigned long long>(state.elements),
                              static_cast<unsigned long long>(state.chunk_rows),
                              state.max_bits,
                              static_cast<unsigned long long>(state.done));
  std::error_code ec;
  platform::Directory dir;
  if (!dir.Open(path.has_parent_path() ? path.parent_path() : ".", ec)) {
    *error = "state directory: " + ec.message();
    return false;
  }
  const std::string name = path.filename().string();
  const std::string tmp = name + ".tmp";
  platform::Unlink(dir, tmp, ec);
  ec.clear();
  const platform::PlatformFile f =
      platform::OpenAt(dir, tmp, platform::FileMode::kOpenOrCreate, ec);
  if (f == platform::kInvalidFile) {
    *error = "state file: " + ec.message();
    return false;
  }
  const bool written = platform::Write(f, text, static_cast<std::size_t>(n),
                                       ec) == static_cast<std::size_t>(n) &&
                       platform::SyncFile(f, ec);
  platform::CloseFile(f);
  if (!written || !platform::Rename(dir, tmp, dir, name, ec) ||
      !platform::SyncDirectory(dir, ec)) {
    *error = "state file: " + ec.message();
    return false;
  }
  return true;
}

std::uint64_t Size(std::span<const std::uint64_t> dims) {
  std::uint64_t n = 1;
  for (const std::uint64_t d : dims) {
    if (d > std::numeric_limits<std::uint64_t>::max() / n) {
      return 0;
    }
    n *= d;
  }
  return core::EncodedSizeBytes(GgmlType::kFP8G, n);
}

bool MaxAbs(SourceReader& source, std::uint64_t chunk, float* max_abs,
            std::string* error) {
  const std::uint64_t cols = source.cols();
  std::vector<float> rows(chunk * cols);
  *max_abs = 0.0F;
  for (std::uint64_t row = 0; row < source.rows(); row += chunk) {
    const std::uint64_t n = std::min(chunk, source.rows() - row);
    if (!source.ReadRows(row, n, rows.data(), error)) {
      return false;
    }
    for (std::uint64_t i = 0; i < n * cols; ++i) {
      if (!std::isfinite(rows[i])) {
        *error = "FP8G input has a non-finite value";
        return false;
      }
      *max_abs = std::max(*max_abs, std::fabs(rows[i]));
    }
  }
  return true;
}

bool Encode(const EncodeJob& job, std::string* error) {
  const std::uint64_t cols = job.source.cols();
  const std::uint64_t total_rows = job.source.rows();
  const std::uint64_t elements = cols * total_rows;
  const std::uint64_t chunk = ChunkRows(cols);
  const bool keep = !job.state.empty();

  State state;
  std::uint64_t start = 0;
  float max_abs = 0.0F;
  if (keep && ReadState(job.state, &state) && state.elements == elements) {
    max_abs = std::bit_cast<float>(state.max_bits);
    // Pieces of another size cannot be counted; pass 2 starts over.
    start = state.chunk_rows == chunk ? state.done : 0;
  } else {
    if (!MaxAbs(job.source, chunk, &max_abs, error)) {
      return false;
    }
    state = {elements, chunk, std::bit_cast<std::uint32_t>(max_abs), 0};
    if (keep && !WriteState(job.state, state, error)) {
      return false;
    }
  }
  const float scale = quant::Fp8gScale(max_abs);
  if (scale == 0.0F) {
    *error = "FP8G input maximum is too small for an f32 scale";
    return false;
  }

  std::vector<float> rows(chunk * cols);
  std::vector<std::uint8_t> codes(chunk * cols);
  for (std::uint64_t piece = start; piece * chunk < total_rows; ++piece) {
    const std::uint64_t row = piece * chunk;
    const std::uint64_t n = std::min(chunk, total_rows - row);
    if (!job.source.ReadRows(row, n, rows.data(), error) ||
        !quant::EncodeFp8gCodes(rows.data(), n * cols, scale, codes.data(),
                                error) ||
        !job.output.WriteAt(row * cols, codes.data(), n * cols, error)) {
      return false;
    }
    if (keep) {
      state.chunk_rows = chunk;
      state.done = piece + 1;
      if (!job.output.Sync(error) || !WriteState(job.state, state, error)) {
        return false;
      }
    }
  }
  std::vector<std::uint8_t> trailer(job.output.bytes() - elements);
  quant::Fp8gTrailer(elements, scale, trailer.data());
  return job.output.WriteAt(elements, trailer.data(), trailer.size(), error);
}

bool Decode(const EncodedReader& in, std::span<const std::uint64_t> dims,
            const std::map<std::string, std::string>& /*options*/,
            std::uint64_t row, std::uint64_t count, float* out,
            std::string* error) {
  float scale = 0.0F;
  std::vector<std::uint8_t> codes(count * dims[0]);
  if (!in.ReadAt(in.bytes() - sizeof(scale), &scale, sizeof(scale), error) ||
      !in.ReadAt(row * dims[0], codes.data(), codes.size(), error)) {
    return false;
  }
  for (std::size_t i = 0; i < codes.size(); ++i) {
    out[i] = quant::Fp8Value(codes[i]) * scale;
  }
  return true;
}

const FormatRegistrar kFp8g({.name = "fp8g",
                             .type = GgmlType::kFP8G,
                             .options = {},
                             .size = Size,
                             .encode = Encode,
                             .decode = Decode,
                             .check_limit = 0.1});

}  // namespace
}  // namespace gufo::convert
