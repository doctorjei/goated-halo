#include "src/runtime/quant/tensor_format.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/formats/gguf/cpp/tensor_sizer.hpp"
#include "src/runtime/quant/format_ids.hpp"

namespace gufo::quant {
namespace {

// A deque keeps registered formats at stable addresses.
std::deque<TensorFormat>& Formats() {
  static std::deque<TensorFormat> formats;
  return formats;
}

std::size_t SizeTensor(const core::GgufReader& file, std::uint32_t type,
                       std::uint64_t elements,
                       std::uint64_t first_dimension) noexcept {
  const TensorFormat* format = FindTensorFormat(file, type);
  return format != nullptr
             ? TensorFormatBytes(*format, elements, first_dimension)
             : 0;
}

bool SameBits(std::span<const float> a, std::span<const float> b) {
  return std::ranges::equal(a, b, [](float x, float y) {
    return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
  });
}

}  // namespace

void RegisterTensorFormat(TensorFormat format) {
  const auto fail = [&](std::string_view reason) {
    throw std::invalid_argument("tensor format '" + format.name + "' " +
                                std::string(reason));
  };
  if (format.name.empty())
    fail("needs a name");
  if (format.id > std::numeric_limits<std::uint16_t>::max())
    fail("has an id outside GGUF's 16 bits");
  const auto type = static_cast<core::GgmlType>(format.id);
  if (const auto known = core::ToString(type); known != "UNKNOWN") {
    // Core sizes its types itself, so the two must agree.
    if (!format.ggml_id || format.name != known || format.tail_cols != 0 ||
        core::EncodedSizeBytes(type, format.block_cols) != format.block_bytes)
      fail("has the id of a type core defines differently");
  }
  const std::string assigned = FormatIdName(format.id);
  if (!assigned.empty() && assigned != format.name)
    fail("has the id of " + assigned);
  if (format.block_cols == 0 || format.block_bytes == 0)
    fail("needs a block size");
  if (format.tail_cols >= format.block_cols ||
      (format.tail_cols == 0) != (format.tail_bytes == 0))
    fail("has a row tail that is not part of a block");
  if (format.decode == nullptr)
    fail("needs a decoder");
  if (format.golden.empty())
    fail("needs a golden block");
  auto& formats = Formats();
  const auto known = std::ranges::find(formats, format.id, &TensorFormat::id);
  if (known != formats.end())
    *known = std::move(format);
  else
    formats.push_back(std::move(format));
  core::SetTensorSizer(SizeTensor);
}

const TensorFormat* FindTensorFormat(const core::GgufReader& file,
                                     std::uint32_t id) noexcept {
  const auto& formats = Formats();
  const auto format = std::ranges::find(formats, id, &TensorFormat::id);
  if (format == formats.end())
    return nullptr;
  if (format->ggml_id)
    return &*format;
  std::array<char, 32> key{};
  constexpr std::string_view kPrefix = "gufo.format.";
  char* digits = std::ranges::copy(kPrefix, key.data()).out;
  const char* end = std::to_chars(digits, key.data() + key.size(), id).ptr;
  const auto name = file.GetMetadataString({key.data(), end});
  return !name || *name == format->name ? &*format : nullptr;
}

std::size_t TensorFormatBytes(const TensorFormat& format,
                              std::uint64_t elements,
                              std::uint64_t cols) noexcept {
  if (cols == 0 || elements == 0 || elements % cols != 0)
    return 0;
  const std::uint64_t tail = cols % format.block_cols;
  if (tail != 0 && tail != format.tail_cols)
    return 0;
  if (format.row_group > 1 && elements / cols % format.row_group != 0)
    return 0;
  // A tail takes no more than another block would.
  const std::uint64_t rows = elements / cols;
  const std::uint64_t blocks = cols / format.block_cols;
  const std::uint64_t largest = std::max(format.block_bytes, format.tail_bytes);
  if (blocks + 1 > std::numeric_limits<std::size_t>::max() / largest / rows)
    return 0;
  return static_cast<std::size_t>(rows) *
         (blocks * format.block_bytes + (tail != 0 ? format.tail_bytes : 0));
}

std::string CheckTensorFormat(const TensorFormat& format) {
  for (std::size_t i = 0; i < format.golden.size(); ++i) {
    const TensorFormatGolden& golden = format.golden[i];
    const auto fail = [&](std::string_view reason) {
      return format.name + " golden block " + std::to_string(i) + " " +
             std::string(reason);
    };
    const std::uint64_t values = golden.rows * golden.cols;
    if (golden.values.size() != values || values == 0)
      return fail("has the wrong number of values");
    if (TensorFormatBytes(format, values, golden.cols) != golden.data.size())
      return fail("has the wrong number of bytes");
    const std::vector<std::span<const std::uint8_t>> sides(golden.sides.begin(),
                                                           golden.sides.end());
    const TensorFormatMatrix matrix{.data = golden.data.data(),
                                    .rows = golden.rows,
                                    .cols = golden.cols,
                                    .sides = sides};
    const std::span<const float> expected(golden.values);
    std::vector<float> out(values);
    if (!format.decode(matrix, 0, golden.rows, out.data()))
      return fail("does not decode");
    if (!SameBits(out, expected))
      return fail("decodes to other values");
    for (std::uint64_t row = 0; format.row_group != 0 && row < golden.rows;
         row += format.row_group) {
      const std::span<float> group(out.data(), format.row_group * golden.cols);
      if (!format.decode(matrix, row, format.row_group, group.data()))
        return fail("does not decode by row group");
      if (!SameBits(group, expected.subspan(row * golden.cols, group.size())))
        return fail("decodes to other values by row group");
    }
  }
  return {};
}

std::shared_ptr<const FormattedTensor> BindFormattedTensor(
    const core::GgufReader& file, const core::GgufTensorInfo& tensor,
    std::string& error) {
  error.clear();
  const TensorFormat* format =
      FindTensorFormat(file, static_cast<std::uint32_t>(tensor.type));
  if (format == nullptr)
    return nullptr;
  const auto fail = [&](std::string_view reason) {
    error = "tensor " + std::string(tensor.name) + " (" + format->name + ") " +
            std::string(reason);
    return nullptr;
  };
  const auto payload = [&](const core::GgufTensorInfo& info) {
    const std::span<const std::uint8_t> bytes(
        static_cast<const std::uint8_t*>(info.data), info.size_bytes);
    // A payload running past its file is caught here, not as a fault later.
    const bool mapped =
        std::ranges::any_of(file.GetMappedRegions(), [&](const auto& region) {
          const auto base = reinterpret_cast<std::uintptr_t>(region.data);
          const auto at = reinterpret_cast<std::uintptr_t>(bytes.data());
          return at >= base && at - base < region.size &&
                 bytes.size() <= region.size - (at - base);
        });
    return mapped ? bytes : std::span<const std::uint8_t>{};
  };
  auto bound = std::make_shared<FormattedTensor>();
  bound->format = format;
  bound->name = tensor.name;
  const auto& d = tensor.dimensions;
  bound->cols = !d.empty() ? d[0] : 1;
  bound->rows = d.size() > 1 ? d[1] : 1;
  for (std::size_t i = 2; i < d.size(); ++i)
    bound->matrices *= d[i];
  // Row groups do not span matrices.
  const std::size_t matrix =
      TensorFormatBytes(*format, bound->rows * bound->cols, bound->cols);
  bound->data = payload(tensor);
  const auto regions = file.GetMappedRegions();
  for (std::uint32_t i = 0; i < regions.size(); ++i) {
    const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
    const auto at = reinterpret_cast<std::uintptr_t>(bound->data.data());
    if (at >= base && at - base < regions[i].size) {
      bound->region = i;
      bound->offset = at - base;
      break;
    }
  }
  if (matrix == 0 || bound->data.size() != matrix * bound->matrices)
    return fail("has a shape its format does not hold, or is truncated");
  if (format->sides != nullptr) {
    for (const std::string& name : format->sides(file, tensor)) {
      const auto* side = file.FindTensor(name);
      if (side == nullptr)
        return fail("needs the missing tensor " + name);
      bound->sides.push_back(payload(*side));
      if (bound->sides.back().empty())
        return fail("needs the tensor " + name + ", which is truncated");
    }
  }
  return bound;
}

bool ConvertRows(const FormattedTensor& tensor, core::GgmlType type,
                 std::uint64_t first_row, std::uint64_t rows, std::uint8_t* out,
                 std::size_t threads, std::string& error) {
  const TensorFormat& format = *tensor.format;
  const std::size_t row_bytes = core::EncodedSizeBytes(type, tensor.cols);
  const std::uint64_t total = tensor.rows * tensor.matrices;
  if ((type != core::GgmlType::kQ8_0 && type != core::GgmlType::kF32) ||
      row_bytes == 0 || first_row > total || rows > total - first_row) {
    error = "cannot convert these rows of " + tensor.name;
    return false;
  }
  if (rows == 0)
    return true;
  // Each step decodes one unit: some whole row groups of one matrix.
  constexpr std::uint64_t kUnitRows = 64;
  const std::uint64_t group = format.row_group;
  const std::uint64_t unit =
      group == 0
          ? tensor.rows
          : std::min(tensor.rows, (kUnitRows + group - 1) / group * group);
  const std::uint64_t units = (tensor.rows + unit - 1) / unit;
  const auto unit_of = [&](std::uint64_t row) {
    return row / tensor.rows * units + row % tensor.rows / unit;
  };
  const std::uint64_t end_row = first_row + rows;
  const std::uint64_t end_unit = unit_of(end_row - 1) + 1;
  const std::size_t matrix_bytes = tensor.data.size() / tensor.matrices;
  std::atomic<std::uint64_t> next{unit_of(first_row)};
  std::atomic<bool> decoded{true};
  std::atomic<bool> fits{true};
  const auto work = [&] {
    std::vector<float> values(unit * tensor.cols);
    for (std::uint64_t u = next++; u < end_unit && decoded && fits;
         u = next++) {
      const std::uint64_t m = u / units;
      const std::uint64_t begin = u % units * unit;
      const std::uint64_t count = std::min(unit, tensor.rows - begin);
      const TensorFormatMatrix matrix{
          .data = tensor.data.data() + m * matrix_bytes,
          .rows = tensor.rows,
          .cols = tensor.cols,
          .sides = tensor.sides};
      if (!format.decode(matrix, begin, count, values.data())) {
        decoded = false;
        return;
      }
      const std::uint64_t base = m * tensor.rows + begin;
      for (std::uint64_t r = std::max(base, first_row);
           r < std::min(base + count, end_row); ++r) {
        const float* row = values.data() + (r - base) * tensor.cols;
        std::uint8_t* to = out + (r - first_row) * row_bytes;
        if (type == core::GgmlType::kF32) {
          std::memcpy(to, row, row_bytes);
        } else if (!EncodeQ8_0(row, to, tensor.cols)) {
          fits = false;
          return;
        }
      }
    }
  };
  const std::uint64_t steps = end_unit - next;
  std::vector<std::thread> pool;
  for (std::uint64_t i = 1; i < std::min<std::uint64_t>(threads, steps); ++i)
    pool.emplace_back(work);
  work();
  for (auto& thread : pool)
    thread.join();
  if (!decoded)
    error = "tensor " + tensor.name + " is not valid " + format.name + " data";
  else if (!fits)
    error = "tensor " + tensor.name + " has values Q8_0 cannot hold";
  return decoded && fits;
}

bool EncodeQ8_0(const float* values, std::uint8_t* out,
                std::size_t count) noexcept {
  constexpr std::size_t kBlock = 32;
  constexpr std::size_t kBlockBytes = 34;
  for (std::size_t b = 0; b < count / kBlock; ++b) {
    const float* x = values + b * kBlock;
    float amax = 0.0F;
    bool finite = true;
    for (std::size_t j = 0; j < kBlock; ++j) {
      finite = finite && std::isfinite(x[j]);
      amax = std::max(amax, std::fabs(x[j]));
    }
    const float scale = amax / 127.0F;
    const auto half = static_cast<_Float16>(scale);
    if (!finite || !std::isfinite(static_cast<float>(half)))
      return false;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* o = out + b * kBlockBytes;
    std::memcpy(o, &half, 2);
    auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
    for (std::size_t j = 0; j < kBlock; ++j)
      qs[j] = static_cast<std::int8_t>(std::lround(x[j] * inverse));
  }
  return true;
}

}  // namespace gufo::quant
