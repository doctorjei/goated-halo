#include "src/runtime/quant/tensor_format.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/formats/gguf/cpp/tensor_sizer.hpp"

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
  if (core::ToString(static_cast<core::GgmlType>(format.id)) != "UNKNOWN")
    fail("has the id of a type core defines");
  if (format.block_cols == 0 || format.block_bytes == 0)
    fail("needs a block size");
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
  std::array<char, 32> key{};
  constexpr std::string_view kPrefix = "gufo.format.";
  char* digits = std::ranges::copy(kPrefix, key.data()).out;
  const char* end = std::to_chars(digits, key.data() + key.size(), id).ptr;
  const auto name = file.GetMetadataString({key.data(), end});
  return name && *name == format->name ? &*format : nullptr;
}

std::size_t TensorFormatBytes(const TensorFormat& format,
                              std::uint64_t elements,
                              std::uint64_t cols) noexcept {
  if (cols == 0 || elements == 0 || cols % format.block_cols != 0 ||
      elements % cols != 0)
    return 0;
  if (format.row_group > 1 && elements / cols % format.row_group != 0)
    return 0;
  const std::uint64_t blocks = elements / format.block_cols;
  if (blocks > std::numeric_limits<std::size_t>::max() / format.block_bytes)
    return 0;
  return static_cast<std::size_t>(blocks) * format.block_bytes;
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

}  // namespace gufo::quant
