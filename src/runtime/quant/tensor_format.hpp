#ifndef GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

// Tensor formats core does not define. An extension registers how a format is
// laid out and how to decode it on the CPU; a model that finds a tensor it
// cannot read natively asks for the decoder and converts the rows to a type it
// runs. Formats are looked up when a file opens and when its weights load,
// never during inference.

/// One matrix of a tensor (a 3-D tensor holds several, back to back).
struct TensorFormatMatrix {
  const std::uint8_t* data{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  /// The side tensors `TensorFormat::sides` named, in its order.
  std::span<const std::span<const std::uint8_t>> sides;
};

/// Encoded bytes and the exact values they decode to.
struct TensorFormatGolden {
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::vector<std::uint8_t> data;
  std::vector<std::vector<std::uint8_t>> sides;
  std::vector<float> values;  ///< [rows][cols]
};

struct TensorFormat {
  /// The GGUF tensor type. It means this format only in a file whose metadata
  /// has `gufo.format.<id>` = `name`, so a type GGML assigns later is never
  /// read as an extension's.
  std::uint32_t id{};
  std::string name;
  /// Every `block_cols` weights of a row take `block_bytes` bytes of their
  /// matrix; a row is a whole number of blocks.
  std::uint32_t block_cols{};
  std::uint32_t block_bytes{};
  /// Rows that decode together, or zero when only a whole matrix does (its
  /// parts are not in row order, or its rows are mixed).
  std::uint32_t row_group{1};
  /// Names the other tensors of `file` that decoding `tensor` reads. Null:
  /// none.
  std::vector<std::string> (*sides)(const core::GgufReader& file,
                                    const core::GgufTensorInfo& tensor){};
  /// Writes rows [first_row, first_row + rows) as F32 to out[rows][cols]:
  /// whole row groups, or the whole matrix. Runs on several threads at once.
  /// False: the data is not valid.
  bool (*decode)(const TensorFormatMatrix& matrix, std::uint64_t first_row,
                 std::uint64_t rows, float* out) noexcept {};
  /// At least one; CheckTensorFormat decodes them.
  std::vector<TensorFormatGolden> golden;
};

/// Registers a format, or replaces the one with its id. Like the other
/// extension registrations this precedes any model load and is not
/// synchronized with lookups. Throws std::invalid_argument for an id core
/// defines or an incomplete description.
void RegisterTensorFormat(TensorFormat format);

/// The format of tensors of type `id` in `file`, or null when none is
/// registered or the file does not declare it. The pointer stays valid.
[[nodiscard]] const TensorFormat* FindTensorFormat(const core::GgufReader& file,
                                                   std::uint32_t id) noexcept;

/// Encoded bytes of a tensor of `elements` weights in rows of `cols`, or zero
/// when the format does not hold that shape.
[[nodiscard]] std::size_t TensorFormatBytes(const TensorFormat& format,
                                            std::uint64_t elements,
                                            std::uint64_t cols) noexcept;

/// Decodes every golden block of `format`, whole and by row group. Empty when
/// all values match bit for bit, else what differs.
[[nodiscard]] std::string CheckTensorFormat(const TensorFormat& format);

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
