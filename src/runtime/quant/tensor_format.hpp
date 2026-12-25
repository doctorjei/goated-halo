#ifndef GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

// Tensor formats a model does not have to know. An extension, or Gufo for a
// GGML type, registers how a format is laid out and how to decode it on the
// CPU; a model that finds a tensor it cannot read natively asks for the decoder
// and converts the rows to a type it runs. Formats are looked up when a file
// opens and when its weights load, never during inference.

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
  /// `id` is the one GGML assigned to this very format, which files use
  /// without declaring it.
  bool ggml_id{false};
  /// Every `block_cols` weights of a row take `block_bytes` bytes of their
  /// matrix; a row is a whole number of blocks, after which `tail_cols` more
  /// weights may take `tail_bytes` (zero: they may not).
  std::uint32_t block_cols{};
  std::uint32_t block_bytes{};
  std::uint32_t tail_cols{0};
  std::uint32_t tail_bytes{0};
  /// Rows that decode together, or zero when only a whole matrix does (its
  /// parts are not in row order, or its rows are mixed).
  std::uint32_t row_group{1};
  /// Not zero: a matrix is stored rotated on both sides in blocks of this many
  /// weights, so each tensor needs a rotation.* record (rotation_metadata.hpp).
  /// `decode` undoes the rotation; a kernel that runs the bytes as stored
  /// applies it to its input and output.
  std::uint32_t rotation_block{0};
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
/// synchronized with lookups. Throws std::invalid_argument for an incomplete
/// description, or one that differs from core's for a type core defines.
void RegisterTensorFormat(TensorFormat format);

/// The format of tensors of type `id` in `file`, or null when none is
/// registered, or the file does not declare one whose id is not GGML's. The
/// pointer stays valid.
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

/// A tensor stored in a registered format: what its rows are converted from.
/// The bytes stay in the file's mapping.
struct FormattedTensor {
  const TensorFormat* format{};
  std::string name;
  std::span<const std::uint8_t> data;
  std::uint64_t cols{};
  std::uint64_t rows{};  ///< Per matrix.
  std::uint64_t matrices{1};
  std::vector<std::span<const std::uint8_t>> sides;
  /// Where `data` is: the mapped region of the file, and the offset in it.
  std::uint32_t region{0};
  std::uint64_t offset{0};
};

/// Looks up the format of `tensor` and the side tensors it decodes with. Null
/// with `error` empty when the file declares no registered format for its
/// type, else null with what is wrong with the tensor.
[[nodiscard]] std::shared_ptr<const FormattedTensor> BindFormattedTensor(
    const core::GgufReader& file, const core::GgufTensorInfo& tensor,
    std::string& error);

/// Writes rows [first_row, first_row + rows), counted through all matrices, as
/// Q8_0 or F32 rows to `out`, on up to `threads` threads. False with `error`
/// when the data does not decode, or decodes to a value `type` cannot hold.
[[nodiscard]] bool ConvertRows(const FormattedTensor& tensor,
                               core::GgmlType type, std::uint64_t first_row,
                               std::uint64_t rows, std::uint8_t* out,
                               std::size_t threads, std::string& error);

/// Encodes `count` values (whole 32-value blocks) as Q8_0. False when a block
/// has a value that is not finite or a scale F16 cannot hold.
bool EncodeQ8_0(const float* values, std::uint8_t* out,
                std::size_t count) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
