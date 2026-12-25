#ifndef GUFO_RUNTIME_QUANT_ROTATION_METADATA_HPP_
#define GUFO_RUNTIME_QUANT_ROTATION_METADATA_HPP_

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

// Model-neutral rotation metadata (`rotation.*`). A rotated tensor stores
// S = R_out * W * R_in instead of the weight W, with R = H_b * D: D a +-1
// sign vector, H_b the normalized Sylvester-Walsh-Hadamard transform applied
// in blocks of b. The input side rotates along the row length (ne[0]), the
// output side along the rows (ne[1]); a 3-D expert tensor rotates each
// expert's matrix with the same record. The keys are parallel arrays with
// one entry per rotated tensor:
//
//   rotation.version                     u32, 1
//   rotation.tensors                     [string] full tensor names
//   rotation.transform                   [string] per record
//   rotation.input_block, output_block   [u32] power of two; 0 = side absent
//   rotation.input_signs, output_signs   [string] "identity", "shared" or
//                                        the name of an f16 sign tensor
//   rotation.shared_sign_widths, shared_sign_values   [i32] shared signs
//   rotation.lookup_inverse              [string] row-lookup tables stored
//                                        rotated
//
// This build reads records that rotate both sides with signs in tensors.
// Identity and shared signs, one-sided records and lookup_inverse are
// recognized and refused as not supported yet.

inline constexpr std::uint32_t kRotationVersion = 1;
inline constexpr std::string_view kRotationVersionKey = "rotation.version";

enum class RotationTransform : std::uint8_t {
  /// "normalized-sylvester-walsh-hadamard" (llama.cpp's name).
  kWalshHadamard,
};

/// One side of a rotated tensor.
struct RotationSide {
  std::uint32_t block{0};  ///< H_b block size, a power of two.
  std::string signs;       ///< The f16 tensor holding D, one entry per element
                           ///< of the side.
};

struct RotationRecord {
  RotationTransform transform{RotationTransform::kWalshHadamard};
  RotationSide input;   ///< Along the row length (ne[0]).
  RotationSide output;  ///< Along the rows (ne[1]).
};

/// Rotation records by full tensor name.
using RotationRecords = std::map<std::string, RotationRecord, std::less<>>;

/// The file's rotation records, empty when it has no `rotation.*` keys.
/// Validates every record against the file's tensors, sign values included;
/// anything unknown, malformed or not supported yet is refused (nullopt and
/// `error`), never skipped.
[[nodiscard]] std::optional<RotationRecords> ReadRotationMetadata(
    const core::GgufReader& reader, std::string* error = nullptr);

/// The input and output signs of a tensor rotated in blocks of 128 on both
/// sides (TensorFormat::sides); empty for another tensor.
[[nodiscard]] std::vector<std::string> Rotation128Signs(
    const core::GgufReader& file, const core::GgufTensorInfo& tensor);

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_ROTATION_METADATA_HPP_
