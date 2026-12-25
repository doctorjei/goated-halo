#include "src/runtime/quant/rotation_metadata.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <set>
#include <variant>

namespace gufo::quant {
namespace {

using core::GgmlType;
using core::GgufReader;

constexpr std::string_view kTensorsKey = "rotation.tensors";
constexpr std::string_view kTransformKey = "rotation.transform";
constexpr std::string_view kInputBlockKey = "rotation.input_block";
constexpr std::string_view kOutputBlockKey = "rotation.output_block";
constexpr std::string_view kInputSignsKey = "rotation.input_signs";
constexpr std::string_view kOutputSignsKey = "rotation.output_signs";
constexpr std::string_view kSharedWidthsKey = "rotation.shared_sign_widths";
constexpr std::string_view kSharedValuesKey = "rotation.shared_sign_values";
constexpr std::string_view kLookupInverseKey = "rotation.lookup_inverse";
constexpr std::string_view kKeys[] = {
    kRotationVersionKey, kTensorsKey,      kTransformKey,   kInputBlockKey,
    kOutputBlockKey,     kInputSignsKey,   kOutputSignsKey, kSharedWidthsKey,
    kSharedValuesKey,    kLookupInverseKey};

constexpr std::string_view kWalshHadamard =
    "normalized-sylvester-walsh-hadamard";
constexpr std::string_view kIdentitySigns = "identity";
constexpr std::string_view kSharedSigns = "shared";
constexpr std::uint16_t kF16ExponentMask = 0x7C00;  // all ones: inf or NaN

template<class T>
const std::vector<T>* Array(const GgufReader& reader, std::string_view key) {
  const auto* meta = reader.FindMetadata(key);
  return meta != nullptr && std::holds_alternative<std::vector<T>>(meta->value)
             ? &std::get<std::vector<T>>(meta->value)
             : nullptr;
}

struct Parser {
  const GgufReader& reader;
  std::string error{};
  /// The first record feature this build recognizes but cannot run yet.
  std::string unsupported{};

  bool Fail(const std::string& message) {
    error = message;
    return false;
  }

  void Unsupported(const std::string& message) {
    if (unsupported.empty())
      unsupported = message + ", which is not supported yet";
  }

  /// Shared sign table: widths > 0, distinct, one +-1 vector per width.
  bool SharedSigns() {
    if (reader.FindMetadata(kSharedWidthsKey) == nullptr &&
        reader.FindMetadata(kSharedValuesKey) == nullptr)
      return true;
    const auto* widths = Array<std::int64_t>(reader, kSharedWidthsKey);
    const auto* values = Array<std::int64_t>(reader, kSharedValuesKey);
    if (widths == nullptr || values == nullptr)
      return Fail(std::string(kSharedWidthsKey) + " and " +
                  std::string(kSharedValuesKey) +
                  " must both be arrays of signed integers");
    std::set<std::int64_t> seen;
    std::uint64_t total = 0;
    for (const auto width : *widths) {
      if (width <= 0 || !seen.insert(width).second)
        return Fail(std::string(kSharedWidthsKey) +
                    " must hold distinct positive widths");
      total += static_cast<std::uint64_t>(width);
    }
    if (total != values->size())
      return Fail(std::string(kSharedValuesKey) + " has " +
                  std::to_string(values->size()) +
                  " values, the widths add to " + std::to_string(total));
    for (const auto value : *values)
      if (value != 1 && value != -1)
        return Fail(std::string(kSharedValuesKey) +
                    " holds a value other than +-1");
    Unsupported("shared signs (" + std::string(kSharedWidthsKey) + ")");
    return true;
  }

  bool LookupInverse() {
    if (reader.FindMetadata(kLookupInverseKey) == nullptr)
      return true;
    const auto* names = Array<std::string_view>(reader, kLookupInverseKey);
    if (names == nullptr)
      return Fail(std::string(kLookupInverseKey) +
                  " must be an array of strings");
    for (const auto name : *names)
      if (reader.FindTensor(name) == nullptr)
        return Fail(std::string(kLookupInverseKey) + " names " +
                    std::string(name) + ", which is not in the file");
    Unsupported(std::string(kLookupInverseKey));
    return true;
  }

  /// The f16 diagonal tensor `name`: one dimension of `length` finite values
  /// (signs, or signs with a per-row scale folded in, as HT4 outputs).
  bool SignTensor(std::string_view name, std::uint64_t length,
                  const std::string& where) {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr)
      return Fail(where + " signs " + std::string(name) +
                  " are not in the file");
    if (info->type != GgmlType::kF16 || info->dimensions.size() != 1 ||
        info->dimensions[0] != length)
      return Fail(where + " signs " + std::string(name) + " must be f16 [" +
                  std::to_string(length) + "]");
    if (info->data == nullptr || info->size_bytes < 2 * length)
      return Fail(where + " signs " + std::string(name) + " are truncated");
    const auto* bytes = static_cast<const std::uint8_t*>(info->data);
    for (std::uint64_t i = 0; i < length; ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, bytes + 2 * i, sizeof(half));
      if ((half & kF16ExponentMask) == kF16ExponentMask)
        return Fail(where + " signs " + std::string(name) + "[" +
                    std::to_string(i) + "] is not finite");
    }
    return true;
  }

  /// One side of record `tensor`, rotating `length` elements.
  bool Side(const std::string& tensor, std::string_view side,
            std::uint64_t block, std::string_view signs, std::uint64_t length,
            RotationSide* out) {
    const std::string where = tensor + " " + std::string(side);
    if (block == 0) {
      if (!signs.empty())
        return Fail(where + " has block 0 but signs '" + std::string(signs) +
                    "'; a side that is not rotated takes empty signs");
      return true;
    }
    if (!std::has_single_bit(block) ||
        block > std::numeric_limits<std::uint32_t>::max())
      return Fail(where + " block " + std::to_string(block) +
                  " is not a power of two");
    if (length % block != 0)
      return Fail(where + " block " + std::to_string(block) +
                  " does not divide its length " + std::to_string(length));
    if (signs == kIdentitySigns || signs == kSharedSigns) {
      if (signs == kSharedSigns &&
          reader.FindMetadata(kSharedWidthsKey) == nullptr)
        return Fail(where + " takes shared signs, but the file has no " +
                    std::string(kSharedWidthsKey));
      Unsupported(where + " signs '" + std::string(signs) + "'");
    } else if (!SignTensor(signs, length, where)) {
      return false;
    }
    out->block = static_cast<std::uint32_t>(block);
    out->signs = std::string(signs);
    return true;
  }

  std::optional<RotationRecords> Read() {
    bool any = false;
    for (const auto key : kKeys)
      any = any || reader.FindMetadata(key) != nullptr;
    if (!any)
      return RotationRecords{};
    const auto* version_meta = reader.FindMetadata(kRotationVersionKey);
    const auto version = reader.GetMetadataUint32(kRotationVersionKey);
    if (version_meta == nullptr || !version.has_value() ||
        !std::holds_alternative<std::uint64_t>(version_meta->value)) {
      Fail("the file has rotation.* keys but no unsigned " +
           std::string(kRotationVersionKey));
      return std::nullopt;
    }
    if (*version != kRotationVersion) {
      Fail(std::string(kRotationVersionKey) + " " + std::to_string(*version) +
           " is unknown; this build reads version " +
           std::to_string(kRotationVersion));
      return std::nullopt;
    }
    const auto* tensors = Array<std::string_view>(reader, kTensorsKey);
    const auto* transforms = Array<std::string_view>(reader, kTransformKey);
    const auto* in_signs = Array<std::string_view>(reader, kInputSignsKey);
    const auto* out_signs = Array<std::string_view>(reader, kOutputSignsKey);
    const auto* in_blocks = Array<std::uint64_t>(reader, kInputBlockKey);
    const auto* out_blocks = Array<std::uint64_t>(reader, kOutputBlockKey);
    if (tensors == nullptr || tensors->empty()) {
      Fail(std::string(kTensorsKey) + " must be a non-empty array of strings");
      return std::nullopt;
    }
    const std::size_t n = tensors->size();
    for (const auto& [key, strings] : {std::pair{kTransformKey, transforms},
                                       {kInputSignsKey, in_signs},
                                       {kOutputSignsKey, out_signs}}) {
      if (strings == nullptr || strings->size() != n) {
        Fail(std::string(key) + " must be an array of " + std::to_string(n) +
             " strings, one per " + std::string(kTensorsKey) + " entry");
        return std::nullopt;
      }
    }
    for (const auto& [key, blocks] : {std::pair{kInputBlockKey, in_blocks},
                                      {kOutputBlockKey, out_blocks}}) {
      if (blocks == nullptr || blocks->size() != n) {
        Fail(std::string(key) + " must be an array of " + std::to_string(n) +
             " unsigned integers, one per " + std::string(kTensorsKey) +
             " entry");
        return std::nullopt;
      }
    }
    if (!SharedSigns() || !LookupInverse())
      return std::nullopt;

    RotationRecords records;
    for (std::size_t i = 0; i < n; ++i) {
      const std::string name((*tensors)[i]);
      const auto* info = reader.FindTensor(name);
      if (info == nullptr) {
        Fail(std::string(kTensorsKey) + " names " + name +
             ", which is not in the file");
        return std::nullopt;
      }
      if ((*transforms)[i] != kWalshHadamard) {
        Fail(name + " has unknown rotation transform '" +
             std::string((*transforms)[i]) + "'");
        return std::nullopt;
      }
      const auto& d = info->dimensions;
      const std::uint64_t cols = d.empty() ? 1 : d[0];
      const std::uint64_t rows = d.size() > 1 ? d[1] : 1;
      RotationRecord r;
      if (!Side(name, "input", (*in_blocks)[i], (*in_signs)[i], cols,
                &r.input) ||
          !Side(name, "output", (*out_blocks)[i], (*out_signs)[i], rows,
                &r.output))
        return std::nullopt;
      if ((*in_blocks)[i] == 0 && (*out_blocks)[i] == 0) {
        Fail(name + " has a rotation record that rotates neither side");
        return std::nullopt;
      }
      if ((*in_blocks)[i] == 0 || (*out_blocks)[i] == 0)
        Unsupported(name + " rotates only its " +
                    std::string((*in_blocks)[i] == 0 ? "output" : "input") +
                    " side");
      if (!records.emplace(name, std::move(r)).second) {
        Fail(name + " has more than one rotation record");
        return std::nullopt;
      }
    }
    if (!unsupported.empty()) {
      Fail(unsupported);
      return std::nullopt;
    }
    return records;
  }
};

}  // namespace

std::optional<RotationRecords> ReadRotationMetadata(
    const core::GgufReader& reader, std::string* error) {
  Parser parser{reader};
  auto records = parser.Read();
  if (!records.has_value() && error != nullptr)
    *error = "rotation metadata: " + parser.error;
  return records;
}

std::vector<std::string> Rotation128Signs(const core::GgufReader& file,
                                          const core::GgufTensorInfo& tensor) {
  constexpr std::uint32_t kBlock = 128;
  const auto records = ReadRotationMetadata(file);
  if (!records)
    return {};
  const auto record = records->find(tensor.name);
  if (record == records->end() || record->second.input.block != kBlock ||
      record->second.output.block != kBlock)
    return {};
  return {record->second.input.signs, record->second.output.signs};
}

}  // namespace gufo::quant
