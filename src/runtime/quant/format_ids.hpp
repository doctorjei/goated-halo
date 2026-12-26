#ifndef GUFO_RUNTIME_QUANT_FORMAT_IDS_HPP_
#define GUFO_RUNTIME_QUANT_FORMAT_IDS_HPP_

#include <cstdint>
#include <string>

namespace gufo::quant {

// GGUF tensor types of this project's formats: a code in the low byte and a
// subcode in the high byte, whose high nibble is the bits per value and whose
// low nibble is the log2 of the weights per group (0 without groups). A type
// without a decoder is reserved, and files that use it are refused. A file
// also declares each type it uses by name (tensor_format.hpp).
inline constexpr std::uint32_t kGoatStream = 128;  ///< Goat in slabs.
inline constexpr std::uint32_t kGoatGroup = 129;   ///< Goat not in slabs.
inline constexpr std::uint32_t kExl3 = 132;        ///< EXL3, mul1 codebook.

[[nodiscard]] constexpr std::uint32_t FormatId(
    std::uint32_t code, std::uint32_t bits,
    std::uint32_t log2_group = 0) noexcept {
  return code | log2_group << 8 | bits << 12;
}

/// The bits per value of type `id`.
[[nodiscard]] constexpr std::uint32_t FormatBits(std::uint32_t id) noexcept {
  return id >> 12;
}

inline constexpr std::uint32_t kI4r7s = 128;  ///< Until that format goes.
inline constexpr std::uint32_t kGoat3s5 = FormatId(kGoatStream, 3, 5);
inline constexpr std::uint32_t kGoat4s5 = FormatId(kGoatStream, 4, 5);
inline constexpr std::uint32_t kGoat4s6 = FormatId(kGoatStream, 4, 6);
inline constexpr std::uint32_t kGoat4s7 = FormatId(kGoatStream, 4, 7);
inline constexpr std::uint32_t kExl3b5 = FormatId(kExl3, 5);

/// The name of type `id` (Goat4s7, Goat4g7, EXL3-5b), or empty when it has no
/// subcode or another code.
[[nodiscard]] inline std::string FormatIdName(std::uint32_t id) {
  const std::uint32_t code = id & 0xFF;
  const std::string bits = std::to_string(FormatBits(id));
  const std::string group = std::to_string(id >> 8 & 0xF);
  if (id >> 8 == 0 || id >> 16 != 0)
    return {};
  if (code == kGoatStream)
    return "Goat" + bits + "s" + group;
  if (code == kGoatGroup)
    return "Goat" + bits + "g" + group;
  return code == kExl3 ? "EXL3-" + bits + "b" : std::string{};
}

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_FORMAT_IDS_HPP_
