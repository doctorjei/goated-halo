#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_CACHE_TYPE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_CACHE_TYPE_HPP_

#include <optional>
#include <string_view>

namespace gufo::models::qwen4exp {

/// How the attention layers store K and V rows (`--kv-cache-type`).
enum class KvCacheType {
  /// f16 values, the default.
  kF16,
  /// llama.cpp's q8_0 numerics (an f16 scale = largest magnitude / 127 and
  /// int8 codes per 32 values), about half of f16's memory.
  kQ8_0,
};

/// The type an option value names ("f16" or "q8_0"), or none.
inline std::optional<KvCacheType> ParseKvCacheType(std::string_view name) {
  if (name == "f16")
    return KvCacheType::kF16;
  if (name == "q8_0")
    return KvCacheType::kQ8_0;
  return std::nullopt;
}

inline std::string_view ToString(KvCacheType type) {
  return type == KvCacheType::kQ8_0 ? "q8_0" : "f16";
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_CACHE_TYPE_HPP_
