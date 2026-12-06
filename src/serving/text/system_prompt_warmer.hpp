#ifndef GUFO_SERVING_TEXT_SYSTEM_PROMPT_WARMER_HPP_
#define GUFO_SERVING_TEXT_SYSTEM_PROMPT_WARMER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

namespace gufo::server {

/// Remembers the leading system block of chat prompts as a token file
/// (docs/internal/warm-system-prompt.md) so `gufo serve` can prefill it at
/// startup (`--warm-system-prompt`).
class SystemPromptWarmer {
public:
  /// Shortest block kept, as for the runner pool's system checkpoint.
  static constexpr std::size_t kMinTokens = 1024;

  /// `setting`: empty or `auto` (one file per model under `cache_disk`, else
  /// the user cache directory), `off` (null), or a file path, which capture
  /// writes only while it is missing.
  static std::unique_ptr<SystemPromptWarmer> Create(
      std::string_view setting, const std::filesystem::path& cache_disk,
      std::string_view model_id);

  SystemPromptWarmer(std::filesystem::path path, bool replace);

  /// Saves prompt[0, end) when it is at least kMinTokens long and differs
  /// from the saved block; the newest block replaces the file.
  void Capture(std::span<const std::uint32_t> prompt, std::size_t end);

  /// The saved block; empty when there is none or the file is not valid.
  [[nodiscard]] std::vector<std::uint32_t> Load() const;

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  const std::filesystem::path path_;
  const bool replace_;
  std::mutex mutex_;
  std::vector<std::uint32_t> saved_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_SYSTEM_PROMPT_WARMER_HPP_
