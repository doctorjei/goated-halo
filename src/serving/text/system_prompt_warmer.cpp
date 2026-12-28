#include "src/serving/text/system_prompt_warmer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>

#include "src/platform/os/fs.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

constexpr std::array<char, 8> kMagic = {'G', 'U', 'F', 'O', 'W', 'S', 'P', '1'};

void PutU32(std::string& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

std::uint32_t GetU32(const unsigned char* p) {
  return p[0] | (p[1] << 8) | (p[2] << 16) | (std::uint32_t(p[3]) << 24);
}

std::string Hex64(std::string_view text) {  // FNV-1a
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (const char c : text)
    h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i, h >>= 4)
    out[i] = "0123456789abcdef"[h & 15];
  return out;
}

}  // namespace

std::unique_ptr<SystemPromptWarmer> SystemPromptWarmer::Create(
    std::string_view setting, const std::filesystem::path& cache_disk,
    std::string_view model_id) {
  if (setting == "off")
    return nullptr;
  if (!setting.empty() && setting != "auto")
    return std::make_unique<SystemPromptWarmer>(std::filesystem::path(setting),
                                                false);
  auto base = cache_disk;
  if (base.empty()) {
    const auto user = platform::UserCacheDirectory();
    if (user.empty())
      return nullptr;
    base = user / "gufo";
  }
  return std::make_unique<SystemPromptWarmer>(
      base / "warm-system" / (Hex64(model_id) + ".tokens"), true);
}

SystemPromptWarmer::SystemPromptWarmer(std::filesystem::path path, bool replace)
    : path_(std::move(path)), replace_(replace) {
  saved_ = Load();
}

void SystemPromptWarmer::Capture(std::span<const std::uint32_t> prompt,
                                 std::size_t end) {
  if (end < kMinTokens || end > prompt.size())
    return;
  const auto block = prompt.first(end);
  const std::lock_guard<std::mutex> lock(mutex_);
  if (std::ranges::equal(block, saved_) || (!replace_ && !saved_.empty()))
    return;
  std::error_code ec;
  if (!replace_ && std::filesystem::exists(path_, ec))
    return;
  std::string data(kMagic.begin(), kMagic.end());
  PutU32(data, static_cast<std::uint32_t>(block.size()));
  for (const auto token : block)
    PutU32(data, token);
  // A complete file or none: write a sibling, then rename over the old one.
  std::filesystem::create_directories(path_.parent_path(), ec);
  auto tmp = path_;
  tmp += ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out.write(data.data(), static_cast<std::streamsize>(data.size()))) {
      Logger::Warn("cache",
                   "event=system_prompt_save_failed path=" + tmp.string());
      return;
    }
  }
  std::filesystem::rename(tmp, path_, ec);
  if (ec) {
    Logger::Warn("cache", "event=system_prompt_save_failed path=" +
                              path_.string() + " error=" + ec.message());
    return;
  }
  saved_.assign(block.begin(), block.end());
  Logger::Info("cache", "event=system_prompt_saved tokens=" +
                            std::to_string(block.size()));
}

std::vector<std::uint32_t> SystemPromptWarmer::Load() const {
  std::ifstream in(path_, std::ios::binary);
  const std::string data((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const auto* p = reinterpret_cast<const unsigned char*>(data.data());
  if (data.size() < 12 || std::memcmp(p, kMagic.data(), kMagic.size()) != 0)
    return {};
  const std::size_t n = GetU32(p + 8);
  if (data.size() != 12 + 4 * n)
    return {};
  std::vector<std::uint32_t> tokens(n);
  for (std::size_t i = 0; i < n; ++i)
    tokens[i] = GetU32(p + 12 + 4 * i);
  return tokens;
}

}  // namespace gufo::server
