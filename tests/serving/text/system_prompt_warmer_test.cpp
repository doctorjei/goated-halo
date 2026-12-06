#include "src/serving/text/system_prompt_warmer.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using gufo::server::SystemPromptWarmer;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

std::vector<std::uint32_t> Prompt(std::size_t n, std::uint32_t first) {
  std::vector<std::uint32_t> v(n);
  std::iota(v.begin(), v.end(), first);
  return v;
}

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("warm-system-test-" + std::to_string(std::rand()));
  std::filesystem::remove_all(dir);
  const auto block = SystemPromptWarmer::kMinTokens;

  // auto: one file per model under the disk cache; the newest block wins.
  auto warmer = SystemPromptWarmer::Create("auto", dir, "model-a");
  Expect(warmer != nullptr && warmer->Load().empty(), "starts empty");
  const auto a = Prompt(block + 50, 7);
  warmer->Capture(a, block - 1);
  Expect(warmer->Load().empty(), "short block is not saved");
  warmer->Capture(a, block + 10);
  Expect(warmer->Load() ==
             std::vector<std::uint32_t>(a.begin(), a.begin() + block + 10),
         "block saved");
  const auto b = Prompt(block, 99);
  warmer->Capture(b, block);
  Expect(warmer->Load() == b, "newest block replaces the file");
  Expect(SystemPromptWarmer::Create("", dir, "model-b")->Load().empty(),
         "other model has its own file");
  Expect(SystemPromptWarmer::Create("auto", dir, "model-a")->Load() == b,
         "survives a restart");
  Expect(SystemPromptWarmer::Create("off", dir, "model-a") == nullptr, "off");

  // FILE: written while missing, never replaced.
  const auto file = dir / "fixed.tokens";
  auto fixed = SystemPromptWarmer::Create(file.string(), {}, "model-a");
  fixed->Capture(a, block);
  fixed->Capture(b, block);
  Expect(
      fixed->Load() == std::vector<std::uint32_t>(a.begin(), a.begin() + block),
      "fixed file keeps its first block");

  // A truncated file is ignored.
  std::filesystem::resize_file(file, std::filesystem::file_size(file) - 2);
  Expect(fixed->Load().empty(), "truncated file is ignored");

  std::filesystem::remove_all(dir);
  std::cout << "system prompt warmer checks passed\n";
  return 0;
}
