#include "src/runtime/cache/checkpoint_schedule.hpp"

#include <atomic>
#include <limits>

namespace gufo::cache {
namespace {

constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

// Whether the gaps of `ages` without the one at `skip` (or with none
// skipped) all meet their caps.
bool HoldsWithout(std::span<const std::uint64_t> ages, int d,
                  std::size_t skip) noexcept {
  std::uint64_t previous = 0;
  std::size_t x = 0;
  for (std::size_t i = 0; i < ages.size(); ++i) {
    if (i == skip)
      continue;
    if (ages[i] <= previous)
      return false;
    if (ages[i] - previous > DoublingGapCap(++x, d))
      return false;
    previous = ages[i];
  }
  return true;
}

// INT_MIN: Gufo's own retention.
std::atomic<int> g_doubling{std::numeric_limits<int>::min()};

}  // namespace

void SetCheckpointDoubling(std::optional<CheckpointDoubling> setting) noexcept {
  g_doubling.store(setting ? setting->d : std::numeric_limits<int>::min(),
                   std::memory_order_relaxed);
}

std::optional<CheckpointDoubling> CheckpointDoublingSetting() noexcept {
  const int d = g_doubling.load(std::memory_order_relaxed);
  if (d == std::numeric_limits<int>::min())
    return std::nullopt;
  return CheckpointDoubling{d};
}

std::uint64_t DoublingGapCap(std::size_t x, int d) noexcept {
  if (d <= 0 || x == 0)
    return 1;
  const std::size_t exponent = (x - 1) / static_cast<std::size_t>(d);
  return exponent >= 63 ? kMax : std::uint64_t{1} << exponent;
}

std::uint64_t DoublingOffset(std::size_t x, int d) noexcept {
  std::uint64_t offset = 0;
  for (std::size_t i = 1; i <= x; ++i) {
    const std::uint64_t gap = DoublingGapCap(i, d);
    if (offset > kMax - gap)
      return kMax;
    offset += gap;
  }
  return offset;
}

bool DoublingHolds(std::span<const std::uint64_t> ages, int d) noexcept {
  return HoldsWithout(ages, d, ages.size());
}

std::optional<std::size_t> NextDoublingDrop(std::span<const std::uint64_t> ages,
                                            int d) noexcept {
  if (d <= CheckpointDoubling::kEveryTurn || ages.size() < 2)
    return std::nullopt;
  for (std::size_t i = 1; i < ages.size(); ++i)
    if (ages[i] <= ages[i - 1])
      return std::nullopt;
  for (std::size_t i = 0; i + 1 < ages.size(); ++i)
    if (HoldsWithout(ages, d, i))
      return i;
  return std::nullopt;
}

}  // namespace gufo::cache
