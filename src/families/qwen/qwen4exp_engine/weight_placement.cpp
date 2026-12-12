#include "src/families/qwen/qwen4exp_engine/weight_placement.hpp"

#include <algorithm>
#include <cstdio>

namespace gufo::models::qwen4exp {

std::optional<WeightPlacement> ParseWeightPlacement(
    const ext::ParsedOptions& options, std::string* error) {
  const auto* value =
      ext::FindOption<std::string>(options, "--weights-placement");
  if (value == nullptr || *value == "copy")
    return WeightPlacement::kCopy;
  if (*value == "auto")
    return WeightPlacement::kAuto;
  if (error != nullptr)
    *error = "--weights-placement must be auto or copy, not " + *value;
  return std::nullopt;
}

const char* DescribePlacementClass(PlacementClass c) noexcept {
  switch (c) {
    case PlacementClass::kInPlace:
      return "in place";
    case PlacementClass::kRangeRefused:
      return "range not locked or registered";
    case PlacementClass::kPartialRows:
      return "zero-tailed view not mapped, locked or registered";
    case PlacementClass::kUnaligned:
      return "unaligned";
    case PlacementClass::kReencoded:
      return "re-encoded";
    case PlacementClass::kStackSplit:
      return "stack parts not adjacent";
    case PlacementClass::kHost:
      return "host or encoded";
    case PlacementClass::kCount:
      break;
  }
  return "unknown";
}

std::string PlacementTally::Format() const {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  std::uint64_t copied = 0;
  for (std::size_t c = 1; c < kClasses; ++c)
    copied += bytes[c];
  char line[160];
  std::snprintf(line, sizeof(line),
                "%.3f GiB in place (%u tensors), %.3f GiB copied",
                static_cast<double>(bytes[0]) / kGib, tensors[0],
                static_cast<double>(copied) / kGib);
  std::string out = line;
  for (std::size_t c = 1; c < kClasses; ++c) {
    if (tensors[c] == 0)
      continue;
    std::snprintf(line, sizeof(line), "%s %s %.3f GiB (%u)",
                  out.back() == 'd' ? ":" : ";",
                  DescribePlacementClass(static_cast<PlacementClass>(c)),
                  static_cast<double>(bytes[c]) / kGib, tensors[c]);
    out += line;
  }
  return out;
}

std::vector<ShardRange> MergeShardRanges(std::vector<ShardRange> ranges,
                                         std::size_t page,
                                         std::size_t max_gap) {
  const std::uintptr_t mask = page - 1;
  std::erase_if(ranges, [](const ShardRange& r) { return r.end <= r.begin; });
  for (auto& r : ranges) {
    r.begin &= ~mask;
    r.end = (r.end + mask) & ~mask;
  }
  std::ranges::sort(ranges, [](const ShardRange& a, const ShardRange& b) {
    return a.shard != b.shard ? a.shard < b.shard : a.begin < b.begin;
  });
  std::vector<ShardRange> merged;
  for (const auto& r : ranges) {
    if (!merged.empty() && merged.back().shard == r.shard &&
        r.begin <= merged.back().end + max_gap) {
      merged.back().end = std::max(merged.back().end, r.end);
      continue;
    }
    merged.push_back(r);
  }
  return merged;
}

std::optional<std::size_t> FindShardRange(std::span<const ShardRange> ranges,
                                          std::uint32_t shard,
                                          std::uintptr_t begin,
                                          std::uintptr_t end) noexcept {
  const auto it = std::ranges::upper_bound(
      ranges, std::pair{shard, begin}, {},
      [](const ShardRange& r) { return std::pair{r.shard, r.begin}; });
  if (it == ranges.begin())
    return std::nullopt;
  const auto& r = *(it - 1);
  if (r.shard != shard || begin < r.begin || end > r.end)
    return std::nullopt;
  return static_cast<std::size_t>(it - 1 - ranges.begin());
}

}  // namespace gufo::models::qwen4exp
