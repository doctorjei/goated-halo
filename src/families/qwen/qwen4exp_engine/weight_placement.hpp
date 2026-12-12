#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/options.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp {

/// Where the weights the kernels read live. kCopy uploads them into device
/// memory; kAuto reads the GGUF mapping in place where the tensor is used as
/// stored and its pages can be locked and registered, and copies the rest.
enum class WeightPlacement : std::uint8_t { kCopy, kAuto };

/// The value of --weights-placement ("copy" when absent), or nullopt with
/// `error` set for any other spelling.
[[nodiscard]] std::optional<WeightPlacement> ParseWeightPlacement(
    const ext::ParsedOptions& options, std::string* error);

/// Elements of one k-iteration of the quantized GEMM tier.
inline constexpr std::uint64_t kWholeRowElements = 256;

/// True when no kernel reads past the tensor's last byte. The quantized GEMM
/// tier reads whole 256-element k-iterations, so the last row of a tensor
/// whose rows are not whole iterations over-reads past its end; a copy
/// carries a zeroed tail for that, the file mapping has the next tensor's
/// bytes there, so such a tensor is read in place through a view of its own
/// with a zeroed tail.
[[nodiscard]] constexpr bool ReadsWithinTensor(const TensorRef& t) noexcept {
  return t.cols % kWholeRowElements == 0;
}

/// Why a tensor is or is not read in place, by bytes stored in the file.
enum class PlacementClass : std::uint8_t {
  kInPlace,
  /// Its range could not be locked or registered (the shard line says why).
  kRangeRefused,
  /// Rows are not whole k-iterations (ReadsWithinTensor) and its view with
  /// a zeroed tail could not be mapped, locked or registered.
  kPartialRows,
  kUnaligned,
  /// Re-encoded, widened, narrowed, expanded or split at load.
  kReencoded,
  /// Stacked parts that are not adjacent in the file.
  kStackSplit,
  /// Host memory a weight source prepared, or an encoded format.
  kHost,
  kCount,
};

[[nodiscard]] const char* DescribePlacementClass(PlacementClass c) noexcept;

/// File bytes and tensors per PlacementClass.
struct PlacementTally {
  static constexpr auto kClasses =
      static_cast<std::size_t>(PlacementClass::kCount);
  std::array<std::uint64_t, kClasses> bytes{};
  std::array<std::uint32_t, kClasses> tensors{};

  void Add(PlacementClass c, std::uint64_t size) noexcept {
    bytes[static_cast<std::size_t>(c)] += size;
    ++tensors[static_cast<std::size_t>(c)];
  }
  /// One line: in place, then each copied class with bytes.
  [[nodiscard]] std::string Format() const;
};

/// Host addresses [begin, end) inside one mapped shard.
struct ShardRange {
  std::uint32_t shard{0};
  std::uintptr_t begin{0};
  std::uintptr_t end{0};
};

/// Rounds the ranges out to `page` (a power of two) and merges those of one
/// shard that overlap, share a page or lie at most `max_gap` bytes apart, so
/// no two results share a page (each is locked and registered on its own).
/// Sorted by shard, then address.
[[nodiscard]] std::vector<ShardRange> MergeShardRanges(
    std::vector<ShardRange> ranges, std::size_t page, std::size_t max_gap);

/// Index of the range in `ranges` (MergeShardRanges output) holding all of
/// [begin, end) of `shard`, or nullopt.
[[nodiscard]] std::optional<std::size_t> FindShardRange(
    std::span<const ShardRange> ranges, std::uint32_t shard,
    std::uintptr_t begin, std::uintptr_t end) noexcept;

}  // namespace gufo::models::qwen4exp
