#ifndef GUFO_CORE_HIP_IN_PLACE_WEIGHTS_HPP_
#define GUFO_CORE_HIP_IN_PLACE_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>

#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/page_lock.hpp"

namespace gufo::hip {

/// Why a file view is not read in place. Every reason other than kNone means
/// the caller copies the weights, as it would without in-place reading.
enum class InPlaceRefusal : std::uint8_t {
  kNone,
  /// HIP lacks coarse-grained host registration; fine-grained reads cost
  /// 2-3 % on cached and matrix-vector reads, so copying is better.
  kNoCoarseGrained,
  /// A discrete device would read host pages over the bus.
  kNotIntegrated,
  /// Network or user-space filesystems can drop cached pages at any time;
  /// Windows HIP rejects registering file views at all.
  kFileNotLocal,
  kReadFailed,
  /// Locking the pages would leave less than the host reserve available.
  kBelowFloor,
  /// RLIMIT_MEMLOCK (or the OS) refused the lock. Unlocked registered pages
  /// could be reclaimed under memory pressure, stalling every GPU queue of
  /// the process while the driver restores the mapping.
  kLockRefused,
  kRegisterFailed,
};

[[nodiscard]] const char* DescribeInPlaceRefusal(
    InPlaceRefusal reason) noexcept;

/// Makes a read-only file mapping GPU-readable where it lies, instead of a
/// copy in device memory. On integrated GPUs both are the same DRAM; the pages
/// are locked so reclaim keeps them, and registered coarse-grained in
/// kChunkBytes pieces so a driver revalidation walks at most one chunk.
/// Compaction can still migrate locked pages, which stalls the GPU queues
/// while the mapping is restored. The mapping must outlive the registration,
/// and its file must not be rewritten in place while registered: replace
/// model files by rename. Synchronize every reader before Reset() or
/// destruction.
class InPlaceWeights {
public:
  static constexpr std::size_t kChunkBytes = std::size_t{1} << 30;

  /// The page size Register() rounds ranges out to.
  [[nodiscard]] static std::size_t PageBytes() noexcept;

  InPlaceWeights() = default;
  ~InPlaceWeights();
  InPlaceWeights(InPlaceWeights&& other) noexcept;
  InPlaceWeights& operator=(InPlaceWeights&& other) noexcept;
  InPlaceWeights(const InPlaceWeights&) = delete;
  InPlaceWeights& operator=(const InPlaceWeights&) = delete;

  /// Locks, faults in and registers the pages covering [data, data + bytes)
  /// of a mapping of `file`. On any refusal nothing stays locked or
  /// registered.
  [[nodiscard]] InPlaceRefusal Register(const void* data, std::size_t bytes,
                                        platform::PlatformFile file);

  /// As Register(), for [offset, offset + bytes) of `file` followed by at
  /// least `zero_bytes` zero bytes the device may read past the range: a
  /// platform::ZeroTailedView this object owns, which copies at most the
  /// range's last page.
  [[nodiscard]] InPlaceRefusal RegisterZeroTailed(platform::PlatformFile file,
                                                  std::uint64_t offset,
                                                  std::size_t bytes,
                                                  std::size_t zero_bytes);

  /// Device address of `data` from Register(); null when not registered.
  [[nodiscard]] void* DeviceData() const noexcept { return device_data_; }
  [[nodiscard]] std::size_t LockedBytes() const noexcept { return span_bytes_; }

  void Reset() noexcept;

private:
  /// Locks, faults in and registers the page-aligned [begin, begin + bytes),
  /// with a registration boundary at `split` bytes when nonzero.
  [[nodiscard]] InPlaceRefusal LockAndRegister(std::uintptr_t begin,
                                               std::size_t bytes,
                                               std::size_t split);

  std::uintptr_t span_begin_{0};
  std::size_t span_bytes_{0};
  std::size_t registered_chunks_{0};
  void* device_data_{nullptr};
  platform::ZeroTailedView view_{};
};

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_IN_PLACE_WEIGHTS_HPP_
