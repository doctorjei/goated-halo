#include "src/runtime/hip/in_place_weights.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <exception>
#include <utility>

#include "src/platform/os/os_info.hpp"
#include "src/platform/os/page_lock.hpp"
#include "src/platform/os/prefault.hpp"
#include "src/runtime/mem/ledger.hpp"

namespace gufo::hip {
namespace {

/// Registration chunks of [0, bytes): kChunkBytes pieces of [0, split), then
/// of [split, bytes); a zero split is no boundary.
template<typename Visit>
bool ForEachChunk(std::size_t bytes, std::size_t split, Visit&& visit) {
  const auto pieces = [&](std::size_t from, std::size_t to) {
    for (std::size_t offset = from; offset < to;
         offset += InPlaceWeights::kChunkBytes) {
      if (!visit(offset, std::min(InPlaceWeights::kChunkBytes, to - offset)))
        return false;
    }
    return true;
  };
  return split == 0 || split >= bytes
             ? pieces(0, bytes)
             : pieces(0, split) && pieces(split, bytes);
}

void UnregisterChunks(std::uintptr_t begin, std::size_t bytes,
                      std::size_t split, std::size_t chunks) noexcept {
  std::size_t done = 0;
  (void)ForEachChunk(bytes, split, [&](std::size_t offset, std::size_t) {
    if (done == chunks)
      return false;
    (void)hipHostUnregister(reinterpret_cast<void*>(begin + offset));
    ++done;
    return true;
  });
}

}  // namespace

const char* DescribeInPlaceRefusal(InPlaceRefusal reason) noexcept {
  switch (reason) {
    case InPlaceRefusal::kNone:
      return "in place";
    case InPlaceRefusal::kNoCoarseGrained:
      return "HIP has no coarse-grained host registration";
    case InPlaceRefusal::kNotIntegrated:
      return "the GPU is not integrated";
    case InPlaceRefusal::kFileNotLocal:
      return "the file is not on a local filesystem, or the platform cannot "
             "register file views";
    case InPlaceRefusal::kReadFailed:
      return "the file could not be read";
    case InPlaceRefusal::kBelowFloor:
      return "locking would leave less than the host reserve available";
    case InPlaceRefusal::kLockRefused:
      return "the pages could not be locked; raise the memlock limit "
             "(LimitMEMLOCK=infinity, limits.conf memlock, or CAP_IPC_LOCK)";
    case InPlaceRefusal::kRegisterFailed:
      return "HIP refused to register the pages";
  }
  return "unknown";
}

std::size_t InPlaceWeights::PageBytes() noexcept {
  return platform::PageSizeBytes();
}

InPlaceWeights::~InPlaceWeights() {
  Reset();
}

InPlaceWeights::InPlaceWeights(InPlaceWeights&& other) noexcept
    : span_begin_(std::exchange(other.span_begin_, 0)),
      span_bytes_(std::exchange(other.span_bytes_, 0)),
      registered_chunks_(std::exchange(other.registered_chunks_, 0)),
      device_data_(std::exchange(other.device_data_, nullptr)),
      view_(std::exchange(other.view_, {})) {}

InPlaceWeights& InPlaceWeights::operator=(InPlaceWeights&& other) noexcept {
  if (this != &other) {
    Reset();
    span_begin_ = std::exchange(other.span_begin_, 0);
    span_bytes_ = std::exchange(other.span_bytes_, 0);
    registered_chunks_ = std::exchange(other.registered_chunks_, 0);
    device_data_ = std::exchange(other.device_data_, nullptr);
    view_ = std::exchange(other.view_, {});
  }
  return *this;
}

void InPlaceWeights::Reset() noexcept {
  if (span_bytes_ != 0) {
    UnregisterChunks(span_begin_, span_bytes_, view_.file_bytes,
                     registered_chunks_);
    platform::UnlockMappedPages(reinterpret_cast<const void*>(span_begin_),
                                span_bytes_);
  }
  platform::UnmapZeroTailedView(view_);
  view_ = {};
  span_begin_ = 0;
  span_bytes_ = 0;
  registered_chunks_ = 0;
  device_data_ = nullptr;
}

InPlaceRefusal InPlaceWeights::Register(const void* data, std::size_t bytes,
                                        platform::PlatformFile file) {
  Reset();
#if !defined(hipExtHostRegisterCoarseGrained)
  static_cast<void>(data);
  static_cast<void>(bytes);
  static_cast<void>(file);
  return InPlaceRefusal::kNoCoarseGrained;
#else
  if (!platform::IsLocalFile(file))
    return InPlaceRefusal::kFileNotLocal;
  const auto span =
      platform::PageAlignedSpan(data, bytes, platform::PageSizeBytes());
  if (span.bytes == 0)
    return InPlaceRefusal::kReadFailed;
  const auto refusal = LockAndRegister(span.begin, span.bytes, 0);
  if (refusal == InPlaceRefusal::kNone)
    device_data_ = static_cast<std::uint8_t*>(device_data_) +
                   (reinterpret_cast<std::uintptr_t>(data) - span.begin);
  return refusal;
#endif
}

InPlaceRefusal InPlaceWeights::RegisterZeroTailed(platform::PlatformFile file,
                                                  std::uint64_t offset,
                                                  std::size_t bytes,
                                                  std::size_t zero_bytes) {
  Reset();
#if !defined(hipExtHostRegisterCoarseGrained)
  static_cast<void>(file);
  static_cast<void>(offset);
  static_cast<void>(bytes);
  static_cast<void>(zero_bytes);
  return InPlaceRefusal::kNoCoarseGrained;
#else
  if (!platform::IsLocalFile(file))
    return InPlaceRefusal::kFileNotLocal;
  platform::ZeroTailedView view;
  if (platform::MapZeroTailedView(file, offset, bytes, zero_bytes, &view) != 0)
    return InPlaceRefusal::kReadFailed;
  view_ = view;
  // Each registration covers either file pages or private pages, never both.
  const auto refusal = LockAndRegister(view.begin, view.bytes, view.file_bytes);
  if (refusal != InPlaceRefusal::kNone) {
    Reset();
    return refusal;
  }
  device_data_ =
      static_cast<std::uint8_t*>(device_data_) + (view.data - view.begin);
  return InPlaceRefusal::kNone;
#endif
}

InPlaceRefusal InPlaceWeights::LockAndRegister(std::uintptr_t begin,
                                               std::size_t bytes,
                                               std::size_t split) {
#if !defined(hipExtHostRegisterCoarseGrained)
  static_cast<void>(begin);
  static_cast<void>(bytes);
  static_cast<void>(split);
  return InPlaceRefusal::kNoCoarseGrained;
#else
  int device = 0;
  int integrated = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                            device) != hipSuccess ||
      integrated == 0) {
    (void)hipGetLastError();
    return InPlaceRefusal::kNotIntegrated;
  }
  const auto* span_data = reinterpret_cast<const void*>(begin);
  // Pages read in to be locked stop counting as available, so the rest must
  // still cover the reserve.
  const auto available = mem::HostAvailableBytes();
  if (available < bytes || available - bytes < mem::HostReserveBytes())
    return InPlaceRefusal::kBelowFloor;
  // Lock before reading: a refused lock costs no reads, and pages are locked
  // as they fault in.
  if (platform::LockMappedPages(span_data, bytes) != 0)
    return InPlaceRefusal::kLockRefused;
  span_begin_ = begin;
  span_bytes_ = bytes;
  try {
    // Parallel faults: a lock that faults the range in uses one thread.
    platform::PrefaultMappedRange(span_data, bytes);
  } catch (const std::exception&) {
    Reset();
    return InPlaceRefusal::kReadFailed;
  }

  std::uint8_t* first = nullptr;
  const bool registered =
      ForEachChunk(bytes, split, [&](std::size_t offset, std::size_t length) {
        auto* chunk = reinterpret_cast<void*>(begin + offset);
        if (hipHostRegister(
                chunk, length,
                hipHostRegisterMapped | hipExtHostRegisterCoarseGrained) !=
            hipSuccess) {
          (void)hipGetLastError();
          return false;
        }
        ++registered_chunks_;
        void* device_chunk = nullptr;
        // Tensors may straddle chunks, so the chunks must be one device range.
        if (hipHostGetDevicePointer(&device_chunk, chunk, 0) != hipSuccess ||
            (offset != 0 && device_chunk != first + offset)) {
          (void)hipGetLastError();
          return false;
        }
        if (offset == 0)
          first = static_cast<std::uint8_t*>(device_chunk);
        return true;
      });
  if (!registered) {
    Reset();
    return InPlaceRefusal::kRegisterFailed;
  }
  device_data_ = first;
  return InPlaceRefusal::kNone;
#endif
}

}  // namespace gufo::hip
