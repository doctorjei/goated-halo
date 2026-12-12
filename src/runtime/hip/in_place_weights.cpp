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

void UnregisterChunks(std::uintptr_t begin, std::size_t chunks) noexcept {
  for (std::size_t i = 0; i < chunks; ++i) {
    (void)hipHostUnregister(
        reinterpret_cast<void*>(begin + i * InPlaceWeights::kChunkBytes));
  }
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
      device_data_(std::exchange(other.device_data_, nullptr)) {}

InPlaceWeights& InPlaceWeights::operator=(InPlaceWeights&& other) noexcept {
  if (this != &other) {
    Reset();
    span_begin_ = std::exchange(other.span_begin_, 0);
    span_bytes_ = std::exchange(other.span_bytes_, 0);
    registered_chunks_ = std::exchange(other.registered_chunks_, 0);
    device_data_ = std::exchange(other.device_data_, nullptr);
  }
  return *this;
}

void InPlaceWeights::Reset() noexcept {
  if (span_bytes_ == 0)
    return;
  UnregisterChunks(span_begin_, registered_chunks_);
  platform::UnlockMappedPages(reinterpret_cast<const void*>(span_begin_),
                              span_bytes_);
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
  int device = 0;
  int integrated = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                            device) != hipSuccess ||
      integrated == 0) {
    (void)hipGetLastError();
    return InPlaceRefusal::kNotIntegrated;
  }
  if (!platform::IsLocalFile(file))
    return InPlaceRefusal::kFileNotLocal;
  const auto span =
      platform::PageAlignedSpan(data, bytes, platform::PageSizeBytes());
  if (span.bytes == 0)
    return InPlaceRefusal::kReadFailed;
  const auto* span_data = reinterpret_cast<const void*>(span.begin);
  // Pages read in to be locked stop counting as available, so the rest must
  // still cover the reserve.
  const auto available = mem::HostAvailableBytes();
  if (available < span.bytes ||
      available - span.bytes < mem::HostReserveBytes())
    return InPlaceRefusal::kBelowFloor;
  // Lock before reading: a refused lock costs no reads, and pages are locked
  // as they fault in.
  if (platform::LockMappedPages(span_data, span.bytes) != 0)
    return InPlaceRefusal::kLockRefused;
  span_begin_ = span.begin;
  span_bytes_ = span.bytes;
  try {
    // Parallel faults: a lock that faults the range in uses one thread.
    platform::PrefaultMappedRange(span_data, span.bytes);
  } catch (const std::exception&) {
    Reset();
    return InPlaceRefusal::kReadFailed;
  }

  std::uint8_t* first = nullptr;
  for (std::size_t offset = 0; offset < span.bytes; offset += kChunkBytes) {
    auto* chunk = reinterpret_cast<void*>(span.begin + offset);
    const auto length = std::min(kChunkBytes, span.bytes - offset);
    if (hipHostRegister(chunk, length,
                        hipHostRegisterMapped |
                            hipExtHostRegisterCoarseGrained) != hipSuccess) {
      (void)hipGetLastError();
      Reset();
      return InPlaceRefusal::kRegisterFailed;
    }
    ++registered_chunks_;
    void* device_chunk = nullptr;
    // Tensors may straddle chunks, so the chunks must be one device range.
    if (hipHostGetDevicePointer(&device_chunk, chunk, 0) != hipSuccess ||
        (offset != 0 && device_chunk != first + offset)) {
      (void)hipGetLastError();
      Reset();
      return InPlaceRefusal::kRegisterFailed;
    }
    if (offset == 0)
      first = static_cast<std::uint8_t*>(device_chunk);
  }
  device_data_ = first + (reinterpret_cast<std::uintptr_t>(data) - span.begin);
  return InPlaceRefusal::kNone;
#endif
}

}  // namespace gufo::hip
