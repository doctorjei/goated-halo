#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <cerrno>

#include "src/platform/os/page_lock.hpp"

namespace gufo::platform {
namespace {

// statfs(2) f_type values of filesystems whose page cache another host or a
// user-space server can invalidate.
constexpr long kNfsMagic = 0x6969;
constexpr long kSmbMagic = 0x517B;
constexpr long kCifsMagic = 0xFF534D42;
constexpr long kSmb2Magic = 0xFE534D42;
constexpr long kFuseMagic = 0x65735546;
constexpr long kV9fsMagic = 0x01021997;
constexpr long kCephMagic = 0x00C36400;
constexpr long kAfsMagic = 0x5346414F;

std::size_t PageBytes() noexcept {
  const long bytes = ::sysconf(_SC_PAGESIZE);
  return bytes > 0 ? static_cast<std::size_t>(bytes) : 4096;
}

}  // namespace

int LockMappedPages(const void* data, std::size_t bytes) noexcept {
  const auto span = PageAlignedSpan(data, bytes, PageBytes());
  if (span.bytes == 0)
    return EINVAL;
  rlimit limit{};
  if (::getrlimit(RLIMIT_MEMLOCK, &limit) == 0 &&
      limit.rlim_cur != limit.rlim_max) {
    limit.rlim_cur = limit.rlim_max;
    (void)::setrlimit(RLIMIT_MEMLOCK, &limit);
  }
  const auto* begin = reinterpret_cast<const void*>(span.begin);
#if defined(MLOCK_ONFAULT)
  // Lock on fault: the limit is checked now, before any page is read.
  if (::mlock2(begin, span.bytes, MLOCK_ONFAULT) == 0)
    return 0;
  if (errno != ENOSYS && errno != EINVAL) {
    const int error = errno;
    (void)::munlock(begin, span.bytes);
    return error;
  }
#endif
  if (::mlock(begin, span.bytes) == 0)
    return 0;
  // A failed fault-in leaves the range marked locked; undo that.
  const int error = errno;
  (void)::munlock(begin, span.bytes);
  return error;
}

void UnlockMappedPages(const void* data, std::size_t bytes) noexcept {
  const auto span = PageAlignedSpan(data, bytes, PageBytes());
  if (span.bytes != 0)
    (void)::munlock(reinterpret_cast<const void*>(span.begin), span.bytes);
}

bool IsLocalFile(PlatformFile file) noexcept {
  struct statfs info{};
  if (file == kInvalidFile || ::fstatfs(file, &info) != 0)
    return false;
  switch (static_cast<long>(info.f_type) & 0xFFFFFFFFL) {
    case kNfsMagic:
    case kSmbMagic:
    case kCifsMagic:
    case kSmb2Magic:
    case kFuseMagic:
    case kV9fsMagic:
    case kCephMagic:
    case kAfsMagic:
      return false;
    default:
      return true;
  }
}

}  // namespace gufo::platform
