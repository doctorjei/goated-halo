#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <limits>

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

int MapZeroTailedView(PlatformFile file, std::uint64_t offset,
                      std::size_t bytes, std::size_t zero_bytes,
                      ZeroTailedView* view) noexcept {
  if (view == nullptr || file < 0 || bytes == 0)
    return EINVAL;
  const std::size_t page = PageBytes();
  const std::size_t lead = static_cast<std::size_t>(offset % page);
  const std::uint64_t file_offset = offset - lead;
  const std::size_t max = std::numeric_limits<std::size_t>::max() - page;
  if (bytes > max - lead || zero_bytes > max - lead - bytes)
    return EOVERFLOW;
  const std::size_t end = lead + bytes;
  const std::size_t file_bytes = end & ~(page - 1);
  const std::size_t total = (end + zero_bytes + page - 1) & ~(page - 1);
  // Reserve the whole view, then place the file pages and the private pages
  // in it, so the two are adjacent.
  void* base = ::mmap(nullptr, total, PROT_NONE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (base == MAP_FAILED)
    return errno;
  auto* bytes_base = static_cast<std::uint8_t*>(base);
  const auto fail = [&](int error) {
    (void)::munmap(base, total);
    return error;
  };
  if (file_bytes != 0 &&
      ::mmap(base, file_bytes, PROT_READ, MAP_SHARED | MAP_FIXED, file,
             static_cast<off_t>(file_offset)) == MAP_FAILED)
    return fail(errno);
  void* tail = bytes_base + file_bytes;
  if (::mmap(tail, total - file_bytes, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED)
    return fail(errno);
  // The last partial page of the range, copied; the rest stays zero.
  std::size_t copied = 0;
  while (copied < end - file_bytes) {
    const ssize_t n = ::pread(
        file, bytes_base + file_bytes + copied, end - file_bytes - copied,
        static_cast<off_t>(file_offset + file_bytes + copied));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return fail(n < 0 ? errno : EIO);
    copied += static_cast<std::size_t>(n);
  }
  if (::mprotect(tail, total - file_bytes, PROT_READ) != 0)
    return fail(errno);
  *view = {.begin = reinterpret_cast<std::uintptr_t>(base),
           .file_bytes = file_bytes,
           .bytes = total,
           .data = reinterpret_cast<std::uintptr_t>(base) + lead};
  return 0;
}

void UnmapZeroTailedView(const ZeroTailedView& view) noexcept {
  if (view.bytes != 0)
    (void)::munmap(reinterpret_cast<void*>(view.begin), view.bytes);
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
