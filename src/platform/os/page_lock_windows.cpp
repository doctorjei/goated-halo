#include "src/platform/os/page_lock.hpp"

namespace gufo::platform {

// HIP on Windows rejects registering file mapping views, so weights there are
// always copied and nothing locks a view.
int LockMappedPages(const void*, std::size_t) noexcept {
  return 1;
}

void UnlockMappedPages(const void*, std::size_t) noexcept {}

int MapZeroTailedView(PlatformFile, std::uint64_t, std::size_t, std::size_t,
                      ZeroTailedView*) noexcept {
  return 1;
}

void UnmapZeroTailedView(const ZeroTailedView&) noexcept {}

bool IsLocalFile(PlatformFile) noexcept {
  return false;
}

}  // namespace gufo::platform
