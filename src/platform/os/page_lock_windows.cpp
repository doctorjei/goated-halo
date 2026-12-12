#include "src/platform/os/page_lock.hpp"

namespace gufo::platform {

// HIP on Windows rejects registering file mapping views, so weights there are
// always copied and nothing locks a view.
int LockMappedPages(const void*, std::size_t) noexcept {
  return 1;
}

void UnlockMappedPages(const void*, std::size_t) noexcept {}

bool IsLocalFile(PlatformFile) noexcept {
  return false;
}

}  // namespace gufo::platform
