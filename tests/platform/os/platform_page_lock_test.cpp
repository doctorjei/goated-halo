#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "src/platform/os/page_lock.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
  }
}

void TestPageAlignedSpan() {
  using gufo::platform::PageAlignedSpan;
  const auto* base = reinterpret_cast<const void*>(std::uintptr_t{0x10000});
  const auto* inside = reinterpret_cast<const void*>(std::uintptr_t{0x10123});
  auto span = PageAlignedSpan(inside, 100, 4096);
  Check(span.begin == 0x10000 && span.bytes == 4096, "range inside one page");
  span = PageAlignedSpan(inside, 4096, 4096);
  Check(span.begin == 0x10000 && span.bytes == 8192, "range across a page");
  span = PageAlignedSpan(base, 8192, 4096);
  Check(span.begin == 0x10000 && span.bytes == 8192, "aligned range");
  Check(PageAlignedSpan(base, 0, 4096).bytes == 0, "empty range");
  Check(PageAlignedSpan(nullptr, 1, 4096).bytes == 0, "null range");
  Check(PageAlignedSpan(base, 1, 3000).bytes == 0, "page not a power of 2");
  const auto* top = reinterpret_cast<const void*>(UINTPTR_MAX - 10);
  Check(PageAlignedSpan(top, 5, 4096).bytes == 0, "range at the address top");
}

#if !defined(_WIN32)
void TestLockFileView() {
  constexpr std::size_t bytes = (3U << 20) + 777;
  const auto path = std::filesystem::temp_directory_path() /
                    ("gufo_page_lock_test_" + std::to_string(::getpid()));
  {
    std::vector<char> data(bytes, 7);
    std::ofstream file(path, std::ios::binary);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  Check(fd >= 0, "open the test file");
  if (fd < 0)
    return;
  Check(gufo::platform::IsLocalFile(fd), "a temporary file is local");
  void* view = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  Check(view != MAP_FAILED, "map the test file");
  if (view != MAP_FAILED) {
    // An offset that is not page aligned, as GGUF tensor data is.
    const auto* data = static_cast<const char*>(view) + 100;
    const int error = gufo::platform::LockMappedPages(data, bytes - 100);
    // A memlock limit below 4 MiB refuses the lock; that is reported, not
    // fatal.
    Check(error == 0 || error == EPERM || error == ENOMEM,
          "lock succeeds or reports the limit");
    if (error == 0) {
      unsigned char resident[1] = {};
      Check(::mincore(view, 1, resident) == 0 && (resident[0] & 1) != 0,
            "locked pages are resident");
      gufo::platform::UnlockMappedPages(data, bytes - 100);
    }
    ::munmap(view, bytes);
  }
  ::close(fd);
  std::filesystem::remove(path);
  Check(!gufo::platform::IsLocalFile(gufo::platform::kInvalidFile),
        "an invalid handle is not local");
}
#endif

}  // namespace

int main() {
  TestPageAlignedSpan();
#if defined(_WIN32)
  Check(gufo::platform::LockMappedPages(&failures, sizeof(failures)) != 0,
        "Windows never locks views");
  Check(!gufo::platform::IsLocalFile(gufo::platform::kInvalidFile),
        "Windows never reads views in place");
#else
  TestLockFileView();
#endif
  if (failures == 0)
    std::puts("platform_page_lock_test: ok");
  return failures == 0 ? 0 : 1;
}
