#include <algorithm>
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

// The view holds the file's bytes of the range, then zeros, and its file
// part is the file's own pages.
void CheckZeroTailedView(int fd, const std::vector<char>& data,
                         std::size_t offset, std::size_t bytes,
                         const char* what) {
  constexpr std::size_t kZeros = 4096;
  const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  gufo::platform::ZeroTailedView view;
  const int error =
      gufo::platform::MapZeroTailedView(fd, offset, bytes, kZeros, &view);
  Check(error == 0, what);
  if (error != 0)
    return;
  const auto* seen = reinterpret_cast<const char*>(view.data);
  Check(view.begin % page == 0 && view.bytes % page == 0 &&
            view.file_bytes % page == 0 && view.file_bytes <= view.bytes,
        "the view is whole pages");
  Check(view.data - view.begin == offset % page, "the range keeps its offset");
  Check(view.data + bytes + kZeros <= view.begin + view.bytes,
        "the view covers the zeros");
  Check(std::equal(seen, seen + bytes, data.begin() + offset),
        "the view holds the range");
  Check(std::all_of(seen + bytes, seen + bytes + kZeros,
                    [](char c) { return c == 0; }),
        "zeros follow the range");
  Check((offset % page + bytes) / page * page == view.file_bytes,
        "only the last partial page is private");
  const int lock = gufo::platform::LockMappedPages(seen, bytes + kZeros);
  Check(lock == 0 || lock == EPERM || lock == ENOMEM,
        "the view locks or reports the limit");
  if (lock == 0)
    gufo::platform::UnlockMappedPages(seen, bytes + kZeros);
  gufo::platform::UnmapZeroTailedView(view);
}

void TestZeroTailedView() {
  const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const std::size_t bytes = 5 * page + 777;
  const auto path = std::filesystem::temp_directory_path() /
                    ("gufo_zero_tail_test_" + std::to_string(::getpid()));
  std::vector<char> data(bytes);
  for (std::size_t i = 0; i < bytes; ++i)
    data[i] = static_cast<char>(1 + i % 251);
  {
    std::ofstream file(path, std::ios::binary);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  Check(fd >= 0, "open the zero-tail test file");
  if (fd >= 0) {
    CheckZeroTailedView(fd, data, 100, 3 * page, "a range inside the file");
    CheckZeroTailedView(fd, data, page + 64, bytes - page - 64,
                        "a range to the file end");
    CheckZeroTailedView(fd, data, 2 * page + 8, 16, "a range in one page");
    CheckZeroTailedView(fd, data, page, 2 * page, "whole pages");
    gufo::platform::ZeroTailedView view;
    Check(gufo::platform::MapZeroTailedView(fd, 0, 0, 4096, &view) != 0,
          "an empty range is refused");
    ::close(fd);
  }
  std::filesystem::remove(path);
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
  TestZeroTailedView();
#endif
  if (failures == 0)
    std::puts("platform_page_lock_test: ok");
  return failures == 0 ? 0 : 1;
}
