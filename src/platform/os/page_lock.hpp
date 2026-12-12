#ifndef GUFO_CORE_PLATFORM_PAGE_LOCK_HPP_
#define GUFO_CORE_PLATFORM_PAGE_LOCK_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/platform/os/mapped_file.hpp"

namespace gufo::platform {

/// The whole pages that cover [address, address + bytes).
struct PageSpan {
  std::uintptr_t begin{0};
  std::size_t bytes{0};
};

/// Rounds a byte range out to `page_bytes` (a power of two). An empty span
/// when the range is empty or would overflow the address space.
[[nodiscard]] inline PageSpan PageAlignedSpan(const void* data,
                                              std::size_t bytes,
                                              std::size_t page_bytes) noexcept {
  if (data == nullptr || bytes == 0 || page_bytes == 0 ||
      (page_bytes & (page_bytes - 1)) != 0)
    return {};
  const auto address = reinterpret_cast<std::uintptr_t>(data);
  const auto max = std::numeric_limits<std::uintptr_t>::max();
  if (bytes > max - address || address + bytes > max - (page_bytes - 1))
    return {};
  const auto begin = address & ~(page_bytes - 1);
  const auto end = (address + bytes + page_bytes - 1) & ~(page_bytes - 1);
  return {.begin = begin, .bytes = end - begin};
}

/// Keeps the pages of a readable mapping in RAM, so reclaim never drops them
/// while a device reads them in place. Raises the soft RLIMIT_MEMLOCK to the
/// hard limit first. The limit is checked before any page is read: pages not
/// yet resident are locked as they fault in, so callers populate the range
/// after locking it (where the OS lacks lock-on-fault, the lock faults the
/// range in itself). Returns 0, or the OS error (EPERM or ENOMEM when the limit
/// refuses the range), leaving nothing locked. Locked pages can still be
/// migrated by compaction. Windows has no counterpart that callers use, and
/// returns a nonzero code.
[[nodiscard]] int LockMappedPages(const void* data, std::size_t bytes) noexcept;

/// Undoes LockMappedPages() for the same range. Best effort.
void UnlockMappedPages(const void* data, std::size_t bytes) noexcept;

/// A read-only view of `bytes` bytes of a file at `offset`, followed by at
/// least `zero_bytes` zero bytes, for readers that may read past the end of
/// the range. The file's whole pages are mapped shared, so they are its cached
/// pages and not a copy; the page holding the range's last bytes and the zeros
/// are private anonymous pages, the last bytes copied from the file.
struct ZeroTailedView {
  /// Page-aligned start of the view.
  std::uintptr_t begin{0};
  /// Leading bytes of the view mapped from the file (whole pages).
  std::size_t file_bytes{0};
  /// The whole view, a whole number of pages.
  std::size_t bytes{0};
  /// The range's first byte.
  std::uintptr_t data{0};
};

/// Maps a ZeroTailedView of [offset, offset + bytes) of `file`. Returns 0, or
/// the OS error with nothing mapped. Windows returns a nonzero code.
[[nodiscard]] int MapZeroTailedView(PlatformFile file, std::uint64_t offset,
                                    std::size_t bytes, std::size_t zero_bytes,
                                    ZeroTailedView* view) noexcept;

/// Unmaps a view from MapZeroTailedView(). Unlock and unregister it first.
void UnmapZeroTailedView(const ZeroTailedView& view) noexcept;

/// True when `file` lives on a local filesystem whose cached pages only this
/// host changes. Network and user-space filesystems (NFS, SMB, FUSE, 9p, Ceph)
/// may drop or replace cached pages at any time, so weights read in place
/// from them would stall or change. False for an invalid handle and on
/// Windows.
[[nodiscard]] bool IsLocalFile(PlatformFile file) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_PAGE_LOCK_HPP_
