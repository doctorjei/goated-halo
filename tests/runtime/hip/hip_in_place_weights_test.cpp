#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "src/runtime/hip/in_place_weights.hpp"

using gufo::hip::InPlaceRefusal;
using gufo::hip::InPlaceWeights;

namespace {

void Require(bool ok, const std::string& message) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

}  // namespace

// Reads a file view in place and checks the device sees the file's bytes at
// an offset that is not page aligned, as GGUF tensor data is.
int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("SKIP: no HIP device");
    return 77;
  }
  constexpr std::size_t kBytes = (8U << 20) + 4321;
  constexpr std::size_t kOffset = 2112;  // a Flash-Next shard's data offset
  std::vector<std::uint8_t> expected(kBytes);
  for (std::size_t i = 0; i < kBytes; ++i)
    expected[i] = static_cast<std::uint8_t>((i * 131) ^ (i >> 11));
  const auto path =
      std::filesystem::temp_directory_path() /
      ("gufo_in_place_weights_test_" + std::to_string(::getpid()));
  {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(expected.data()),
               static_cast<std::streamsize>(kBytes));
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  Require(fd >= 0, "open the test file");
  void* view = ::mmap(nullptr, kBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  Require(view != MAP_FAILED, "map the test file");
  const auto* data = static_cast<const std::uint8_t*>(view) + kOffset;
  const std::size_t bytes = kBytes - kOffset;

  InPlaceWeights weights;
  const auto reason = weights.Register(data, bytes, fd);
  std::printf("register: %s\n", gufo::hip::DescribeInPlaceRefusal(reason));
  int status = 0;
  if (reason == InPlaceRefusal::kLockRefused ||
      reason == InPlaceRefusal::kNotIntegrated ||
      reason == InPlaceRefusal::kFileNotLocal) {
    // A host setting, not a failure: the caller copies instead.
    status = 77;
  } else {
    Require(reason == InPlaceRefusal::kNone, "register the file view");
    Require(weights.DeviceData() != nullptr, "device pointer");
    Require(weights.LockedBytes() >= bytes, "locked span covers the range");
    std::vector<std::uint8_t> seen(bytes);
    Require(hipMemcpy(seen.data(), weights.DeviceData(), bytes,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "read through the device pointer");
    Require(std::memcmp(seen.data(), expected.data() + kOffset, bytes) == 0,
            "device reads the file's bytes");

    // Moving keeps one owner of the registration.
    InPlaceWeights moved = std::move(weights);
    Require(weights.DeviceData() == nullptr, "moved-from owns nothing");
    Require(moved.DeviceData() != nullptr, "moved-to owns the registration");
    moved.Reset();
    Require(moved.DeviceData() == nullptr && moved.LockedBytes() == 0,
            "reset releases the registration");
    // Released pages can be registered again, as on a model reload.
    Require(moved.Register(data, bytes, fd) == InPlaceRefusal::kNone,
            "register again after reset");
    // Release before the mapping goes away.
    moved.Reset();
  }
  ::munmap(view, kBytes);
  ::close(fd);
  std::filesystem::remove(path);
  if (status == 0)
    std::puts("hip_in_place_weights_test: ok");
  return status;
}
