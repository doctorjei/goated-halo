// Read bandwidth of weights used in place from a mapped file versus copied
// into device memory, on integrated RDNA 3.5 GPUs (gfx1151 Strix Halo, gfx1150
// Strix Point) where both live in the same DRAM.
//
// Build: nix develop -c tools/bench/build.sh weights_in_place_bench
// Run:   /tmp/weights_in_place_bench FILE [GIB]
//
// Linux only (mmap/mlock). FILE should be a large model file; the first GIB
// GiB (default 4) are read. Arms, each over the same bytes:
//   malloc        hipMalloc, filled by hipMemcpy from the mapping
//   file-fine     PROT_READ file mapping, hipHostRegister(Mapped)
//   file-coarse   same, Mapped | hipExtHostRegisterCoarseGrained
//   file-chunked  same as file-coarse, registered in 1 GiB chunks
//   anon-coarse   anonymous transparent-huge-page copy, Mapped | coarse
//   anon-fine     anonymous transparent-huge-page copy, Mapped
// Patterns: streaming read of the whole range; a 4 MiB set read 100 times;
// 8 expert-sized (2.5 MiB) blocks per launch, at a fixed stride and at random
// 16-byte-aligned offsets; a Q8_0 2560 x 10240 matrix-vector product at a
// 32-byte (not 256-byte) aligned offset, a different matrix per launch.
// Every pattern folds what it reads into an order-independent checksum; the
// checksums must agree across arms.
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define HIP_OK(expr)                                                    \
  do {                                                                  \
    const hipError_t err_ = (expr);                                     \
    if (err_ != hipSuccess) {                                           \
      std::fprintf(stderr, "%s:%d hip error: %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(err_));                            \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#ifndef hipExtHostRegisterCoarseGrained
#define hipExtHostRegisterCoarseGrained 0x8
#endif

namespace {

using u32x4 = __attribute__((__vector_size__(16))) std::uint32_t;

constexpr std::size_t kGiB = 1ULL << 30;
constexpr std::size_t kMiB = 1ULL << 20;
constexpr std::size_t kHotBytes = 4 * kMiB;
constexpr int kHotReps = 100;
constexpr std::size_t kExpertBytes = 2621440;  // 2.5 MiB
constexpr int kExpertsPerLaunch = 8;
constexpr int kExpertLaunches = 64;
constexpr int kRows = 2560;
constexpr int kCols = 10240;
constexpr std::size_t kQ8Block = 34;
constexpr std::size_t kRowBytes = kCols / 32 * kQ8Block;
constexpr int kGemvLaunches = 32;
constexpr int kWarmups = 3;
constexpr int kRuns = 20;
constexpr int kThreads = 256;

__global__ void StreamRead(const u32x4* data, std::size_t count, int reps,
                           std::uint32_t* out) {
  std::uint32_t acc = 0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (int r = 0; r < reps; ++r) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += stride) {
      const u32x4 v = data[i];
      acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
  }
  atomicXor(out, acc);
}

// Blocks of kExpertBytes at the given byte offsets (16-byte aligned); each
// workgroup streams one 64 KiB slice of one block.
__global__ void GatherRead(const unsigned char* base,
                           const std::uint64_t* offsets, std::uint32_t* out) {
  constexpr std::size_t kSlice = 65536;
  const unsigned slices = (kExpertBytes + kSlice - 1) / kSlice;
  const unsigned block = blockIdx.x / slices;
  const std::size_t begin = (blockIdx.x % slices) * kSlice;
  const std::size_t end =
      begin + kSlice < kExpertBytes ? begin + kSlice : kExpertBytes;
  const u32x4* p = reinterpret_cast<const u32x4*>(base + offsets[block]);
  std::uint32_t acc = 0;
  for (std::size_t i = begin / 16 + threadIdx.x; i < end / 16;
       i += blockDim.x) {
    const u32x4 v = p[i];
    acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
  }
  atomicXor(out, acc);
}

// Q8_0 rows (34-byte blocks: f16 scale, 32 int8) times an f32 vector; one
// wave32 per row. Only 2-byte alignment is assumed inside a row.
__global__ void GemvQ8(const unsigned char* matrix, const float* x, float* y) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= kRows)
    return;
  const unsigned char* r = matrix + static_cast<std::size_t>(row) * kRowBytes;
  float sum = 0.0f;
  for (int b = lane; b < kCols / 32; b += 32) {
    const unsigned short* blk =
        reinterpret_cast<const unsigned short*>(r + b * kQ8Block);
    const float scale =
        static_cast<float>(__builtin_bit_cast(_Float16, blk[0]));
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const unsigned short q = blk[1 + j];
      dot += static_cast<float>(static_cast<signed char>(q & 0xff)) *
                 x[b * 32 + 2 * j] +
             static_cast<float>(static_cast<signed char>(q >> 8)) *
                 x[b * 32 + 2 * j + 1];
    }
    sum += scale * dot;
  }
  for (int o = 16; o > 0; o >>= 1)
    sum += __shfl_xor(sum, o, 32);
  if (lane == 0)
    y[row] = sum;
}

__global__ void FoldFloats(const float* y, int n, std::uint32_t* out) {
  std::uint32_t acc = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    acc ^= __builtin_bit_cast(std::uint32_t, y[i]) * (2654435761U + i);
  }
  atomicXor(out, acc);
}

double Seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

long MeminfoKiB(const char* key) {
  std::ifstream in("/proc/meminfo");
  std::string k;
  long v = 0;
  std::string unit;
  while (in >> k >> v) {
    std::getline(in, unit);
    if (k == key)
      return v;
  }
  return -1;
}

long GttUsedMiB() {
  for (int card = 0; card < 4; ++card) {
    std::ifstream in("/sys/class/drm/card" + std::to_string(card) +
                     "/device/mem_info_gtt_used");
    long v = 0;
    if (in >> v)
      return v >> 20;
  }
  return -1;
}

void PrintMem(const char* tag) {
  std::printf(
      "  mem %-22s Mlocked=%ld MiB Unevictable=%ld MiB Cached=%ld MiB "
      "AnonHuge=%ld MiB MemAvailable=%ld MiB GTT=%ld MiB\n",
      tag, MeminfoKiB("Mlocked:") >> 10, MeminfoKiB("Unevictable:") >> 10,
      MeminfoKiB("Cached:") >> 10, MeminfoKiB("AnonHugePages:") >> 10,
      MeminfoKiB("MemAvailable:") >> 10, GttUsedMiB());
}

struct Ctx {
  std::size_t bytes = 0;
  int grid = 0;
  std::uint32_t* out = nullptr;
  std::uint64_t* offsets = nullptr;  // device, kExpertLaunches * 8
  std::vector<std::uint64_t> strided;
  std::vector<std::uint64_t> random;
  float* x = nullptr;
  float* y = nullptr;
  hipEvent_t start{}, stop{};
};

// Median milliseconds of kRuns timed repetitions after kWarmups.
template<typename F>
double TimeMs(Ctx& c, F&& body) {
  std::vector<double> ms;
  for (int i = 0; i < kWarmups + kRuns; ++i) {
    HIP_OK(hipEventRecord(c.start));
    body();
    HIP_OK(hipEventRecord(c.stop));
    HIP_OK(hipEventSynchronize(c.stop));
    float t = 0;
    HIP_OK(hipEventElapsedTime(&t, c.start, c.stop));
    if (i >= kWarmups)
      ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  const double med = ms[ms.size() / 2];
  std::printf("      (min %.3f med %.3f max %.3f ms)", ms.front(), med,
              ms.back());
  return med;
}

std::uint32_t TakeSum(Ctx& c) {
  std::uint32_t v = 0;
  HIP_OK(hipMemcpy(&v, c.out, 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemset(c.out, 0, 4));
  return v;
}

void RunPatterns(Ctx& c, const char* arm, const unsigned char* dev) {
  std::printf("  arm %s\n", arm);
  // 1. Streaming read of the whole range.
  {
    const std::size_t n = c.bytes / 16;
    HIP_OK(hipMemset(c.out, 0, 4));
    StreamRead<<<c.grid, kThreads>>>(reinterpret_cast<const u32x4*>(dev), n, 1,
                                     c.out);
    HIP_OK(hipDeviceSynchronize());
    const std::uint32_t sum = TakeSum(c);
    const double ms = TimeMs(c, [&] {
      StreamRead<<<c.grid, kThreads>>>(reinterpret_cast<const u32x4*>(dev), n,
                                       1, c.out);
    });
    std::printf("\nRESULT %-13s stream     %8.1f GB/s  sum=%08x\n", arm,
                c.bytes / ms / 1e6, sum);
  }
  // 2. 4 MiB set read kHotReps times in one launch.
  {
    const std::size_t n = kHotBytes / 16;
    const unsigned char* hot = dev + c.bytes / 2;
    HIP_OK(hipMemset(c.out, 0, 4));
    StreamRead<<<c.grid, kThreads>>>(reinterpret_cast<const u32x4*>(hot), n, 1,
                                     c.out);
    HIP_OK(hipDeviceSynchronize());
    const std::uint32_t sum = TakeSum(c);
    const double ms = TimeMs(c, [&] {
      StreamRead<<<c.grid, kThreads>>>(reinterpret_cast<const u32x4*>(hot), n,
                                       kHotReps, c.out);
    });
    std::printf("\nRESULT %-13s hot4MiB    %8.1f GB/s  sum=%08x\n", arm,
                double(kHotBytes) * kHotReps / ms / 1e6, sum);
  }
  // 3. Expert-sized blocks, 8 per launch, kExpertLaunches launches.
  const unsigned slices = (kExpertBytes + 65535) / 65536;
  for (int which = 0; which < 2; ++which) {
    const auto& offs = which == 0 ? c.strided : c.random;
    HIP_OK(hipMemcpy(c.offsets, offs.data(), offs.size() * 8,
                     hipMemcpyHostToDevice));
    HIP_OK(hipMemset(c.out, 0, 4));
    auto body = [&] {
      for (int l = 0; l < kExpertLaunches; ++l) {
        GatherRead<<<kExpertsPerLaunch * slices, kThreads>>>(
            dev, c.offsets + l * kExpertsPerLaunch, c.out);
      }
    };
    body();
    HIP_OK(hipDeviceSynchronize());
    const std::uint32_t sum = TakeSum(c);
    const double ms = TimeMs(c, body);
    std::printf(
        "\nRESULT %-13s %-10s %8.1f GB/s  sum=%08x  (%.1f us/launch)\n", arm,
        which == 0 ? "expStride" : "expRandom",
        double(kExpertBytes) * kExpertsPerLaunch * kExpertLaunches / ms / 1e6,
        sum, ms * 1000.0 / kExpertLaunches);
  }
  // 4. Q8_0 GEMV, a different matrix per launch, each at 32 mod 256.
  {
    const std::size_t mat = kRowBytes * kRows;
    const std::size_t step = (c.bytes - mat - 4096) / kGemvLaunches / 256 * 256;
    auto body = [&] {
      for (int l = 0; l < kGemvLaunches; ++l) {
        GemvQ8<<<kRows / 8, kThreads>>>(dev + l * step + 32, c.x, c.y);
      }
    };
    HIP_OK(hipMemset(c.out, 0, 4));
    body();
    FoldFloats<<<16, kThreads>>>(c.y, kRows, c.out);
    HIP_OK(hipDeviceSynchronize());
    const std::uint32_t sum = TakeSum(c);
    const double ms = TimeMs(c, body);
    std::printf(
        "\nRESULT %-13s gemvQ8     %8.1f GB/s  sum=%08x  (%.1f us/launch)\n",
        arm, double(mat) * kGemvLaunches / ms / 1e6, sum,
        ms * 1000.0 / kGemvLaunches);
  }
}

void Describe(const void* host, const void* dev) {
  hipPointerAttribute_t attr{};
  if (hipPointerGetAttributes(&attr, dev) == hipSuccess) {
    std::printf("  pointer type=%d identity=%s\n", static_cast<int>(attr.type),
                host == dev ? "yes" : "no");
  }
}

// Registers [host, host+bytes) in chunks of `chunk` bytes; returns the device
// pointer of the first chunk, or nullptr if any registration fails or the
// chunks are not contiguous on the device.
unsigned char* Register(unsigned char* host, std::size_t bytes,
                        std::size_t chunk, unsigned flags, const char* arm) {
  const double t0 = Seconds();
  unsigned char* first = nullptr;
  for (std::size_t o = 0; o < bytes; o += chunk) {
    const std::size_t len = std::min(chunk, bytes - o);
    const hipError_t e = hipHostRegister(host + o, len, flags);
    if (e != hipSuccess) {
      std::printf("RESULT %-13s register FAILED flags=0x%x at +%zu: %s\n", arm,
                  flags, o, hipGetErrorString(e));
      for (std::size_t u = 0; u < o; u += chunk)
        (void)hipHostUnregister(host + u);
      (void)hipGetLastError();
      return nullptr;
    }
    void* d = nullptr;
    HIP_OK(hipHostGetDevicePointer(&d, host + o, 0));
    if (o == 0)
      first = static_cast<unsigned char*>(d);
    if (static_cast<unsigned char*>(d) != first + o) {
      std::printf("RESULT %-13s chunk %zu not contiguous on device\n", arm,
                  o / chunk);
      for (std::size_t u = 0; u <= o; u += chunk)
        (void)hipHostUnregister(host + u);
      return nullptr;
    }
  }
  std::printf("  setup %-13s register %.3f s (flags 0x%x, %zu chunk(s))\n", arm,
              Seconds() - t0, flags, (bytes + chunk - 1) / chunk);
  Describe(host, first);
  return first;
}

void Unregister(unsigned char* host, std::size_t bytes, std::size_t chunk) {
  for (std::size_t o = 0; o < bytes; o += chunk) {
    HIP_OK(hipHostUnregister(host + o));
  }
}

void RegisteredArm(Ctx& c, const char* arm, unsigned char* host,
                   std::size_t chunk, unsigned flags) {
  unsigned char* dev = Register(host, c.bytes, chunk, flags, arm);
  if (dev == nullptr)
    return;
  PrintMem(arm);
  RunPatterns(c, arm, dev);
  const double t0 = Seconds();
  Unregister(host, c.bytes, chunk);
  std::printf("  setup %-13s unregister %.3f s\n", arm, Seconds() - t0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s FILE [GIB]\n", argv[0]);
    return 2;
  }
  Ctx c;
  c.bytes = (argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 4) * kGiB;
  hipDeviceProp_t prop{};
  HIP_OK(hipGetDeviceProperties(&prop, 0));
  c.grid = prop.multiProcessorCount * 8;
  std::printf("device %s %s CUs=%d bytes=%zu GiB\n", prop.name,
              prop.gcnArchName, prop.multiProcessorCount, c.bytes / kGiB);
  std::printf("flags Mapped=0x%x ReadOnly=0x%x Coarse=0x%x\n",
              static_cast<unsigned>(hipHostRegisterMapped),
              static_cast<unsigned>(hipHostRegisterReadOnly),
              static_cast<unsigned>(hipExtHostRegisterCoarseGrained));
  PrintMem("start");

  const int fd = open(argv[1], O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) != 0 ||
      static_cast<std::size_t>(st.st_size) < c.bytes) {
    std::fprintf(stderr, "cannot use %s (need %zu bytes)\n", argv[1], c.bytes);
    return 2;
  }
  double t0 = Seconds();
  auto* file = static_cast<unsigned char*>(
      mmap(nullptr, c.bytes, PROT_READ, MAP_PRIVATE, fd, 0));
  if (file == MAP_FAILED) {
    std::perror("mmap");
    return 2;
  }
  madvise(file, c.bytes, MADV_WILLNEED);
  std::uint64_t touch = 0;
  for (std::size_t o = 0; o < c.bytes; o += 4096)
    touch += file[o];
  std::printf("  setup file populate %.3f s (touch %llu)\n", Seconds() - t0,
              static_cast<unsigned long long>(touch & 0xff));
  t0 = Seconds();
  const bool locked = mlock(file, c.bytes) == 0;
  std::printf("  setup file mlock %s %.3f s%s\n", locked ? "ok" : "FAILED",
              Seconds() - t0, locked ? "" : " (continuing unlocked)");
  PrintMem("file populated");

  HIP_OK(hipMalloc(&c.out, 4));
  HIP_OK(hipMalloc(&c.offsets, kExpertLaunches * kExpertsPerLaunch * 8));
  HIP_OK(hipMalloc(&c.x, kCols * sizeof(float)));
  HIP_OK(hipMalloc(&c.y, kRows * sizeof(float)));
  HIP_OK(hipEventCreate(&c.start));
  HIP_OK(hipEventCreate(&c.stop));
  {
    std::vector<float> x(kCols);
    for (int i = 0; i < kCols; ++i)
      x[i] = 1.0f / (1 + (i % 7));
    HIP_OK(hipMemcpy(c.x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    const std::size_t blocks = c.bytes / kExpertBytes;
    const std::size_t total = kExpertLaunches * kExpertsPerLaunch;
    std::mt19937_64 rng(12345);
    for (std::size_t i = 0; i < total; ++i) {
      c.strided.push_back((i * (blocks / total)) * kExpertBytes);
      c.random.push_back(rng() % ((c.bytes - kExpertBytes) / 16) * 16);
    }
  }

  // A: device memory.
  {
    unsigned char* dev = nullptr;
    t0 = Seconds();
    HIP_OK(hipMalloc(&dev, c.bytes));
    HIP_OK(hipMemcpy(dev, file, c.bytes, hipMemcpyHostToDevice));
    std::printf("  setup malloc alloc+copy %.3f s\n", Seconds() - t0);
    PrintMem("malloc");
    RunPatterns(c, "malloc", dev);
    HIP_OK(hipFree(dev));
  }
  // B, C, E: the file mapping in place.
  RegisteredArm(c, "file-fine", file, c.bytes, hipHostRegisterMapped);
  RegisteredArm(c, "file-coarse", file, c.bytes,
                hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
  RegisteredArm(c, "file-chunked", file, kGiB,
                hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
  // D, F: anonymous transparent-huge-page copy.
  {
    t0 = Seconds();
    auto* anon = static_cast<unsigned char*>(
        mmap(nullptr, c.bytes + 2 * kMiB, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (anon == MAP_FAILED) {
      std::perror("mmap anon");
      return 1;
    }
    auto* aligned = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(anon) + 2 * kMiB - 1) &
        ~(2 * kMiB - 1));
    madvise(aligned, c.bytes, MADV_HUGEPAGE);
    std::memcpy(aligned, file, c.bytes);
    std::printf("  setup anon THP copy %.3f s\n", Seconds() - t0);
    RegisteredArm(c, "anon-coarse", aligned, c.bytes,
                  hipHostRegisterMapped | hipExtHostRegisterCoarseGrained);
    RegisteredArm(c, "anon-fine", aligned, c.bytes, hipHostRegisterMapped);
    munmap(anon, c.bytes + 2 * kMiB);
  }
  if (locked)
    munlock(file, c.bytes);
  munmap(file, c.bytes);
  close(fd);
  PrintMem("end");
  std::printf("ALL DONE\n");
  return 0;
}
