// Checks src/runtime/quant/i4r128_store: bytes equal to
// tools/i4r128/i4r128.py quantize_matrix on fixed matrices (with outliers, an
// all-zero and a constant band), the round trip, thread independence and the
// refusals.

#include "src/runtime/quant/i4r128_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace q = gufo::quant;

int failures = 0;

void Check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name.c_str());
  failures += ok ? 0 : 1;
}

// The same matrix and signs as this numpy, which made the expected bytes:
//   r, c = np.arange(rows)[:, None], np.arange(cols)[None, :]
//   w = (((r * 41 + c * 107) % 233) - 116).astype(np.float32) / 64
//   w = np.where((r * 7 + c * 13) % 97 == 0, w * 64, w)
//   w[128:] = np.where(r[128:] < 192, 0.0, 0.375)
//   signs(n, k) = np.where((i * i * k + 3) % 5 < 2, -1.0, 1.0)
//   quantize_matrix(w, signs(cols, 7), signs(rows, 11))
std::vector<float> Matrix(std::uint64_t rows, std::uint64_t cols) {
  std::vector<float> w(rows * cols);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t c = 0; c < cols; ++c) {
      float v =
          static_cast<float>(static_cast<int>((r * 41 + c * 107) % 233) - 116) /
          64.0F;
      if ((r * 7 + c * 13) % 97 == 0)
        v *= 64.0F;
      if (r >= 128)
        v = r < 192 ? 0.0F : 0.375F;
      w[r * cols + c] = v;
    }
  }
  return w;
}

std::vector<float> Signs(std::uint64_t n, std::uint64_t k) {
  std::vector<float> s(n);
  for (std::uint64_t i = 0; i < n; ++i)
    s[i] = (i * i * k + 3) % 5 < 2 ? -1.0F : 1.0F;
  return s;
}

std::uint64_t Fnv1a(const std::vector<std::uint8_t>& bytes) {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (const std::uint8_t b : bytes)
    h = (h ^ b) * 0x100000001b3ULL;
  return h;
}

std::vector<std::uint8_t> Encode(const std::vector<float>& w,
                                 std::uint64_t cols, std::uint64_t rows,
                                 const std::vector<float>& su,
                                 const std::vector<float>& sv, unsigned threads,
                                 bool* ok) {
  std::vector<std::uint8_t> out(q::I4r128Bytes(cols, rows));
  std::string error;
  *ok = q::EncodeI4r128(w.data(), cols, rows, su.data(), sv.data(), out.data(),
                        &error, threads);
  return out;
}

void TestNumpyVectors() {
  // The first block is the same for both shapes.
  const std::uint8_t first[66] = {
      0x88, 0x79, 0x89, 0x96, 0x7c, 0x78, 0x87, 0x88, 0x77, 0x7f, 0x87,
      0x97, 0x78, 0x8a, 0x96, 0x87, 0x98, 0x68, 0x79, 0x76, 0xa9, 0x78,
      0x58, 0x67, 0x88, 0x89, 0x77, 0x78, 0x59, 0x78, 0x56, 0x98, 0x77,
      0x98, 0x58, 0x84, 0x87, 0x99, 0x66, 0xb7, 0x88, 0x77, 0x98, 0x67,
      0xa7, 0x87, 0x86, 0x68, 0x88, 0x66, 0x8a, 0x79, 0x68, 0x87, 0x79,
      0x76, 0x68, 0x78, 0x87, 0x89, 0x56, 0x97, 0x98, 0x89, 0x4a, 0x45};
  // With one block per row (cols 128) one block of this matrix depends on
  // numpy's other summation order.
  const struct {
    std::uint64_t cols;
    std::uint64_t fnv;
  } cases[] = {{128, 0xeb303402d8d402d4ULL}, {384, 0x7165c6664ab5bbe4ULL}};
  for (const auto& c : cases) {
    const std::uint64_t rows = 256;
    bool ok = false;
    const auto out = Encode(Matrix(rows, c.cols), c.cols, rows,
                            Signs(c.cols, 7), Signs(rows, 11), 1, &ok);
    const std::string name = "i4r128.py bytes, 256 x " + std::to_string(c.cols);
    Check(ok && std::equal(first, first + 66, out.begin()),
          name + ": first block");
    Check(ok && Fnv1a(out) == c.fnv, name + ": whole tensor");
    // The second band's rotation leaves most rows zero (the matrix is low
    // rank there); its last row is one of them.
    const std::size_t last = out.size() - 66;
    Check(ok && out[last + 64] == 0 && out[last + 65] == 0,
          name + ": an all-zero block has scale 0");
  }
}

void TestRoundTripAndThreads() {
  const std::uint64_t rows = 384;
  const std::uint64_t cols = 512;
  std::vector<float> w(rows * cols);
  std::uint32_t state = 12345;
  for (float& v : w) {
    // A sum of uniforms: roughly Gaussian, deterministic.
    float s = 0.0F;
    for (int k = 0; k < 4; ++k) {
      state = state * 1664525U + 1013904223U;
      s += static_cast<float>(state >> 8) / 16777216.0F - 0.5F;
    }
    v = s * 0.02F;
  }
  const auto su = Signs(cols, 3);
  const auto sv = Signs(rows, 5);
  bool ok1 = false;
  bool ok4 = false;
  const auto one = Encode(w, cols, rows, su, sv, 1, &ok1);
  const auto four = Encode(w, cols, rows, su, sv, 4, &ok4);
  Check(ok1 && ok4 && one == four, "1 and 4 threads write the same bytes");
  std::vector<float> back(rows * cols);
  std::string error;
  Check(q::DecodeI4r128(one.data(), cols, rows, su.data(), sv.data(),
                        back.data(), &error, 3),
        "decode runs");
  double err = 0.0;
  double ref = 0.0;
  for (std::size_t i = 0; i < w.size(); ++i) {
    err += (static_cast<double>(back[i]) - w[i]) * (back[i] - w[i]);
    ref += static_cast<double>(w[i]) * w[i];
  }
  const double rel = std::sqrt(err / ref);
  // 4-bit codes on near-Gaussian rotated blocks: about 0.1.
  Check(rel < 0.13, "round trip relative RMS " + std::to_string(rel));
}

void TestRefusals() {
  std::string error;
  Check(q::I4r128Bytes(128, 256) == 256 * 66 &&
            q::I4r128Bytes(256, 128) == 256 * 66,
        "size rule");
  Check(q::I4r128Bytes(100, 128) == 0 && q::I4r128Bytes(128, 64) == 0 &&
            q::I4r128Bytes(0, 128) == 0,
        "sizes refuse dims that are not multiples of 128");
  std::vector<float> w(128 * 128, 1.0F);
  const auto s = Signs(128, 1);
  std::vector<std::uint8_t> out(q::I4r128Bytes(128, 128));
  Check(!q::EncodeI4r128(w.data(), 128, 64, s.data(), s.data(), out.data(),
                         &error) &&
            !error.empty(),
        "encode refuses 64 rows");
  w[77] = std::numeric_limits<float>::quiet_NaN();
  Check(!q::EncodeI4r128(w.data(), 128, 128, s.data(), s.data(), out.data(),
                         &error),
        "encode refuses NaN");
  w[77] = 3.0e38F;
  w[78] = 3.0e38F;
  Check(!q::EncodeI4r128(w.data(), 128, 128, Signs(128, 0).data(),
                         Signs(128, 0).data(), out.data(), &error),
        "encode refuses a rotation that overflows f32");
}

}  // namespace

int main() {
  TestNumpyVectors();
  TestRoundTripAndThreads();
  TestRefusals();
  return failures == 0 ? 0 : 1;
}
