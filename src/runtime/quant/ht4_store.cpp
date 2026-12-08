#include "src/runtime/quant/ht4_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"

namespace gufo::quant {
namespace {

using core::GgmlType;

float HalfToFloat(std::uint16_t bits) noexcept {
  _Float16 v;
  std::memcpy(&v, &bits, sizeof(v));
  return static_cast<float>(v);
}

std::uint16_t FloatToHalf(float x) noexcept {
  const auto h = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

const std::array<float, 65536>& Codebook() noexcept {
  // STORAGE.md "Codebook": x = s * 0x83DCD12D mod 2^32, a = byte sum of x,
  // T = (1774 a - 905216) / 2^18 rounded to f16. The numerator is below 2^24,
  // so the float division is exact before the f16 rounding.
  static const auto table = [] {
    std::array<float, 65536> t{};
    for (std::uint32_t s = 0; s < 65536; ++s) {
      const std::uint32_t x = s * 0x83DCD12Du;
      const std::uint32_t a =
          (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
      const float v = (1774.0F * static_cast<float>(a) - 905216.0F) / 262144.0F;
      t[s] = static_cast<float>(static_cast<_Float16>(v));
    }
    return t;
  }();
  return table;
}

/// One 128-row band of an ht tensor into true weights (STORAGE.md "Tiles",
/// "The 128-point rotation"); `out` holds the band's 128 rows of `cols`.
void DecodeHtBand(const std::uint8_t* payload, std::size_t cols,
                  std::size_t band, const std::uint16_t* su,
                  const std::uint16_t* sv, float* out, std::vector<float>& m) {
  constexpr unsigned kBits = 4;
  const std::size_t k = cols;
  const std::size_t tile_bytes = 32u * kBits;
  const std::size_t col_tiles = k / 16;
  m.assign(128 * k, 0.0F);
  const auto& cb = Codebook();
  std::uint16_t states[256];
  for (std::size_t ct = 0; ct < col_tiles; ++ct) {
    for (std::size_t rt = 0; rt < 8; ++rt) {
      const std::uint8_t* tile =
          payload + ((band * col_tiles + ct) * 8 + rt) * tile_bytes;
      HtTileStates(tile, kBits, states);
      for (unsigned i = 0; i < 256; ++i) {
        const std::size_t tr = (i / 8) % 16;
        const std::size_t tc = 8 * (i / 128) + (i % 8);
        m[(rt * 16 + tr) * k + ct * 16 + tc] = cb[states[i]];
      }
    }
  }
  // M . Hn on each 128-value block of every row, then Hn . (...) across the
  // 128 rows; one 1/128 for the two 1/sqrt(128) factors.
  for (std::size_t r = 0; r < 128; ++r)
    for (std::size_t g = 0; g < k / 128; ++g)
      Fwht128(m.data() + r * k + g * 128);
  for (std::size_t h = 1; h < 128; h <<= 1) {
    for (std::size_t r = 0; r < 128; ++r) {
      if ((r & h) != 0)
        continue;
      float* x = m.data() + r * k;
      float* y = m.data() + (r | h) * k;
      for (std::size_t c = 0; c < k; ++c) {
        const float a = x[c];
        const float d = y[c];
        x[c] = a + d;
        y[c] = a - d;
      }
    }
  }
  std::vector<float> suf(k);
  for (std::size_t c = 0; c < k; ++c)
    suf[c] = HalfToFloat(su[c]) / 128.0F;
  for (std::size_t r = 0; r < 128; ++r) {
    const float s = HalfToFloat(sv[band * 128 + r]);
    const float* src = m.data() + r * k;
    float* dst = out + r * k;
    for (std::size_t c = 0; c < k; ++c)
      dst[c] = src[c] * s * suf[c];
  }
}

std::uint64_t Mix(std::uint64_t x) noexcept {  // splitmix64
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

float RandomSign(std::uint64_t seed, std::uint64_t i) noexcept {
  return (Mix(seed ^ Mix(i)) & 1U) != 0 ? -1.0F : 1.0F;
}

/// Least-squares trellis search: for each of kLanes tiles, the 256 states,
/// joined in a circle, whose codebook values are nearest its targets. The
/// tiles share one pass, a SIMD lane each.
class TileSearch {
public:
  static constexpr unsigned kLanes = 8;

  /// `target` holds kLanes tiles of 256 values (value order); `states` gets
  /// kLanes x 256 states.
  void Encode(const float* target, std::uint16_t* states) {
    // Viterbi over the 65,536 states. The circle needs state 0's top 12 bits
    // to equal state 255's low 12: a free pass over the values rotated by
    // half picks that overlap from the middle of a good path, then a pass in
    // order keeps it at both ends.
    std::vector<float>& t = values_;
    t.resize(256 * kLanes);
    for (unsigned i = 0; i < 256; ++i)
      for (unsigned l = 0; l < kLanes; ++l)
        t[i * kLanes + l] = target[l * 256 + (i + 128) % 256];
    std::uint16_t path[kLanes * 256];
    std::int32_t overlap[kLanes];
    Run(t.data(), nullptr, path);
    for (unsigned l = 0; l < kLanes; ++l) {
      overlap[l] = path[l * 256 + 127] & 0xFFF;
      for (unsigned i = 0; i < 256; ++i)
        t[i * kLanes + l] = target[l * 256 + i];
    }
    Run(t.data(), overlap, states);
  }

private:
  static constexpr std::size_t kStates = 65536;
  static constexpr std::size_t kGroups = 4096;

  // The cost of state s after value i sits at Slot(s, i), s rotated right by
  // 4i bits: a step then drops the nibble holding the oldest 4 bits and
  // writes the new 4 bits to that same nibble, so each group of 16 costs is
  // replaced in place.
  static std::uint32_t Slot(std::uint32_t s, unsigned i) noexcept {
    const unsigned n = 4 * (i % 4);
    return ((s >> n) | (s << ((16 - n) % 16))) & 0xFFFFU;
  }
  /// The nibble a step into value i replaces.
  static constexpr unsigned Nibble(unsigned i) noexcept {
    return (4 - i % 4) % 4;
  }

  /// Codebook values in the layout of value i % 4.
  static const std::array<std::vector<float>, 4>& Layouts() {
    static const auto tables = [] {
      std::array<std::vector<float>, 4> t;
      for (unsigned j = 0; j < 4; ++j) {
        t[j].resize(kStates);
        for (std::uint32_t s = 0; s < kStates; ++s)
          t[j][Slot(s, j)] = Codebook()[s];
      }
      return t;
    }();
    return tables;
  }

  // One lane per tile, in GCC/Clang vector types (plain loops over the lanes
  // do not vectorize).
  using Lanes = float __attribute__((vector_size(kLanes * sizeof(float))));
  using LaneInts =
      std::int32_t __attribute__((vector_size(kLanes * sizeof(float))));

  /// One step into values `v`; nibble P holds the oldest bits.
  template<unsigned P>
  void Step(Lanes v, const float* cb, std::uint8_t* back) {
    constexpr std::size_t stride = std::size_t{1} << (4 * P);
    Lanes* c = cost_.data();
    for (std::size_t hi = 0; hi < kStates; hi += 16 * stride) {
      for (std::size_t lo = 0; lo < stride; ++lo) {
        const std::size_t base = hi + lo;
        Lanes best = c[base];
        LaneInts arg = {};
        for (std::int32_t h = 1; h < 16; ++h) {
          const Lanes g = c[base + h * stride];
          const LaneInts lower = g < best;
          best = lower ? g : best;
          arg = lower ? h : arg;
        }
        std::uint8_t* bk = back + (hi / 16 + lo) * kLanes;
        for (unsigned l = 0; l < kLanes; ++l)
          bk[l] = static_cast<std::uint8_t>(arg[l]);
        for (unsigned x = 0; x < 16; ++x) {
          const std::size_t m = base + x * stride;
          const Lanes d = v - cb[m];
          c[m] = best + d * d;
        }
      }
    }
  }

  /// The back-pointer slot of state s after value i: its layout position
  /// with the new nibble removed.
  static std::size_t Group(std::uint32_t s, unsigned i) noexcept {
    const std::uint32_t m = Slot(s, i);
    const unsigned n = 4 * Nibble(i);
    const std::uint32_t low = m & ((1U << n) - 1U);
    return low | ((m >> (n + 4)) << n);
  }

  /// One Viterbi pass over `t` (256 x kLanes values). With `overlap`, lane
  /// l's path starts and ends on the circle overlap[l].
  void Run(const float* t, const std::int32_t* overlap, std::uint16_t* states) {
    constexpr unsigned L = kLanes;
    const auto& layouts = Layouts();
    cost_.resize(kStates);
    back_.resize(256 * kGroups * L);
    constexpr float kInf = 3.0e38F;
    for (std::size_t s = 0; s < kStates; ++s) {
      for (unsigned l = 0; l < L; ++l) {
        const float d = t[l] - Codebook()[s];
        const bool open = overlap == nullptr ||
                          (s >> 4) == static_cast<std::size_t>(overlap[l]);
        cost_[s][l] = open ? d * d : kInf;
      }
    }
    for (unsigned i = 1; i < 256; ++i) {
      std::uint8_t* back = back_.data() + std::size_t{i} * kGroups * L;
      const float* cb = layouts[i % 4].data();
      Lanes v;
      for (unsigned l = 0; l < L; ++l)
        v[l] = t[i * L + l];
      switch (Nibble(i)) {
        case 0:
          Step<0>(v, cb, back);
          break;
        case 1:
          Step<1>(v, cb, back);
          break;
        case 2:
          Step<2>(v, cb, back);
          break;
        default:
          Step<3>(v, cb, back);
          break;
      }
    }
    for (unsigned l = 0; l < L; ++l) {
      std::uint32_t end = 0;
      float least = kInf;
      for (std::uint32_t s = 0; s < kStates; ++s) {
        if (overlap != nullptr &&
            (s & 0xFFFU) != static_cast<std::uint32_t>(overlap[l]))
          continue;
        const float c = cost_[Slot(s, 255)][l];
        if (c < least) {
          least = c;
          end = s;
        }
      }
      std::uint16_t* st = states + l * 256;
      st[255] = static_cast<std::uint16_t>(end);
      for (unsigned i = 255; i > 0; --i) {
        const std::uint32_t h =
            back_[(std::size_t{i} * kGroups + Group(st[i], i)) * L + l];
        st[i - 1] = static_cast<std::uint16_t>((h << 12) | (st[i] >> 4));
      }
    }
  }

  std::vector<Lanes> cost_;
  std::vector<float> values_;
  std::vector<std::uint8_t> back_;
};

/// The 128-point rotation of a 128-row band (`m`, rows of `k`) in place:
/// Hn . m . Hn on every 128 x 128 block.
void RotateBand(float* m, std::size_t k) {
  for (std::size_t r = 0; r < 128; ++r)
    for (std::size_t g = 0; g < k / 128; ++g)
      Fwht128(m + r * k + g * 128);
  for (std::size_t h = 1; h < 128; h <<= 1) {
    for (std::size_t r = 0; r < 128; ++r) {
      if ((r & h) != 0)
        continue;
      float* x = m + r * k;
      float* y = m + (r | h) * k;
      for (std::size_t c = 0; c < k; ++c) {
        const float a = x[c];
        const float d = y[c];
        x[c] = a + d;
        y[c] = a - d;
      }
    }
  }
  for (std::size_t i = 0; i < 128 * k; ++i)
    m[i] /= 128.0F;
}

/// The value of tile `tile` (in a band's payload order) at position `i`
/// within a band's rotated rows `m` (rows of `k`).
float& TileValue(float* m, std::size_t k, std::size_t tile, unsigned i) {
  const std::size_t ct = tile / 8;
  const std::size_t rt = tile % 8;
  return m[(rt * 16 + (i / 8) % 16) * k + ct * 16 + 8 * (i / 128) + i % 8];
}

/// One band's search targets: its rows scaled by a random sign and their
/// RMS (`scale`), the columns by `su`, rotated, gathered tile by tile into
/// `targets` (k / 2 tiles of 256 values, payload order).
void BandTargets(const float* wb, std::size_t k, std::size_t band,
                 const float* su, std::uint64_t seed, float* targets,
                 std::vector<float>& m) {
  m.assign(wb, wb + 128 * k);
  for (std::size_t r = 0; r < 128; ++r) {
    double ss = 0;
    for (std::size_t c = 0; c < k; ++c)
      ss += double{wb[r * k + c]} * wb[r * k + c];
    const float rms =
        static_cast<float>(std::sqrt(ss / static_cast<double>(k)));
    // A random sign per row, as for the columns; the fit later keeps it.
    const float scale =
        (rms > 0 ? rms : 1.0F) * RandomSign(~seed, band * 128 + r);
    for (std::size_t c = 0; c < k; ++c)
      m[r * k + c] *= su[c] / scale;
  }
  RotateBand(m.data(), k);
  for (std::size_t tile = 0; tile < k / 2; ++tile)
    for (unsigned i = 0; i < 256; ++i)
      targets[tile * 256 + i] = TileValue(m.data(), k, tile, i);
}

/// Packs one band's searched `states` into `payload` and fits its row scales
/// `sv` (f16 bits) to the source rows `wb` by least squares.
void FinishBand(const float* wb, std::size_t k, std::size_t band,
                const float* su, const std::uint16_t* states,
                std::uint8_t* payload, std::uint16_t* sv,
                std::vector<float>& m) {
  constexpr unsigned kBits = 4;
  const std::size_t tiles = k / 2;
  m.assign(128 * k, 0.0F);
  for (std::size_t tile = 0; tile < tiles; ++tile) {
    const std::uint16_t* st = states + tile * 256;
    std::uint32_t words[32] = {};
    for (unsigned i = 0; i < 256; ++i) {
      words[i / 8] |= std::uint32_t{st[i] & 0xFU} << (28 - 4 * (i % 8));
      TileValue(m.data(), k, tile, i) = Codebook()[st[i]];
    }
    std::memcpy(payload + (band * tiles + tile) * 32 * kBits, words,
                sizeof(words));
  }
  // m holds the decoded M; rotate back (Hn is its own inverse) and fit each
  // row's scale to the source row.
  RotateBand(m.data(), k);
  for (std::size_t r = 0; r < 128; ++r) {
    double wr = 0;
    double rr = 0;
    for (std::size_t c = 0; c < k; ++c) {
      const double d = double{m[r * k + c]} * su[c];
      wr += d * wb[r * k + c];
      rr += d * d;
    }
    sv[r] = FloatToHalf(rr > 0 ? static_cast<float>(wr / rr) : 0.0F);
  }
}

template<typename Fn>
void ParallelFor(std::size_t n, unsigned threads, Fn&& fn) {
  if (threads == 0)
    threads = std::max(1U, std::thread::hardware_concurrency());
  threads = static_cast<unsigned>(std::min<std::size_t>(threads, n));
  if (threads <= 1) {
    for (std::size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (std::size_t i = t; i < n; i += threads)
        fn(i);
    });
  }
  for (auto& p : pool)
    p.join();
}

/// Decodes into `emit(first_row, 128, f32 rows)` a 128-row band at a time.
template<typename Emit>
bool Decode(const void* payload, std::uint64_t cols, std::uint64_t rows,
            const std::uint16_t* su, const std::uint16_t* sv,
            std::string* error, unsigned threads, Emit&& emit) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(GgmlType::kHT4, k * rows, k) == 0)
    return fail("HT4 tensor shape is not whole 128 x 128 tiles");
  if (su == nullptr || sv == nullptr)
    return fail("HT4 tensor without rotation vectors");
  try {
    ParallelFor(rows / 128, threads, [&](std::size_t band) {
      thread_local std::vector<float> m;
      thread_local std::vector<float> rows_f;
      rows_f.resize(128 * k);
      DecodeHtBand(static_cast<const std::uint8_t*>(payload), k, band, su, sv,
                   rows_f.data(), m);
      emit(band * 128, 128, rows_f.data());
    });
    return true;
  } catch (...) {
    return fail("HT4 decode failed (allocation or thread start)");
  }
}

}  // namespace

float HtCodebook(std::uint16_t state) noexcept {
  return Codebook()[state];
}

void HtTileStates(const std::uint8_t* tile, unsigned b,
                  std::uint16_t* states) noexcept {
  // STORAGE.md "Trellis decode": one circular bitstream of 256 b bits, each
  // u32 word read from its most significant bit. The state of value i is bits
  // b(i+1)-16 .. b(i+1)-1; each value shifts in b new bits.
  std::uint32_t words[32];
  std::memcpy(words, tile, 32U * b);
  const unsigned length = 256U * b;
  const auto bit = [&](unsigned n) noexcept -> std::uint32_t {
    n %= length;
    return (words[n >> 5] >> (31U - (n & 31U))) & 1U;
  };
  std::uint32_t s = 0;
  for (unsigned i = 0; i < 16; ++i)
    s = (s << 1) | bit(length + b - 16 + i);
  states[0] = static_cast<std::uint16_t>(s);
  for (unsigned i = 1; i < 256; ++i) {
    for (unsigned j = 0; j < b; ++j)
      s = (s << 1) | bit(b * i + j);
    states[i] = static_cast<std::uint16_t>(s & 0xFFFFU);
  }
}

bool DecodeHt4(const void* payload, std::uint64_t cols, std::uint64_t rows,
               const std::uint16_t* su, const std::uint16_t* sv, float* out,
               std::string* error, unsigned threads) noexcept {
  return Decode(payload, cols, rows, su, sv, error, threads,
                [&](std::size_t first, std::size_t count, const float* f) {
                  std::memcpy(out + first * cols, f,
                              count * cols * sizeof(float));
                });
}

bool DecodeHt4ToF16(const void* payload, std::uint64_t cols, std::uint64_t rows,
                    const std::uint16_t* su, const std::uint16_t* sv,
                    std::uint16_t* out16, std::string* error,
                    unsigned threads) noexcept {
  return Decode(payload, cols, rows, su, sv, error, threads,
                [&](std::size_t first, std::size_t count, const float* f) {
                  std::uint16_t* dst = out16 + first * cols;
                  for (std::size_t i = 0; i < count * cols; ++i)
                    dst[i] = FloatToHalf(f[i]);
                });
}

bool EncodeHt4(const float* w, std::uint64_t cols, std::uint64_t rows,
               std::uint64_t seed, void* payload, std::uint16_t* su,
               std::uint16_t* sv, std::string* error, unsigned threads,
               const Ht4TileSearch& search) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(GgmlType::kHT4, k * rows, k) == 0)
    return fail("HT4 tensor shape is not whole 128 x 128 tiles");
  try {
    std::vector<float> suf(k);
    for (std::size_t c = 0; c < k; ++c) {
      suf[c] = RandomSign(seed, c);
      su[c] = FloatToHalf(suf[c]);
    }
    // Bands in chunks of up to 64 MiB of targets: targets, then one search
    // over all the chunk's tiles, then payload and row scales.
    const std::size_t bands = rows / 128;
    const std::size_t band_tiles = k / 2;
    const std::size_t chunk =
        std::max<std::size_t>(1, (std::size_t{16} << 20) / (128 * k));
    std::vector<float> targets;
    std::vector<std::uint16_t> states;
    auto* out = static_cast<std::uint8_t*>(payload);
    for (std::size_t first = 0; first < bands; first += chunk) {
      const std::size_t n = std::min(chunk, bands - first);
      targets.resize(n * band_tiles * 256);
      states.resize(n * band_tiles * 256);
      ParallelFor(n, threads, [&](std::size_t b) {
        thread_local std::vector<float> m;
        BandTargets(w + (first + b) * 128 * k, k, first + b, suf.data(), seed,
                    targets.data() + b * band_tiles * 256, m);
      });
      const std::size_t tiles = n * band_tiles;
      if (search) {
        if (!search(targets.data(), tiles, states.data()))
          return fail("HT4 tile search failed");
      } else {
        constexpr std::size_t L = TileSearch::kLanes;
        std::vector<float> pad(L * 256, 0.0F);
        ParallelFor((tiles + L - 1) / L, threads, [&](std::size_t batch) {
          thread_local TileSearch cpu;
          thread_local std::vector<std::uint16_t> st(L * 256);
          const std::size_t t0 = batch * L;
          const std::size_t count = std::min(L, tiles - t0);
          const float* src = targets.data() + t0 * 256;
          if (count < L) {
            std::copy(src, src + count * 256, pad.begin());
            src = pad.data();
          }
          cpu.Encode(src, st.data());
          std::copy(st.begin(), st.begin() + count * 256,
                    states.begin() + t0 * 256);
        });
      }
      ParallelFor(n, threads, [&](std::size_t b) {
        thread_local std::vector<float> m;
        FinishBand(w + (first + b) * 128 * k, k, first + b, suf.data(),
                   states.data() + b * band_tiles * 256, out,
                   sv + (first + b) * 128, m);
      });
    }
    return true;
  } catch (...) {
    return fail("HT4 encode failed (allocation or thread start)");
  }
}

namespace {

/// The 128-point rotation of the columns of a cols x cols matrix from both
/// sides with the column signs: Hn S h S Hn (Hn on each 128 block).
void RotateHessian(std::vector<double>& h, std::size_t k, const float* su) {
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j)
      h[i * k + j] *= double{su[i]} * su[j];
  std::vector<float> row(k);
  for (int pass = 0; pass < 2; ++pass) {
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j)
        row[j] = static_cast<float>(h[i * k + j]);
      for (std::size_t g = 0; g < k / 128; ++g)
        Fwht128(row.data() + g * 128);
      for (std::size_t j = 0; j < k; ++j)
        h[i * k + j] = double{row[j]} / std::sqrt(128.0);
    }
    for (std::size_t i = 0; i < k; ++i)  // transpose: the second pass rotates
      for (std::size_t j = i + 1; j < k; ++j)  // the other side
        std::swap(h[i * k + j], h[j * k + i]);
  }
}

/// The block feedback N (row-major k x k, nonzero only in blocks j < b) of
/// h = (I + N) D (I + N)^T with 16-wide blocks: a Cholesky of h in reversed
/// order, made block-unit. Returns false if h is not positive definite.
bool BlockFeedback(const std::vector<double>& h, std::size_t k,
                   std::vector<float>& n, unsigned threads) {
  constexpr std::size_t g = 16;
  // c: lower Cholesky of the reversed matrix (index r = k - 1 - original).
  std::vector<double> c(k * k, 0.0);
  const auto at = [&](std::size_t r, std::size_t s) {
    return h[(k - 1 - r) * k + (k - 1 - s)];
  };
  for (std::size_t j = 0; j < k; ++j) {
    double d = at(j, j);
    for (std::size_t p = 0; p < j; ++p)
      d -= c[j * k + p] * c[j * k + p];
    if (!(d > 0))
      return false;
    const double cjj = std::sqrt(d);
    c[j * k + j] = cjj;
    ParallelFor(k - j - 1, threads, [&](std::size_t t) {
      const std::size_t i = j + 1 + t;
      double v = at(i, j);
      const double* ci = c.data() + i * k;
      const double* cj = c.data() + j * k;
      for (std::size_t p = 0; p < j; ++p)
        v -= ci[p] * cj[p];
      c[i * k + j] = v / cjj;
    });
  }
  // L = C blockdiag(C_bb)^-1: each block column times the inverse of its
  // (lower triangular) diagonal block, solved row by row.
  n.assign(k * k, 0.0F);
  for (std::size_t b0 = 0; b0 < k; b0 += g) {
    ParallelFor(k - b0 - g, threads, [&](std::size_t t) {
      const std::size_t i = b0 + g + t;  // reversed row below the block
      double x[g];
      for (std::size_t q = 0; q < g; ++q)  // x C_bb = c_i,b (forward solve)
        x[q] = c[i * k + b0 + q];
      for (std::size_t q = g; q-- > 0;) {
        for (std::size_t r = q + 1; r < g; ++r)
          x[q] -= x[r] * c[(b0 + r) * k + b0 + q];
        x[q] /= c[(b0 + q) * k + b0 + q];
      }
      // Back to original order: N[orig(b0+q)][orig(i)] = L[i][b0+q]... the
      // reversal maps a lower entry to an upper one.
      for (std::size_t q = 0; q < g; ++q)
        n[(k - 1 - i) * k + (k - 1 - (b0 + q))] = static_cast<float>(x[q]);
    });
  }
  return true;
}

}  // namespace

bool EncodeHt4Ldlq(const float* w, std::uint64_t cols, std::uint64_t rows,
                   const float* hessian, const Ht4LdlqOptions& options,
                   void* payload, std::uint16_t* su, std::uint16_t* sv,
                   std::string* error) noexcept {
  const auto fail = [&](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t k = cols;
  if (core::RowSizedEncodedBytes(GgmlType::kHT4, k * rows, k) == 0)
    return fail("HT4 tensor shape is not whole 128 x 128 tiles");
  if (hessian == nullptr || options.chunk_rows == 0 ||
      options.chunk_rows % 128 != 0)
    return fail("HT4 LDLQ needs a Hessian and chunk rows in whole bands");
  try {
    const unsigned threads = options.threads;
    std::vector<float> suf(k);
    for (std::size_t c = 0; c < k; ++c) {
      suf[c] = RandomSign(options.seed, c);
      su[c] = FloatToHalf(suf[c]);
    }
    // The rotated, damped Hessian and its block feedback.
    std::vector<double> h(hessian, hessian + k * k);
    for (std::size_t i = 0; i < k; ++i)  // symmetric by construction
      for (std::size_t j = i + 1; j < k; ++j)
        h[i * k + j] = h[j * k + i] = 0.5 * (h[i * k + j] + h[j * k + i]);
    RotateHessian(h, k, suf.data());
    double mean = 0;
    for (std::size_t i = 0; i < k; ++i)
      mean += h[i * k + i];
    mean /= static_cast<double>(k);
    for (std::size_t i = 0; i < k; ++i)
      h[i * k + i] += options.damp * (mean > 0 ? mean : 1.0);
    std::vector<float> n;
    if (!BlockFeedback(h, k, n, threads))
      return fail("HT4 LDLQ: the damped Hessian is not positive definite");
    h = {};

    constexpr unsigned kBits = 4;
    const std::size_t bands = rows / 128;
    const std::size_t band_tiles = k / 2;
    const std::size_t col_tiles = k / 16;
    const std::size_t chunk = options.chunk_rows / 128;
    auto* out = static_cast<std::uint8_t*>(payload);
    std::vector<float> m, acc, targets, q;
    std::vector<std::uint16_t> states;
    for (std::size_t first = 0; first < bands; first += chunk) {
      const std::size_t nb = std::min(chunk, bands - first);
      const std::size_t nr = nb * 128;
      // The chunk's rotated rows (the targets of a plain encode).
      m.resize(nr * k);
      ParallelFor(nb, threads, [&](std::size_t b) {
        const std::size_t band = first + b;
        const float* wb = w + band * 128 * k;
        float* mb = m.data() + b * 128 * k;
        std::copy(wb, wb + 128 * k, mb);
        for (std::size_t r = 0; r < 128; ++r) {
          double ss = 0;
          for (std::size_t c = 0; c < k; ++c)
            ss += double{wb[r * k + c]} * wb[r * k + c];
          const float rms =
              static_cast<float>(std::sqrt(ss / static_cast<double>(k)));
          const float scale = (rms > 0 ? rms : 1.0F) *
                              RandomSign(~options.seed, band * 128 + r);
          for (std::size_t c = 0; c < k; ++c)
            mb[r * k + c] *= suf[c] / scale;
        }
        RotateBand(mb, k);
      });
      acc.assign(nr * k, 0.0F);
      q.assign(nr * k, 0.0F);
      targets.resize(nb * 8 * 256);
      states.resize(nb * 8 * 256);
      for (std::size_t ct = 0; ct < col_tiles; ++ct) {
        // This column block's tiles of every band, targets carrying the
        // feedback of the earlier blocks.
        for (std::size_t b = 0; b < nb; ++b)
          for (std::size_t rt = 0; rt < 8; ++rt)
            for (unsigned i = 0; i < 256; ++i) {
              const std::size_t r = b * 128 + rt * 16 + (i / 8) % 16;
              const std::size_t c = ct * 16 + 8 * (i / 128) + i % 8;
              targets[(b * 8 + rt) * 256 + i] = m[r * k + c] + acc[r * k + c];
            }
        const std::size_t tiles = nb * 8;
        if (options.search) {
          if (!options.search(targets.data(), tiles, states.data()))
            return fail("HT4 tile search failed");
        } else {
          constexpr std::size_t L = TileSearch::kLanes;
          std::vector<float> pad(L * 256, 0.0F);
          ParallelFor((tiles + L - 1) / L, threads, [&](std::size_t batch) {
            thread_local TileSearch cpu;
            thread_local std::vector<std::uint16_t> st(L * 256);
            const std::size_t t0 = batch * L;
            const std::size_t count = std::min(L, tiles - t0);
            const float* src = targets.data() + t0 * 256;
            std::vector<float> local;
            if (count < L) {
              local.assign(L * 256, 0.0F);
              std::copy(src, src + count * 256, local.begin());
              src = local.data();
            }
            cpu.Encode(src, st.data());
            std::copy(st.begin(), st.begin() + count * 256,
                      states.begin() + t0 * 256);
          });
        }
        // Pack the tiles; the block's decoded values and its error against
        // the plain targets.
        for (std::size_t b = 0; b < nb; ++b)
          for (std::size_t rt = 0; rt < 8; ++rt) {
            const std::uint16_t* st = states.data() + (b * 8 + rt) * 256;
            std::uint32_t words[32] = {};
            for (unsigned i = 0; i < 256; ++i) {
              words[i / 8] |= std::uint32_t{st[i] & 0xFU}
                              << (28 - 4 * (i % 8));
              const std::size_t r = b * 128 + rt * 16 + (i / 8) % 16;
              const std::size_t c = ct * 16 + 8 * (i / 128) + i % 8;
              q[r * k + c] = Codebook()[st[i]];
            }
            const std::size_t tile = ct * 8 + rt;  // payload order in a band
            std::memcpy(out + ((first + b) * band_tiles + tile) * 32 * kBits,
                        words, sizeof(words));
          }
        // Feed this block's error forward: acc[:, later] += E_b N[b, later].
        const std::size_t c0 = ct * 16;
        if (c0 + 16 < k) {
          ParallelFor(nr, threads, [&](std::size_t r) {
            float e[16];
            for (std::size_t j = 0; j < 16; ++j)
              e[j] = m[r * k + c0 + j] - q[r * k + c0 + j];
            float* ar = acc.data() + r * k;
            for (std::size_t j = 0; j < 16; ++j) {
              const float* nj = n.data() + (c0 + j) * k;
              const float ej = e[j];
              for (std::size_t c = c0 + 16; c < k; ++c)
                ar[c] += ej * nj[c];
            }
          });
        }
      }
      // Row scales: rotate the decoded rows back and fit each to its source.
      ParallelFor(nb, threads, [&](std::size_t b) {
        const std::size_t band = first + b;
        float* qb = q.data() + b * 128 * k;
        RotateBand(qb, k);
        const float* wb = w + band * 128 * k;
        for (std::size_t r = 0; r < 128; ++r) {
          if (!options.refit_rows) {
            double ss = 0;
            for (std::size_t c = 0; c < k; ++c)
              ss += double{wb[r * k + c]} * wb[r * k + c];
            const float rms =
                static_cast<float>(std::sqrt(ss / static_cast<double>(k)));
            sv[band * 128 + r] = FloatToHalf(
                (rms > 0 ? rms : 1.0F) * RandomSign(~options.seed, band * 128 + r));
            continue;
          }
          double wr = 0;
          double rr = 0;
          for (std::size_t c = 0; c < k; ++c) {
            const double d = double{qb[r * k + c]} * suf[c];
            wr += d * wb[r * k + c];
            rr += d * d;
          }
          sv[band * 128 + r] =
              FloatToHalf(rr > 0 ? static_cast<float>(wr / rr) : 0.0F);
        }
      });
    }
    return true;
  } catch (...) {
    return fail("HT4 LDLQ encode failed (allocation or thread start)");
  }
}

}  // namespace gufo::quant
