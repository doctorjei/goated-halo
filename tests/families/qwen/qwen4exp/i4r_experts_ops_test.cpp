#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"
#include "src/runtime/quant/goat_format.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"
#include "src/runtime/quant/nvfp4_format.hpp"

namespace {

namespace rocm = gufo::models::qwen4exp::rocm;

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

template<typename T>
T* Device(const std::vector<T>& host) {
  T* p = nullptr;
  Expect(hipMalloc(&p, host.size() * sizeof(T)) == hipSuccess, "hipMalloc");
  Expect(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                   hipMemcpyHostToDevice) == hipSuccess,
         "upload");
  return p;
}

float Value(std::uint32_t i, std::uint32_t seed) {
  return static_cast<float>((i * 2654435761U + seed * 40503U) % 1000) / 500.0F -
         1.0F;
}

std::uint32_t Hash(std::size_t i, std::uint32_t seed) {
  return static_cast<std::uint32_t>((i + 1) * 2654435761U ^ seed * 40503U) >> 7;
}

// The values `experts` [rows x cols] matrices stand for, and their bytes on
// the device.
struct Experts {
  std::vector<float> m;
  std::uint8_t* device{nullptr};
};

std::vector<float> Signs(std::uint32_t n, std::uint32_t seed) {
  std::vector<float> s(n);
  for (std::uint32_t i = 0; i < n; ++i)
    s[i] = Value(i, seed) < 0 ? -1.0F : 1.0F;
  return s;
}

const __half* HalfSigns(const std::vector<float>& s) {
  std::vector<std::uint16_t> h(s.size());
  for (std::size_t i = 0; i < s.size(); ++i)
    h[i] = s[i] < 0 ? 0xBC00 : 0x3C00;
  return reinterpret_cast<const __half*>(Device(h));
}

// Goat slabs (goat_format.hpp) of `experts` [rows x cols] matrices with random
// codes, gains, offsets and masters, and the values they stand for.
Experts MakeGoat(std::uint32_t experts, std::uint32_t rows, std::uint32_t cols,
                 std::uint32_t type, std::uint32_t seed) {
  const std::uint32_t group = gufo::quant::GoatGroup(type);
  const std::uint32_t bits = gufo::quant::FormatBits(type);
  Experts e;
  const std::size_t n = std::size_t{rows} * cols;
  const std::size_t groups = cols / group;
  const std::size_t row_pairs = (groups + 1) / 2 * 3;
  const std::size_t row_masters = (cols + 255) / 256;
  const std::size_t pairs = n / 8 * bits, masters = pairs + rows * row_pairs;
  const std::size_t slab = masters + rows * row_masters * 4;
  e.m.resize(experts * n);
  std::vector<std::uint8_t> bytes(experts * slab, 0);
  // Small enough for the prompt passes' f16 slot outputs.
  constexpr std::uint16_t kHalves[] = {0x0800, 0x0C00, 0x0A00, 0x1000};
  constexpr float kMasters[] = {0.0001220703125F, 0.000244140625F,
                                0.00018310546875F, 0.00048828125F};
  for (std::uint32_t x = 0; x < experts; ++x) {
    std::uint8_t* out = &bytes[x * slab];
    for (std::size_t i = 0; i < rows * row_masters; ++i) {
      std::memcpy(out + masters + i * 4, &kHalves[Hash(i, seed + x) % 4], 2);
      std::memcpy(out + masters + i * 4 + 2, &kHalves[Hash(i, seed + 9) % 4],
                  2);
    }
    for (std::size_t g = 0; g < n / group; ++g) {
      const std::uint32_t gain = Hash(g, seed + 20 + x) % 64;
      const std::uint32_t offset = Hash(g, seed + 30 + x) % 64;
      const std::size_t row = g / groups, in_row = g % groups;
      const std::uint32_t pair = (gain | offset << 6) << (in_row % 2 * 12);
      for (std::size_t b = 0; b < 3; ++b)
        out[pairs + row * row_pairs + in_row / 2 * 3 + b] |=
            static_cast<std::uint8_t>(pair >> 8 * b);
      const std::size_t master = row * row_masters + in_row * group / 256;
      const float scale = kMasters[Hash(master, seed + x) % 4] * gain;
      const float bias = kMasters[Hash(master, seed + 9) % 4] * offset;
      for (std::size_t i = g * group; i < (g + 1) * group; ++i) {
        const std::uint32_t code = Hash(i, seed + 40 + x) % (1U << bits);
        const std::size_t byte = i % 16, nibble = i % 128 < 64 ? 0 : 4;
        std::uint8_t* quarter =
            out + (i / 128 * 4 + i % 64 / 16) * std::size_t{4 * bits};
        // The last four bytes of 3-bit codes are the top bits of the others.
        const bool spread = byte >= 4 * bits;
        for (std::size_t j = 0; j < bits; ++j)
          quarter[spread ? 4 * j + byte % 4 : byte] |=
              static_cast<std::uint8_t>((code >> j & 1)
                                        << (nibble + (spread ? 3 : j)));
        e.m[x * n + i] = scale * static_cast<float>(code) - bias;
      }
    }
  }
  e.device = Device(bytes);
  return e;
}

// NVFP4 rows (nvfp4_format.hpp) with random codes and scales, some of them
// subnormal and some the NaN that counts as zero.
Experts MakeNvfp4(std::uint32_t experts, std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t seed) {
  constexpr float kCodes[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  Experts e;
  const std::size_t n = std::size_t{experts} * rows * cols;
  e.m.resize(n);
  std::vector<std::uint8_t> bytes(n / 64 * 36, 0);
  for (std::size_t g = 0; g < n / 16; ++g) {
    std::uint8_t* block = &bytes[g / 4 * 36];
    const std::uint32_t bits =
        Hash(g, seed) % 50 == 0 ? 0x7F : Hash(g, seed + 1) % 32;
    const int exponent = static_cast<int>(bits >> 3);
    const auto mantissa = static_cast<float>(bits & 7);
    const float scale = bits == 0x7F ? 0.0F
                        : exponent == 0
                            ? std::ldexp(mantissa, -9)
                            : std::ldexp(8.0F + mantissa, exponent - 10);
    block[g % 4] = static_cast<std::uint8_t>(bits);
    for (std::size_t i = 0; i < 16; ++i) {
      const std::uint32_t code = Hash(16 * g + i, seed + 2) % 16;
      block[4 + g % 4 * 8 + i % 8] |=
          static_cast<std::uint8_t>(i < 8 ? code : code << 4);
      e.m[16 * g + i] = (code >= 8 ? -scale : scale) * kCodes[code % 8];
    }
  }
  e.device = Device(bytes);
  return e;
}

Experts MakeStored(std::uint32_t type, std::uint32_t experts,
                   std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
  return type == gufo::quant::kNvfp4Id
             ? MakeNvfp4(experts, rows, cols, seed)
             : MakeGoat(experts, rows, cols, type, seed);
}

// Experts in registered formats, run as stored: each token takes `used` of
// `experts`. The inputs repeat every 16 tokens, for a short reference.
void TestStored(std::uint32_t hidden, std::uint32_t ff, std::uint32_t n_tokens,
                bool prompt, std::uint32_t gate_type, std::uint32_t down_type,
                std::uint32_t used = 2, std::uint32_t experts = 4) {
  constexpr std::uint32_t kPeriod = 16;
  const bool rotated = gate_type != gufo::quant::kNvfp4Id;
  const auto gate = MakeStored(gate_type, experts, ff, hidden, 1),
             up = MakeStored(gate_type, experts, ff, hidden, 2),
             down = MakeStored(down_type, experts, hidden, ff, 3);
  const auto gemv = [&](const float* m, std::uint32_t rows, std::uint32_t cols,
                        const float* in, const std::vector<float>& in_signs,
                        const std::vector<float>& out_signs, float* y) {
    if (rotated)
      return gufo::quant::RotatedGemv(m, rows, cols, in, in_signs.data(),
                                      out_signs.data(), y);
    for (std::uint32_t r = 0; r < rows; ++r) {
      y[r] = 0.0F;
      for (std::uint32_t c = 0; c < cols; ++c)
        y[r] += m[std::size_t{r} * cols + c] * in[c];
    }
  };
  const auto su = Signs(hidden, 4), sv_gate = Signs(ff, 5),
             sv_up = Signs(ff, 6), su_down = Signs(ff, 7),
             sv_down = Signs(hidden, 8);
  const std::uint32_t slots = n_tokens * used;
  std::vector<float> x(std::size_t{n_tokens} * hidden), weights(slots);
  std::vector<std::int32_t> ids(slots);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = 0.05F * Value(static_cast<std::uint32_t>(i % (kPeriod * hidden)), 9);
  for (std::uint32_t s = 0; s < slots; ++s) {
    ids[s] = static_cast<std::int32_t>((s / used + 3 * (s % used)) % experts);
    weights[s] = 0.25F + 0.5F * std::abs(Value(s, 12));
  }
  std::vector<std::vector<float>> outputs(kPeriod * experts);
  std::vector<float> want(x.size(), 0.0F), g(ff), u(ff);
  for (std::uint32_t s = 0; s < slots; ++s) {
    const std::uint32_t t = s / used, e = ids[s];
    auto& y = outputs[t % kPeriod * experts + e];
    if (y.empty()) {
      y.resize(hidden);
      const std::size_t at = std::size_t{e} * hidden * ff;
      gemv(&gate.m[at], ff, hidden, &x[std::size_t{t} * hidden], su, sv_gate,
           g.data());
      gemv(&up.m[at], ff, hidden, &x[std::size_t{t} * hidden], su, sv_up,
           u.data());
      for (std::uint32_t i = 0; i < ff; ++i)
        g[i] = g[i] / (1.0F + std::exp(-g[i])) * u[i];
      gemv(&down.m[at], hidden, ff, g.data(), su_down, sv_down, y.data());
    }
    for (std::uint32_t i = 0; i < hidden; ++i)
      want[std::size_t{t} * hidden + i] += weights[s] * y[i];
  }
  const auto zeros = [](std::size_t words) {
    return Device(std::vector<std::int32_t>(words, 0));
  };
  const auto floats = [&](std::size_t n) {
    return reinterpret_cast<float*>(zeros(n));
  };
  auto* counter = reinterpret_cast<unsigned*>(
      zeros(slots * (ff / 128) + n_tokens * (hidden / 128)));
  float* out = floats(x.size());
  rocm::I4rExpertArgs a{.gate = gate.device,
                        .up = up.device,
                        .down = down.device,
                        .n_experts = experts,
                        .su_experts = rotated ? HalfSigns(su) : nullptr,
                        .sv_gate = rotated ? HalfSigns(sv_gate) : nullptr,
                        .sv_up = rotated ? HalfSigns(sv_up) : nullptr,
                        .su_down = rotated ? HalfSigns(su_down) : nullptr,
                        .sv_down = rotated ? HalfSigns(sv_down) : nullptr,
                        .x = Device(x),
                        .ids = Device(ids),
                        .weights = Device(weights),
                        .shared_out = floats(x.size()),
                        .shared_gate = floats(n_tokens),
                        .shared_gate_stride = 1,
                        .gate_part = floats(std::size_t{slots} * ff),
                        .up_part = floats(std::size_t{slots} * ff),
                        .down_part = floats(std::size_t{slots} * hidden),
                        .up_counters = counter,
                        .down_counters = counter + slots * (ff / 128),
                        .out = out,
                        .hidden = hidden,
                        .ff = ff,
                        .used = used,
                        .n_tokens = n_tokens};
  a.gate_type = gate_type;
  a.down_type = down_type;
  if (prompt) {
    a.group_offsets = zeros(experts + 1);
    a.group_cursor = zeros(experts);
    a.group_slots = zeros(slots);
    a.group_items = reinterpret_cast<int2*>(
        zeros(2 * rocm::I4rPromptItems(slots, experts)));
    a.group_n_items = zeros(1);
    a.xr = reinterpret_cast<__half*>(zeros(x.size() / 2));
  }
  std::vector<float> got(x.size());
  for (int run = 0; run < 2; ++run) {
    Expect(rocm::I4rGateUp(a, nullptr) && rocm::I4rDown(a, nullptr) &&
               hipMemcpy(got.data(), out, got.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess,
           "launch as stored");
    float scale = 0.0F, worst = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
      scale = std::max(scale, std::abs(want[i]));
      worst = std::max(
          worst, std::isfinite(got[i]) ? std::abs(got[i] - want[i]) : INFINITY);
    }
    std::cout << "stored " << hidden << 'x' << ff << ' ' << n_tokens
              << (prompt ? " prompt " : " decode ") << gate_type << '/'
              << down_type << " error " << worst / scale << '\n';
    Expect(worst <= 5.0e-3F * scale, "output of experts run as stored");
  }
  for (const void* p :
       {static_cast<const void*>(a.gate), static_cast<const void*>(a.up),
        static_cast<const void*>(a.down), static_cast<const void*>(a.x),
        static_cast<const void*>(a.gate_part),
        static_cast<const void*>(a.up_part),
        static_cast<const void*>(a.down_part), static_cast<const void*>(out)})
    Expect(hipFree(const_cast<void*>(p)) == hipSuccess, "hipFree");
}

// RouterNearMisses against a host ranking: descending logit, lowest index on
// ties, -1 past the experts. Rows are `stride` floats, wider than the experts.
void TestNearMisses(std::uint32_t n_experts, std::uint32_t skip,
                    std::uint32_t count) {
  constexpr std::uint32_t kTokens = 5;
  const std::uint32_t stride = n_experts + 3;
  std::vector<float> logits(std::size_t{kTokens} * stride, 99.0F);
  for (std::uint32_t t = 0; t < kTokens; ++t)
    for (std::uint32_t e = 0; e < n_experts; ++e)
      // Values repeat every 64 experts, so most ranks are ties.
      logits[std::size_t{t} * stride + e] = Value(e % 64, t + 1);
  std::vector<std::int32_t> want(std::size_t{kTokens} * count, -1);
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    std::vector<std::uint32_t> order(n_experts);
    for (std::uint32_t e = 0; e < n_experts; ++e)
      order[e] = e;
    const float* row = logits.data() + std::size_t{t} * stride;
    std::stable_sort(
        order.begin(), order.end(),
        [row](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
    for (std::uint32_t i = 0; i < count && skip + i < n_experts; ++i)
      want[std::size_t{t} * count + i] =
          static_cast<std::int32_t>(order[skip + i]);
  }
  float* d_logits = Device(logits);
  std::int32_t* d_out = nullptr;
  Expect(hipMalloc(&d_out, want.size() * sizeof(std::int32_t)) == hipSuccess,
         "hipMalloc");
  std::vector<std::int32_t> got(want.size(), -2);
  Expect(rocm::RouterNearMisses(d_logits, stride, kTokens, n_experts, skip,
                                count, d_out, nullptr) &&
             hipMemcpy(got.data(), d_out, got.size() * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost) == hipSuccess,
         "near-miss launch");
  for (std::size_t i = 0; i < want.size(); ++i)
    Expect(got[i] == want[i], std::to_string(n_experts) + " experts: rank " +
                                  std::to_string(skip + i % count) + " got " +
                                  std::to_string(got[i]) + ", want " +
                                  std::to_string(want[i]));
  Expect(hipFree(d_logits) == hipSuccess && hipFree(d_out) == hipSuccess,
         "hipFree");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no GPU\n";
    return 77;
  }
  Expect(rocm::ExpertsSupported(gufo::quant::kGoatFormats[0], 2560, 640) &&
             !rocm::ExpertsSupported(gufo::quant::kGoatFormats[0], 2560, 700),
         "supported geometries");

  // Every Goat format, with the next one for the down experts.
  using gufo::quant::kGoatFormats, gufo::quant::kNvfp4Id;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> formats = {
      {kNvfp4Id, kNvfp4Id}};
  for (std::size_t i = 0; i < kGoatFormats.size(); ++i)
    formats.emplace_back(kGoatFormats[i],
                         kGoatFormats[(i + 1) % kGoatFormats.size()]);
  for (const auto& [gate, down] : formats) {
    // Qwen4 and Flash-Next, whose down rows end in half a Goat master block,
    // with their experts per token.
    struct Model {
      std::uint32_t hidden, ff, used;
    };
    for (const auto& [hidden, ff, used] :
         {Model{2048, 512, 8}, Model{2560, 640, 10}}) {
      TestStored(hidden, ff, 1, false, gate, down);
      TestStored(hidden, ff, 3, false, gate, down);
      // The largest batch of the kernels that own whole tiles.
      TestStored(hidden, ff, 8, false, gate, down, used, 13);
      TestStored(hidden, ff, 12, false, gate, down);
      TestStored(hidden, ff, 40, true, gate, down);
      TestStored(hidden, ff, 300, true, gate, down);
      TestStored(hidden, ff, 4200, true, gate, down);
    }
  }

  TestNearMisses(512, 8, 8);  // Flash-Next: router ranks 9-16
  TestNearMisses(700, 8, 8);  // the 1024-expert kernel
  TestNearMisses(12, 8, 8);   // ranks past the experts are -1
  return 0;
}
