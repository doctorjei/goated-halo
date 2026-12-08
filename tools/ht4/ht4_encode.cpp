// ht4_encode: encodes one matrix of a GGUF file as kHT4
// (src/runtime/quant/ht4_store.hpp) for tools/ht4/quantize.py.
//
//   ht4_encode --file F --offset O --type q8_0|bf16|f16|f32
//              --cols K --rows N --seed S --out PREFIX
//              [--threads T] [--search-lib LIB] [--col-weights W.f32]
//
// Reads the tensor's bytes at O in F and writes PREFIX.payload (rows * cols / 2
// bytes), PREFIX.su (cols f16) and PREFIX.sv (rows f16), then prints the
// relative squared error of the decoded matrix, plain and weighted.
//
// --search-lib loads a shared library exporting
//   int Ht4SearchTiles(const float* targets, unsigned short* states,
//                      long tiles)  // 0 on success
// that replaces the CPU trellis search with one giving the same states (for
// example a GPU build).
//
// --col-weights (cols f32, such as each input column's mean square over
// calibration text) makes the encode minimize the activation-weighted error:
// columns are scaled by d = sqrt(weight) (mean 1, clamped to 0.05..20) before
// the search and su is divided by d, so the stored tensor still decodes to W.
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "src/runtime/quant/ht4_store.hpp"

namespace {

float Half(std::uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

bool Values(const std::vector<std::uint8_t>& raw, const std::string& type,
            std::size_t count, float* out) {
  if (type == "f32") {
    std::memcpy(out, raw.data(), count * 4);
  } else if (type == "f16") {
    for (std::size_t i = 0; i < count; ++i)
      out[i] =
          Half(static_cast<std::uint16_t>(raw[2 * i] | raw[2 * i + 1] << 8));
  } else if (type == "bf16") {
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t bits =
          std::uint32_t{raw[2 * i]} << 16 | std::uint32_t{raw[2 * i + 1]} << 24;
      std::memcpy(out + i, &bits, 4);
    }
  } else if (type == "q8_0") {
    for (std::size_t b = 0; b < count / 32; ++b) {
      const std::uint8_t* q = raw.data() + b * 34;
      const float d = Half(static_cast<std::uint16_t>(q[0] | q[1] << 8));
      for (int j = 0; j < 32; ++j)
        out[b * 32 + j] =
            d * static_cast<float>(static_cast<std::int8_t>(q[2 + j]));
    }
  } else {
    return false;
  }
  return true;
}

std::size_t Bytes(const std::string& type, std::size_t count) {
  if (type == "f32")
    return count * 4;
  if (type == "f16" || type == "bf16")
    return count * 2;
  if (type == "q8_0")
    return count / 32 * 34;
  return 0;
}

template<typename T>
bool Write(const std::string& path, const T* data, std::size_t count) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data),
          static_cast<std::streamsize>(count * sizeof(T)));
  return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
  std::string file, type, out, lib, weights_path;
  std::uint64_t offset = 0, cols = 0, rows = 0, seed = 0;
  unsigned threads = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--file")
      file = v;
    else if (k == "--offset")
      offset = std::stoull(v);
    else if (k == "--type")
      type = v;
    else if (k == "--cols")
      cols = std::stoull(v);
    else if (k == "--rows")
      rows = std::stoull(v);
    else if (k == "--seed")
      seed = std::stoull(v);
    else if (k == "--out")
      out = v;
    else if (k == "--threads")
      threads = static_cast<unsigned>(std::stoul(v));
    else if (k == "--search-lib")
      lib = v;
    else if (k == "--col-weights")
      weights_path = v;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  const std::size_t count = cols * rows;
  const std::size_t nbytes = Bytes(type, count);
  if (file.empty() || out.empty() || count == 0 || nbytes == 0) {
    std::fprintf(stderr,
                 "usage: see the comment at the top of ht4_encode.cpp\n");
    return 2;
  }
  std::vector<std::uint8_t> raw(nbytes);
  {
    std::ifstream f(file, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(offset));
    f.read(reinterpret_cast<char*>(raw.data()),
           static_cast<std::streamsize>(nbytes));
    if (!f) {
      std::fprintf(stderr, "short read from %s\n", file.c_str());
      return 1;
    }
  }
  std::vector<float> w(count);
  Values(raw, type, count, w.data());
  raw = {};
  std::vector<float> d(cols, 1.0F);
  if (!weights_path.empty()) {
    std::ifstream f(weights_path, std::ios::binary);
    f.read(reinterpret_cast<char*>(d.data()),
           static_cast<std::streamsize>(cols * 4));
    if (!f) {
      std::fprintf(stderr, "short read from %s\n", weights_path.c_str());
      return 1;
    }
    double mean = 0;
    for (float& v : d) {
      v = std::sqrt(std::max(v, 0.0F));
      mean += v;
    }
    mean /= static_cast<double>(cols);
    for (float& v : d)
      v = static_cast<float>(std::clamp(v / mean, 0.05, 20.0));
  }
  std::vector<float> scaled(w);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < cols; ++c)
      scaled[r * cols + c] *= d[c];
  gufo::quant::Ht4TileSearch search;
  if (!lib.empty()) {
    void* h = dlopen(lib.c_str(), RTLD_NOW);
    using Fn = int (*)(const float*, unsigned short*, long);
    auto fn = h != nullptr ? reinterpret_cast<Fn>(dlsym(h, "Ht4SearchTiles"))
                           : nullptr;
    if (fn == nullptr) {
      std::fprintf(stderr, "cannot load Ht4SearchTiles from %s: %s\n",
                   lib.c_str(), dlerror());
      return 1;
    }
    search = [fn](const float* t, std::size_t tiles, std::uint16_t* s) {
      return fn(t, reinterpret_cast<unsigned short*>(s),
                static_cast<long>(tiles)) == 0;
    };
  }
  std::vector<std::uint8_t> payload(count / 2);
  std::vector<std::uint16_t> su(cols), sv(rows);
  std::string error;
  if (!gufo::quant::EncodeHt4(scaled.data(), cols, rows, seed, payload.data(),
                              su.data(), sv.data(), &error, threads, search)) {
    std::fprintf(stderr, "encode failed: %s\n", error.c_str());
    return 1;
  }
  scaled = {};
  // Fold the column scales into su: the stored tensor decodes to W.
  for (std::size_t c = 0; c < cols; ++c) {
    _Float16 h;
    std::memcpy(&h, &su[c], 2);
    h = static_cast<_Float16>(static_cast<float>(h) / d[c]);
    std::memcpy(&su[c], &h, 2);
  }
  // Decode back to report the error the stored tensor carries, plain and
  // weighted by d^2.
  std::vector<float> back(count);
  if (!gufo::quant::DecodeHt4(payload.data(), cols, rows, su.data(), sv.data(),
                              back.data(), &error, threads)) {
    std::fprintf(stderr, "decode failed: %s\n", error.c_str());
    return 1;
  }
  double se = 0, ss = 0, wse = 0, wss = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const double e = double{w[i]} - back[i];
    const double q = double{d[i % cols]} * d[i % cols];
    se += e * e;
    ss += double{w[i]} * w[i];
    wse += q * e * e;
    wss += q * w[i] * w[i];
  }
  if (!Write(out + ".payload", payload.data(), payload.size()) ||
      !Write(out + ".su", su.data(), su.size()) ||
      !Write(out + ".sv", sv.data(), sv.size())) {
    std::fprintf(stderr, "cannot write %s.*\n", out.c_str());
    return 1;
  }
  std::printf("weighted_rel_mse %.6f rel_mse %.6f\n", wss > 0 ? wse / wss : 0.0,
              ss > 0 ? se / ss : 0.0);
  return 0;
}
