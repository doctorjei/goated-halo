// ht4_encode: encodes one matrix of a GGUF file as kHT4
// (src/runtime/quant/ht4_store.hpp) for tools/ht4/quantize.py.
//
//   ht4_encode --file F --offset O --type q8_0|bf16|f16|f32
//              --cols K --rows N --seed S --out PREFIX
//              [--threads T] [--search-lib LIB]
//              [--col-weights W.f32 [--weight-exponent A] [--clamp LO,HI]]
//              [--hessian H.f32 | --hessian-upper U.f32]
//              [--damp D] [--chunk-rows R] [--no-refit]
//              [--reference-file F2 --reference-offset O2 --reference-type T2]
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
// --weight-exponent A uses d = weight^(A/2) instead (A = 1: the square root);
// --clamp LO,HI bounds d after normalizing it to mean 1 (default 0.05,20).
//
// --hessian (cols x cols f32, the input second moment E[x x^T]) encodes for
// the output error instead (EncodeHt4Ldlq, block LDLQ): --damp is the
// diagonal damping as a fraction of its mean (0.01), --chunk-rows the rows
// encoded together (8192), --no-refit keeps the initial row scales.
// --hessian-upper reads only the upper triangle (row-major, i <= j).
//
// --reference-* reports the errors against another copy of the same matrix,
// such as BF16 weights when the encode read a Q8_0 copy.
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
  std::string file, type, out, lib, weights_path, hessian_path, ref_file,
      ref_type;
  std::uint64_t ref_offset = 0;
  bool hessian_upper = false;
  double weight_exponent = 1.0, clamp_low = 0.05, clamp_high = 20.0;
  gufo::quant::Ht4LdlqOptions ldlq;
  std::uint64_t offset = 0, cols = 0, rows = 0, seed = 0;
  unsigned threads = 0;
  for (int i = 1; i < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--no-refit") {
      ldlq.refit_rows = false;
      --i;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "option %s needs a value\n", k.c_str());
      return 2;
    }
    const std::string v = argv[i + 1];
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
    else if (k == "--weight-exponent")
      weight_exponent = std::stod(v);
    else if (k == "--clamp") {
      const auto comma = v.find(',');
      if (comma == std::string::npos) {
        std::fprintf(stderr, "--clamp takes LO,HI\n");
        return 2;
      }
      clamp_low = std::stod(v.substr(0, comma));
      clamp_high = std::stod(v.substr(comma + 1));
    } else if (k == "--hessian" || k == "--hessian-upper") {
      hessian_path = v;
      hessian_upper = k == "--hessian-upper";
    } else if (k == "--reference-file")
      ref_file = v;
    else if (k == "--reference-offset")
      ref_offset = std::stoull(v);
    else if (k == "--reference-type")
      ref_type = v;
    else if (k == "--damp")
      ldlq.damp = std::stof(v);
    else if (k == "--chunk-rows")
      ldlq.chunk_rows = static_cast<std::uint32_t>(std::stoul(v));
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
    for (float& v : d) {
      // v is sqrt(weight); d = weight^(A/2) = v^A, normalized to mean 1.
      v = static_cast<float>(std::pow(v, weight_exponent));
    }
    mean = 0;
    for (const float v : d)
      mean += v;
    mean /= static_cast<double>(cols);
    for (float& v : d)
      v = static_cast<float>(std::clamp(v / mean, clamp_low, clamp_high));
  }
  if (!weights_path.empty() && !hessian_path.empty()) {
    std::fprintf(stderr, "--col-weights and --hessian are exclusive\n");
    return 2;
  }
  std::vector<float> hessian;
  if (!hessian_path.empty()) {
    hessian.resize(cols * cols);
    std::ifstream f(hessian_path, std::ios::binary);
    if (!hessian_upper) {
      f.read(reinterpret_cast<char*>(hessian.data()),
             static_cast<std::streamsize>(cols * cols * 4));
    } else {
      for (std::size_t i = 0; i < cols && f; ++i)
        f.read(reinterpret_cast<char*>(hessian.data() + i * cols + i),
               static_cast<std::streamsize>((cols - i) * 4));
      for (std::size_t i = 0; i < cols; ++i)
        for (std::size_t j = 0; j < i; ++j)
          hessian[i * cols + j] = hessian[j * cols + i];
    }
    if (!f) {
      std::fprintf(stderr, "short read from %s\n", hessian_path.c_str());
      return 1;
    }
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
  ldlq.seed = seed;
  ldlq.threads = threads;
  ldlq.search = search;
  const bool ok = hessian.empty()
                      ? gufo::quant::EncodeHt4(
                            scaled.data(), cols, rows, seed, payload.data(),
                            su.data(), sv.data(), &error, threads, search)
                      : gufo::quant::EncodeHt4Ldlq(
                            w.data(), cols, rows, hessian.data(), ldlq,
                            payload.data(), su.data(), sv.data(), &error);
  if (!ok) {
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
  // --reference-*: report the errors against another copy of the matrix
  // (say BF16 weights when the encode read a Q8_0 copy).
  if (!ref_file.empty()) {
    std::vector<std::uint8_t> ref(Bytes(ref_type, count));
    std::ifstream f(ref_file, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(ref_offset));
    f.read(reinterpret_cast<char*>(ref.data()),
           static_cast<std::streamsize>(ref.size()));
    if (ref.empty() || !f) {
      std::fprintf(stderr, "short read from %s\n", ref_file.c_str());
      return 1;
    }
    Values(ref, ref_type, count, w.data());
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
  // With a Hessian: the output error tr(E H E^T) / tr(W H W^T), over up to
  // 1,024 evenly spaced rows.
  double hessian_rel = -1;
  if (!hessian.empty()) {
    const std::size_t step = std::max<std::size_t>(1, rows / 1024);
    double he = 0, hw = 0;
    std::vector<double> ev(cols), wv(cols);
    for (std::size_t r = 0; r < rows; r += step) {
      for (std::size_t c = 0; c < cols; ++c) {
        ev[c] = double{w[r * cols + c]} - back[r * cols + c];
        wv[c] = w[r * cols + c];
      }
      for (std::size_t i = 0; i < cols; ++i) {
        double he_i = 0, hw_i = 0;
        const float* hi = hessian.data() + i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
          he_i += hi[j] * ev[j];
          hw_i += hi[j] * wv[j];
        }
        he += ev[i] * he_i;
        hw += wv[i] * hw_i;
      }
    }
    hessian_rel = hw > 0 ? he / hw : 0.0;
  }
  std::printf("weighted_rel_mse %.6f rel_mse %.6f hessian_rel %.6g\n",
              wss > 0 ? wse / wss : 0.0, ss > 0 ? se / ss : 0.0, hessian_rel);
  return 0;
}
