// Routing trace (measurement only): GUFO_ROUTE_TRACE=<file> appends one
// record per MoE routing call of the qwen4exp engine, and one marker per
// request start; GUFO_ROUTE_TRACE_LAYERS=a,b,.. keeps only those layers
// (the MTP draft block is layer num_layers). Unset, every entry point below
// is one load of a function-local static.
//
// Record (little-endian, 48-byte header, no padding):
//   u32 magic 'GRT1'  u16 version  u8 path  u8 flags
//   i32 layer  i32 n_tokens  i32 k  u32 payload (Payload bits; 0 in version 1)
//   i64 first absolute cache position of the rows (-1 unknown)
//   u64 pass (counter per traced pass; 0 for markers)
//   u64 session (opaque per-process tag of the session)
// followed by i32 ids[n_tokens][k] and f32 weights[n_tokens][k] (the top-k
// weights renormalized over the chosen experts, as the epilogue uses them),
// then, by payload bit (version 2):
//   kNorms   f32 norms[n_tokens][k]: the L2 norm of each chosen expert's
//            output row y_e = W_down(SiLU(W_gate x) * (W_up x)) as the
//            epilogue reads it, before the router weight; NaN for a row
//            whose routed experts did not run (kLastOnly);
//   kShared  f32 shared_norm[n_tokens], the shared expert's output norm
//            before its gate, and f32 shared_logit[n_tokens], the gate's
//            pre-sigmoid logit (the epilogue adds sigmoid(logit) * shared).
// A request marker has path kRequest, layer -1, n_tokens = prompt length,
// k = 0, position = first position the request computes, and no payload.
// tools/route_trace/read_trace.py parses this format (versions 1 and 2).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace gufo::models::qwen4exp::route_trace {

inline constexpr std::uint32_t kMagic = 0x31545247U;  // "GRT1"
inline constexpr std::uint16_t kVersion = 2;

enum class Path : std::uint8_t {
  kPrefill = 0,
  kDecode = 1,
  kVerify = 2,
  kDraft = 3,
  kRequest = 4,
};

enum Flag : std::uint8_t {
  kLastOnly = 1U << 0,  ///< only the last row's routed experts ran
  kKvOnly = 1U << 1,    ///< draft pass that only fills draft KV
  kWide = 1U << 2,      ///< wide verification chain (ForwardWide)
  kBatched = 1U << 3,   ///< one of several sessions in a batched pass
  kReset = 1U << 4,     ///< request marker: the session restarted at 0
  kPadFirst = 1U << 5,  ///< first row duplicates the second (padding)
};

enum Payload : std::uint32_t {
  kNorms = 1U << 0,   ///< norms[n_tokens][k] follow the weights
  kShared = 1U << 1,  ///< then shared_norm[n_tokens] and shared_logit[n_tokens]
};

struct Header {
  std::uint32_t magic;
  std::uint16_t version;
  std::uint8_t path;
  std::uint8_t flags;
  std::int32_t layer;
  std::int32_t n_tokens;
  std::int32_t k;
  std::uint32_t payload;  ///< Payload bits
  std::int64_t position;
  std::uint64_t pass;
  std::uint64_t session;
};
static_assert(sizeof(Header) == 48);

/// The trace file, or null when tracing is off (read once).
inline const char* File() {
  static const char* const file = [] {
    const char* f = std::getenv("GUFO_ROUTE_TRACE");
    return f != nullptr && *f != '\0' ? f : nullptr;
  }();
  return file;
}

inline bool On() {
  return File() != nullptr;
}

/// Whether GUFO_ROUTE_TRACE_LAYERS (default: all) lists `layer`.
inline bool LayerWanted(std::int32_t layer) {
  static const std::vector<std::int32_t> layers = [] {
    std::vector<std::int32_t> out;
    const char* p = std::getenv("GUFO_ROUTE_TRACE_LAYERS");
    while (p != nullptr && *p != '\0') {
      char* end = nullptr;
      const long v = std::strtol(p, &end, 10);
      if (end == p)
        break;
      out.push_back(static_cast<std::int32_t>(v));
      p = *end == ',' ? end + 1 : end;
    }
    return out;
  }();
  if (layers.empty())
    return true;
  for (const auto v : layers)
    if (v == layer)
      return true;
  return false;
}

/// Appends a record: ids and weights hold n_tokens * k values each (both
/// may be null when that is zero); norms (h.payload & kNorms) n_tokens * k,
/// shared (h.payload & kShared) 2 * n_tokens: the norms, then the logits.
/// Flushed per record.
inline void Append(const Header& h, const std::int32_t* ids,
                   const float* weights, const float* norms = nullptr,
                   const float* shared = nullptr) {
  static std::mutex mutex;
  static std::FILE* file = nullptr;
  const std::lock_guard lock(mutex);
  if (file == nullptr && File() != nullptr)
    file = std::fopen(File(), "ab");
  if (file == nullptr)
    return;
  const std::size_t rows =
      static_cast<std::size_t>(h.n_tokens < 0 ? 0 : h.n_tokens);
  const std::size_t count = rows * static_cast<std::size_t>(h.k < 0 ? 0 : h.k);
  std::fwrite(&h, sizeof(h), 1, file);
  if (count != 0) {
    std::fwrite(ids, sizeof(std::int32_t), count, file);
    std::fwrite(weights, sizeof(float), count, file);
    if ((h.payload & kNorms) != 0)
      std::fwrite(norms, sizeof(float), count, file);
    if ((h.payload & kShared) != 0)
      std::fwrite(shared, sizeof(float), 2 * rows, file);
  }
  std::fflush(file);
}

inline std::uint64_t SessionTag(const void* session) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(session));
}

/// A request start: `prompt` tokens, the first `first` already cached.
inline void Request(const void* session, std::uint32_t prompt,
                    std::uint32_t first, bool reset) {
  if (!On())
    return;
  const Header h{kMagic,
                 kVersion,
                 static_cast<std::uint8_t>(Path::kRequest),
                 static_cast<std::uint8_t>(reset ? kReset : 0),
                 -1,
                 static_cast<std::int32_t>(prompt),
                 0,
                 0,
                 first,
                 0,
                 SessionTag(session)};
  Append(h, nullptr, nullptr);
}

}  // namespace gufo::models::qwen4exp::route_trace
