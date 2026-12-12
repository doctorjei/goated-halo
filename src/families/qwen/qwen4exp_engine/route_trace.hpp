// Routing trace (measurement only): GUFO_ROUTE_TRACE=<file> appends one
// record per MoE routing call of the qwen4exp engine, one marker per
// request start and one pass record per traced pass and run;
// GUFO_ROUTE_TRACE_LAYERS=a,b,.. keeps only those layers (the MTP draft
// block is layer num_layers). Unset, every entry point below is one load of
// a function-local static.
//
// Record (little-endian, 48-byte header, no padding):
//   u32 magic 'GRT1'  u16 version  u8 path  u8 flags
//   i32 layer  i32 n_tokens  i32 k  u32 payload (Payload bits; 0 in version 1)
//   i64 first absolute cache position of the rows (-1 unknown)
//   u64 pass (counter per traced pass; 0 for markers)
//   u64 session (opaque per-process tag of the session)
// followed by i32 ids[n_tokens][k] and f32 weights[n_tokens][k] (the top-k
// weights renormalized over the chosen experts, as the epilogue uses them;
// under GUFO_MOE_SKIP_CONTRIB a skipped expert's weight reads 0),
// then, by payload bit (version 2):
//   kNorms   f32 norms[n_tokens][k]: the L2 norm of each chosen expert's
//            output row y_e = W_down(SiLU(W_gate x) * (W_up x)) as the
//            epilogue reads it, before the router weight; NaN for a row
//            whose routed experts did not run (kLastOnly);
//   kShared  f32 shared_norm[n_tokens], the shared expert's output norm
//            before its gate, and f32 shared_logit[n_tokens], the gate's
//            pre-sigmoid logit (the epilogue adds sigmoid(logit) * shared);
// and (version 3):
//   kTopK    with m = payload >> kTopKShift extra ranks
//            (GUFO_ROUTE_TRACE_TOPK=K > k gives m = K - k): f32
//            probs[n_tokens][k + m], the router softmax over all experts
//            before renormalization (the selection orders by it), for the k
//            chosen experts in slot order and then ranks k + 1 .. k + m;
//            i32 extra_ids[n_tokens][m], the experts of those ranks; f32
//            lse[n_tokens], the logits' log-sum-exp (logit = log p + lse).
//            Recomputed on the host from the router logits the selection
//            read (float exp, double sum); ranks past k use the same order
//            (probability, then lowest id). The routing does not change.
// A request marker has path kRequest, layer -1, n_tokens = prompt length,
// k = 0, position = first position the request computes, and no payload.
// A pass record (version 3) follows a traced pass's routing records, one per
// run (session) of the pass: path kPass, the run's flags, layer -1,
// n_tokens = the run's rows, k = 0, payload kPassInfo, the run's position,
// pass and session, then a PassInfo (24 bytes): the run's path, the sources
// of a verify chain's drafted tokens and their counts, and steady-clock
// nanoseconds at the pass's start and end (end after the stream drained).
// tools/route_trace/read_trace.py parses this format (versions 1 to 3).
//
// Research switch (changes outputs; not a trace): GUFO_MOE_SKIP_CONTRIB=f,
// 0 < f < 1, zeroes after the routed experts ran the router weight of each
// row's lowest-contribution experts (renormalized weight x output norm)
// whose cumulative share of the row's contribution stays below f; the kept
// weights are not renormalized. It simulates skipped expert reads for
// quality measurements, on every MoE layer (MTP block included), and like a
// trace runs passes eagerly. Unset, nothing changes.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

namespace gufo::models::qwen4exp::route_trace {

inline constexpr std::uint32_t kMagic = 0x31545247U;  // "GRT1"
inline constexpr std::uint16_t kVersion = 3;

enum class Path : std::uint8_t {
  kPrefill = 0,
  kDecode = 1,
  kVerify = 2,
  kDraft = 3,
  kRequest = 4,
  kPass = 5,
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
  kTopK = 1U << 2,    ///< then probs, extra_ids and lse (see above)
  kPassInfo = 1U << 3,  ///< a pass record's PassInfo
};
inline constexpr unsigned kTopKShift = 16;  ///< payload bits of m (<= 255)

/// Sources of a verify chain's drafted tokens (PassInfo::sources).
enum Source : std::uint8_t {
  kSourceMtp = 1U << 0,      ///< the MTP head
  kSourceLookup = 1U << 1,   ///< prompt lookup (n-gram copies)
  kSourceGrammar = 1U << 2,  ///< deterministic grammar prefixes
  kSourceDflash = 1U << 3,   ///< the DFlash2 drafter (instead of MTP)
};

/// A verify chain's drafted tokens by source (zero for other passes).
struct DraftLabel {
  std::uint8_t sources{0};
  std::uint16_t model{0};    ///< MTP (or DFlash2) drafts
  std::uint16_t lookup{0};   ///< prompt-lookup copies
  std::uint16_t grammar{0};  ///< grammar drafts
};

struct PassInfo {
  std::uint8_t path;  ///< the run's Path
  std::uint8_t sources;
  std::uint16_t model, lookup, grammar;
  std::int64_t start_ns, end_ns;  ///< steady clock
};
static_assert(sizeof(PassInfo) == 24);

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
/// shared (h.payload & kShared) 2 * n_tokens: the norms, then the logits;
/// `extra` (kTopK or kPassInfo) `extra_bytes` written as they are.
/// Flushed per record.
inline void Append(const Header& h, const std::int32_t* ids,
                   const float* weights, const float* norms = nullptr,
                   const float* shared = nullptr, const void* extra = nullptr,
                   std::size_t extra_bytes = 0) {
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
  if (extra_bytes != 0)
    std::fwrite(extra, 1, extra_bytes, file);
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

/// A positive integer environment variable, or 0.
inline long EnvCount(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr ? std::max(0L, std::strtol(v, nullptr, 10)) : 0;
}

/// GUFO_ROUTE_TRACE_TOPK (0 unset): the ranks a traced record covers.
inline std::uint32_t TopK() {
  static const auto k =
      static_cast<std::uint32_t>(std::min(EnvCount("GUFO_ROUTE_TRACE_TOPK"),
                                          1024L));
  return k;
}

/// The kTopK block of `rows` rows (see the format above): router logits
/// [rows][stride] (n_experts used), the chosen ids [rows][k], m extra ranks.
/// Returns probs [rows][k + m], extra ids [rows][m] and lse [rows].
struct TopKRows {
  std::vector<float> probs;
  std::vector<std::int32_t> extra;
  std::vector<float> lse;
};
inline TopKRows RankRows(const float* logits, std::size_t stride,
                         std::uint32_t n_experts, const std::int32_t* chosen,
                         std::uint32_t k, std::uint32_t m, std::uint32_t rows) {
  TopKRows out;
  out.probs.resize(std::size_t{rows} * (k + m));
  out.extra.resize(std::size_t{rows} * m);
  out.lse.resize(rows);
  std::vector<float> p(n_experts);
  std::vector<std::int32_t> order(n_experts);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* row = logits + r * stride;
    const float top = *std::max_element(row, row + n_experts);
    double sum = 0.0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      p[e] = std::exp(row[e] - top);
      sum += p[e];
    }
    for (auto& v : p)
      v = static_cast<float>(v / sum);
    out.lse[r] = static_cast<float>(top + std::log(sum));
    const std::int32_t* ids = chosen + std::size_t{r} * k;
    float* probs = out.probs.data() + std::size_t{r} * (k + m);
    for (std::uint32_t s = 0; s < k; ++s)
      probs[s] = ids[s] >= 0 && static_cast<std::uint32_t>(ids[s]) < n_experts
                     ? p[ids[s]]
                     : std::nanf("");
    // The ranks after the chosen ones: the others by probability, ties to
    // the lowest id.
    std::iota(order.begin(), order.end(), 0);
    const auto end = std::remove_if(order.begin(), order.end(), [&](int e) {
      return std::find(ids, ids + k, e) != ids + k;
    });
    const auto take =
        std::min<std::ptrdiff_t>(m, std::distance(order.begin(), end));
    std::partial_sort(order.begin(), order.begin() + take, end,
                      [&](int a, int b) {
                        return p[a] > p[b] || (p[a] == p[b] && a < b);
                      });
    for (std::uint32_t j = 0; j < m; ++j) {
      const bool have = static_cast<std::ptrdiff_t>(j) < take;
      out.extra[std::size_t{r} * m + j] = have ? order[j] : -1;
      probs[k + j] = have ? p[order[j]] : std::nanf("");
    }
  }
  return out;
}

/// GUFO_MOE_SKIP_CONTRIB (0 unset or outside (0, 1)): the share of each
/// row's contribution whose lowest experts are dropped (see above).
inline float SkipShare() {
  static const float f = [] {
    const char* v = std::getenv("GUFO_MOE_SKIP_CONTRIB");
    const float x = v != nullptr ? std::strtof(v, nullptr) : 0.0F;
    return x > 0.0F && x < 1.0F ? x : 0.0F;
  }();
  return f;
}

/// Whether passes must run eagerly (a trace or the skip switch).
inline bool Eager() {
  return On() || SkipShare() > 0.0F;
}

inline std::int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// The draft label of the verify chain `session` runs now (set by the
/// engine around its verify passes; traced runs only).
class DraftLabels {
public:
  static DraftLabel Get(const void* session) {
    const std::lock_guard lock(mutex());
    for (const auto& [s, label] : labels())
      if (s == session)
        return label;
    return {};
  }
  static void Set(const void* session, DraftLabel label) {
    const std::lock_guard lock(mutex());
    auto& all = labels();
    std::erase_if(all, [&](const auto& e) { return e.first == session; });
    if (label.sources != 0)
      all.emplace_back(session, label);
  }

private:
  static std::mutex& mutex() {
    static std::mutex m;
    return m;
  }
  static std::vector<std::pair<const void*, DraftLabel>>& labels() {
    static std::vector<std::pair<const void*, DraftLabel>> v;
    return v;
  }
};

/// Labels sessions' verify passes for this scope (no-op untraced).
class DraftScope {
public:
  DraftScope() = default;
  DraftScope(const DraftScope&) = delete;
  DraftScope& operator=(const DraftScope&) = delete;
  ~DraftScope() {
    for (const void* s : sessions_)
      DraftLabels::Set(s, {});
  }
  void Add(const void* session, DraftLabel label) {
    if (!On() || label.sources == 0) [[likely]]
      return;
    DraftLabels::Set(session, label);
    sessions_.push_back(session);
  }

private:
  std::vector<const void*> sessions_;
};

}  // namespace gufo::models::qwen4exp::route_trace
