// Writes a small trace through route_trace.hpp for analyze.py --self-test,
// which compiles this file and runs it with GUFO_ROUTE_TRACE set and
// GUFO_ROUTE_TRACE_LAYERS=3,40 (so the layer-5 record is filtered out).
#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/route_trace.hpp"

namespace rt = gufo::models::qwen4exp::route_trace;

namespace {

void Routes(rt::Path path, std::uint8_t flags, std::int32_t layer,
            std::int32_t n, std::int64_t position, std::uint64_t pass,
            bool norms) {
  if (!rt::LayerWanted(layer))
    return;
  const std::int32_t ids[] = {1, 2, 3, 4, 5, 6};
  const float weights[] = {0.5F, 0.25F, 0.25F, 0.5F, 0.25F, 0.25F};
  const float expert_norms[] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
  // Shared norms [n], then gate logits [n].
  const float shared[] = {7.0F, 8.0F, -1.0F, -2.0F};
  const rt::Header h{rt::kMagic,
                     rt::kVersion,
                     static_cast<std::uint8_t>(path),
                     flags,
                     layer,
                     n,
                     3,
                     norms ? rt::kNorms | rt::kShared : 0U,
                     position,
                     pass,
                     0x1234};
  rt::Append(h, ids, weights, norms ? expert_norms : nullptr,
             norms ? shared : nullptr);
}

}  // namespace

int main() {
  if (!rt::On())
    return 1;
  rt::Request(reinterpret_cast<const void*>(std::uintptr_t{0x1234}), 12, 4,
              true);
  Routes(rt::Path::kVerify, rt::kWide, 3, 2, 100, 9, true);
  Routes(rt::Path::kDecode, 0, 5, 1, 102, 9, true);
  Routes(rt::Path::kDraft, rt::kKvOnly, 40, 1, 101, 10, false);
  // Top-K: logits 0..7 for two rows (stride 9, the last column unused),
  // which chose {7, 6} and {0, 1}; three extra ranks.
  float logits[18];
  for (int r = 0; r < 2; ++r)
    for (int e = 0; e < 9; ++e)
      logits[r * 9 + e] = static_cast<float>(e);
  const std::int32_t chosen[] = {7, 6, 0, 1};
  const float weights[] = {0.6F, 0.4F, 0.5F, 0.5F};
  const auto ranked = rt::RankRows(logits, 9, 8, chosen, 2, 3, 2);
  std::vector<std::byte> extra;
  const auto put = [&](const auto& v) {
    const auto* b = reinterpret_cast<const std::byte*>(v.data());
    extra.insert(extra.end(), b, b + v.size() * sizeof(v[0]));
  };
  put(ranked.probs);
  put(ranked.extra);
  put(ranked.lse);
  const rt::Header top{rt::kMagic, rt::kVersion,
                       static_cast<std::uint8_t>(rt::Path::kDecode),
                       0, 3, 2, 2, rt::kTopK | (3U << rt::kTopKShift), 200,
                       11, 0x1234};
  rt::Append(top, chosen, weights, nullptr, nullptr, extra.data(),
             extra.size());
  // A verify pass's record: one MTP draft and two lookup copies.
  const rt::PassInfo info{static_cast<std::uint8_t>(rt::Path::kVerify),
                          rt::kSourceMtp | rt::kSourceLookup,
                          1,
                          2,
                          0,
                          100,
                          105};
  const rt::Header pass{rt::kMagic, rt::kVersion,
                        static_cast<std::uint8_t>(rt::Path::kPass),
                        0, -1, 4, 0, rt::kPassInfo, 300, 12, 0x1234};
  rt::Append(pass, nullptr, nullptr, nullptr, nullptr, &info, sizeof(info));
  return 0;
}
