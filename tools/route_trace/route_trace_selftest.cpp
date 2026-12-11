// Writes a small trace through route_trace.hpp for analyze.py --self-test,
// which compiles this file and runs it with GUFO_ROUTE_TRACE set and
// GUFO_ROUTE_TRACE_LAYERS=3,40 (so the layer-5 record is filtered out).
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/route_trace.hpp"

namespace rt = gufo::models::qwen4exp::route_trace;

namespace {

void Routes(rt::Path path, std::uint8_t flags, std::int32_t layer,
            std::int32_t n, std::int64_t position, std::uint64_t pass) {
  if (!rt::LayerWanted(layer))
    return;
  const std::int32_t ids[] = {1, 2, 3, 4, 5, 6};
  const float weights[] = {0.5F, 0.25F, 0.25F, 0.5F, 0.25F, 0.25F};
  const rt::Header h{rt::kMagic,
                     rt::kVersion,
                     static_cast<std::uint8_t>(path),
                     flags,
                     layer,
                     n,
                     3,
                     0,
                     position,
                     pass,
                     0x1234};
  rt::Append(h, ids, weights);
}

}  // namespace

int main() {
  if (!rt::On())
    return 1;
  rt::Request(reinterpret_cast<const void*>(std::uintptr_t{0x1234}), 12, 4,
              true);
  Routes(rt::Path::kVerify, rt::kWide, 3, 2, 100, 9);
  Routes(rt::Path::kDecode, 0, 5, 1, 102, 9);
  Routes(rt::Path::kDraft, rt::kKvOnly, 40, 1, 101, 10);
  return 0;
}
