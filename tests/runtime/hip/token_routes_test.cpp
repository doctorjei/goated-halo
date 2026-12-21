// TokenRoutes (expert store draft recency): learned shares per token, the
// overall rate for a token never seen, the decay over drafted tokens and the
// cap at 1.
#include "src/runtime/hip/expert_stream/token_routes.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace es = gufo::expert_stream;

namespace {
int g_fail = 0;
#define REQUIRE(c)                                                      \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                         \
    }                                                                   \
  } while (0)

bool Near(double a, double b) {
  return std::fabs(a - b) < 1e-6;
}
}  // namespace

int main() {
  // 2 layers x 4 experts = 8 units; top_k 2.
  constexpr uint32_t kExperts = 4, kTopK = 2, kUnits = 8;
  const double d1 = es::TokenRoutes::kDraftDecay;
  const double d2 = d1 * es::TokenRoutes::kDraftDecay;
  es::TokenRoutes routes(kUnits);
  std::vector<float> p(kUnits, -1.0f);

  // Nothing learned: no shares at all.
  const int32_t one[] = {5};
  routes.DraftProbabilities(one, 1, &p);
  for (float v : p)
    REQUIRE(v == 0.0f);

  // A pass of two rows, tokens 5 and 7, over both layers.
  const int32_t pass[] = {5, 7};
  const int32_t layer0[] = {0, 1, 0, 2};   // token 5: 0,1; token 7: 0,2
  const int32_t layer1[] = {3, -1, 1, 3};  // token 5: 3 (one slot dropped)
  routes.LearnLayer(pass, 2, layer0, kTopK, 0, kExperts);
  routes.LearnLayer(pass, 2, layer1, kTopK, 1, kExperts);
  // A second pass of token 5 alone: layer 0 routes 0 and 3.
  const int32_t layer0b[] = {0, 3};
  routes.LearnLayer(one, 1, layer0b, kTopK, 0, kExperts);

  // Token 5: two rows; unit 0 twice, units 1, 3 and 7 (layer 1, expert 3)
  // once each.
  routes.DraftProbabilities(one, 1, &p);
  REQUIRE(Near(p[0], d1 * 2 / 2));
  REQUIRE(Near(p[1], d1 * 1 / 2));
  REQUIRE(Near(p[3], d1 * 1 / 2));
  REQUIRE(Near(p[7], d1 * 1 / 2));
  REQUIRE(p[2] == 0.0f && p[4] == 0.0f && p[5] == 0.0f && p[6] == 0.0f);

  // A token never seen takes the overall rate: all uses / all rows (3).
  const int32_t unseen[] = {9};
  routes.DraftProbabilities(unseen, 1, &p);
  REQUIRE(Near(p[0], d1 * 3 / 3));  // unit 0: rows of 5, 7 and 5
  REQUIRE(Near(p[2], d1 * 1 / 3));
  REQUIRE(Near(p[5], d1 * 1 / 3));  // token 7's layer 1, expert 1

  // Two drafted tokens decay; negative ids are skipped, not counted.
  const int32_t drafts[] = {-1, 7, 5};
  routes.DraftProbabilities(drafts, 3, &p);
  REQUIRE(Near(p[2], d1 * 1.0));    // token 7 only
  REQUIRE(Near(p[1], d2 * 1 / 2));  // token 5 only
  REQUIRE(Near(p[3], d2 * 1 / 2));  // token 5 only (layer 0, expert 3)
  REQUIRE(p[0] == 1.0f);            // both: d1 + d2 > 1, capped

  // Many drafts of one token: the sum is capped at 1; past kDraftTokens
  // valid ids nothing more is read.
  std::vector<int32_t> many(20, 7);
  routes.DraftProbabilities(many.data(), static_cast<uint32_t>(many.size()),
                            &p);
  REQUIRE(p[0] == 1.0f);
  double seven = 0, decay = 1;
  for (uint32_t k = 0; k < es::TokenRoutes::kDraftTokens; ++k)
    seven += (decay *= es::TokenRoutes::kDraftDecay);
  REQUIRE(seven > 1.0);
  REQUIRE(routes.HostBytes() > 0);

  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::puts("token_routes_test: ok");
  return 0;
}
