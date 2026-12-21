#pragma once

/* What each token id routes, for the expert store's draft recency
 * (Policy::draft_recency): learned online from every row the store prepares,
 * it turns a pass's drafted tokens into the chance that each expert is used
 * soon. */

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace gufo::expert_stream {

/* Per token id, its rows and how many of them routed each unit (layer *
 * experts + expert), plus every token's uses per unit. A token's share of a
 * unit, uses / rows, estimates P[the token routes it]; a token never seen
 * falls back to the overall rate, all uses of the unit / all rows. */
class TokenRoutes {
public:
  /* The drafted tokens a pass's probabilities read, and their decay. */
  static constexpr uint32_t kDraftTokens = 7;
  static constexpr double kDraftDecay = 0.83;

  explicit TokenRoutes(uint64_t units) : unit_uses_(units) {}
  /* One layer's picks for a pass: row t, whose token id is row_tokens[t],
   * routed ids[t * top_k + j] (negative or >= n_expert: none). Layer 0
   * opens each row. */
  void LearnLayer(const int32_t* row_tokens, uint32_t n_rows,
                  const int32_t* ids, uint32_t top_k, uint32_t layer,
                  uint32_t n_expert);
  /* p[unit] = min(1, sum over the first kDraftTokens valid ids k = 0.. of
   * kDraftDecay^(k+1) x P[tokens[k] routes the unit]); p holds every unit.
   * No valid ids leaves p at 0. */
  void DraftProbabilities(const int32_t* tokens, uint32_t n,
                          std::vector<float>* p);
  /* The learned table's host bytes. */
  [[nodiscard]] uint64_t HostBytes() const;

private:
  /* One token id's unit use counts over its rows: an open-addressed table
   * of (unit + 1, count) while small, then one count per unit. Counts and
   * rows halve together before a dense count would overflow. */
  struct TokenUses {
    uint32_t rows = 0;
    uint32_t used = 0;             // sparse entries in use
    std::vector<uint64_t> sparse;  // (unit + 1) << 32 | count; 0 = empty
    std::vector<uint16_t> dense;   // per unit, once promoted
    void Add(uint32_t unit, uint64_t units);
  };
  /* The token's entry when it has rows, else null (the overall rate). */
  [[nodiscard]] const TokenUses* Find(int32_t token_id) const;
  /* out[unit] += weight x token_id's share of each unit. */
  void AddAllShares(int32_t token_id, double weight, double* out) const;
  std::unordered_map<uint32_t, TokenUses> tokens_;
  std::vector<uint64_t> unit_uses_;  // every token's uses, per unit
  uint64_t rows_ = 0;                // rows learned
  /* The pass's row entries (element references survive rehashing). */
  std::vector<TokenUses*> pass_rows_;
  std::vector<int32_t> pass_tokens_;
  std::vector<double> sum_;  // DraftProbabilities' scratch
};

}  // namespace gufo::expert_stream
