#include "src/runtime/hip/expert_stream/token_routes.hpp"

#include <algorithm>

namespace gufo::expert_stream {

void TokenRoutes::TokenUses::Add(uint32_t unit, uint64_t units) {
  if (dense.empty()) {
    // Grow at half load; past the dense row's size, promote to it.
    if ((used + 1) * 2 > sparse.size()) {
      const uint64_t grown = sparse.empty() ? 64 : sparse.size() * 2;
      std::vector<uint64_t> old;
      old.swap(sparse);
      if (grown * sizeof(uint64_t) > units * sizeof(uint16_t)) {
        dense.assign(units, 0);
        for (const uint64_t e : old)
          if (e != 0)
            dense[(e >> 32) - 1] = static_cast<uint16_t>(e);
      } else {
        sparse.assign(grown, 0);
        used = 0;
        for (const uint64_t e : old)
          if (e != 0) {
            const uint32_t u = static_cast<uint32_t>((e >> 32) - 1);
            for (uint64_t at = (u * 0x9E3779B1u) & (grown - 1);;
                 at = (at + 1) & (grown - 1))
              if (sparse[at] == 0) {
                sparse[at] = e;
                ++used;
                break;
              }
          }
      }
    }
  }
  if (!dense.empty()) {
    if (dense[unit] == UINT16_MAX) {
      // Halve the row's counts with its rows: the ratios stay.
      for (uint16_t& c : dense)
        c = static_cast<uint16_t>((c + 1) / 2);
      rows = (rows + 1) / 2;
    }
    ++dense[unit];
    return;
  }
  const uint64_t mask = sparse.size() - 1;
  for (uint64_t at = (unit * 0x9E3779B1u) & mask;; at = (at + 1) & mask) {
    uint64_t& e = sparse[at];
    if (e == 0) {
      e = (uint64_t{unit} + 1) << 32 | 1;
      ++used;
      return;
    }
    if ((e >> 32) == uint64_t{unit} + 1) {
      ++e;
      return;
    }
  }
}

void TokenRoutes::LearnLayer(const int32_t* row_tokens, uint32_t n_rows,
                             const int32_t* ids, uint32_t top_k, uint32_t layer,
                             uint32_t n_expert) {
  const bool open =
      layer == 0 || pass_tokens_.size() != n_rows ||
      !std::equal(pass_tokens_.begin(), pass_tokens_.end(), row_tokens);
  if (open) {
    pass_rows_.clear();
    pass_tokens_.assign(row_tokens, row_tokens + n_rows);
  }
  for (uint32_t t = 0; t < n_rows; ++t) {
    // Per row, as Learn: open the row, then add its picks.
    TokenUses* row;
    if (open) {
      row = &tokens_[static_cast<uint32_t>(row_tokens[t])];
      pass_rows_.push_back(row);
      if (layer == 0) {
        ++row->rows;
        ++rows_;
      }
    } else {
      row = pass_rows_[t];
    }
    for (uint32_t j = 0; j < top_k; ++j) {
      const int32_t id = ids[uint64_t{t} * top_k + j];
      if (id < 0 || id >= static_cast<int32_t>(n_expert))
        continue;
      const uint32_t unit = layer * n_expert + static_cast<uint32_t>(id);
      row->Add(unit, unit_uses_.size());
      ++unit_uses_[unit];
    }
  }
}

const TokenRoutes::TokenUses* TokenRoutes::Find(int32_t token_id) const {
  const auto it = tokens_.find(static_cast<uint32_t>(token_id));
  return it != tokens_.end() && it->second.rows > 0 ? &it->second : nullptr;
}

void TokenRoutes::AddAllShares(int32_t token_id, double weight,
                               double* out) const {
  if (const TokenUses* t = Find(token_id)) {
    // Only the units the token routed: the rest add 0.
    const double rows = t->rows;
    if (!t->dense.empty()) {
      for (uint64_t u = 0; u < t->dense.size(); ++u)
        if (t->dense[u])
          out[u] += weight * t->dense[u] / rows;
    } else {
      for (const uint64_t e : t->sparse)
        if (e != 0)
          out[(e >> 32) - 1] += weight * static_cast<uint32_t>(e) / rows;
    }
  } else if (rows_ > 0) {
    for (uint64_t u = 0; u < unit_uses_.size(); ++u)
      out[u] += weight * static_cast<double>(unit_uses_[u]) /
                static_cast<double>(rows_);
  }
}

uint64_t TokenRoutes::HostBytes() const {
  uint64_t bytes = 0;
  for (const auto& [id, t] : tokens_)
    bytes += t.sparse.size() * sizeof(uint64_t) +
             t.dense.size() * sizeof(uint16_t) + sizeof(t) + sizeof(id);
  return bytes;
}

void TokenRoutes::DraftProbabilities(const int32_t* tokens, uint32_t n,
                                     std::vector<float>* p) {
  std::fill(p->begin(), p->end(), 0.0f);
  sum_.assign(p->size(), 0.0);
  double decay = 1.0;
  for (uint32_t i = 0, k = 0; i < n && k < kDraftTokens; ++i) {
    if (tokens[i] < 0)
      continue;
    decay *= kDraftDecay;  // kDraftDecay^(k+1)
    AddAllShares(tokens[i], decay, sum_.data());
    ++k;
  }
  for (size_t u = 0; u < p->size(); ++u)
    (*p)[u] = static_cast<float>(std::min(1.0, sum_[u]));
}

}  // namespace gufo::expert_stream
