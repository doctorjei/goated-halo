// DFlash2 cycle costs, measured when the model loads
// (Model::MeasureDflash2Costs).
//
// The widths a drafter verifies trade the chance that drafts survive against
// what a wider verification pass costs on this machine (dflash2_policy.hpp).
// Scratch sessions hold a short English prompt; every point is a real pass of
// the serving path (verification passes with their rollbacks, the drafter's
// proposals), the median of a few after a warm-up. A pass keeps one token, so
// the sessions stay at short context. Timings vary by a few percent from one
// load to the next, so the table is measured once and kept in the cost cache
// (ModelOptions::cost_cache_directory), keyed by the GPU, its driver and
// runtime, this executable and the model and drafter files: later loads read
// the same table, and a seeded sampled request replays the same widths.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/platform/os_info.hpp"
#include "gufo/ext/sha256.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp {
namespace {

constexpr int kWarmup = 1;
constexpr int kRuns = 5;
constexpr std::uint32_t kPrompt = 128;
// Ordinary prose: the experts a verified row routes to, and so a wider pass's
// cost, depend on the text.
constexpr std::string_view kText =
    "The river town woke slowly that spring. Before dawn the bakers lit their "
    "ovens, and by the time the first barges pushed off from the stone quay "
    "the smell of bread had reached the market square. Merchants argued over "
    "the price of wool, children ran between the stalls, and an old clerk at "
    "the customs house counted crates with the patience of a man who had seen "
    "every kind of cargo. In the afternoon a letter arrived from the capital: "
    "the council would rebuild the bridge that the winter floods had broken, "
    "and it needed carpenters, masons and anyone who could keep accounts. The "
    "news spread quickly. Some families hoped for steady wages through the "
    "summer; others worried that the work would bring strangers and higher "
    "rents. That evening the tavern was full. People drew plans on the tables "
    "with wet fingers, estimated how much timber the new arches would need, "
    "and wondered whether the engineer sent from the capital would listen to "
    "the boatmen, who knew better than anyone where the current ran strongest "
    "and where the ice piled up each February. By midnight they had agreed on "
    "one thing: whatever the council decided, the town would have to explain "
    "the river to the people who came to tame it.";

void Fail(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr)
    *error_msg =
        std::string("DFlash2 cost measurement: ") + std::string(message);
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

constexpr std::string_view kMagic = "GUFO-DRAFT-COSTS-1";
constexpr int kValues = 21;  // one[1..8], base[1..8], slope[3], draft x2

// A file's path, size and last write: a rebuilt or replaced file measures
// again.
std::string Stamp(const std::filesystem::path& file) {
  std::error_code ec;
  const auto path = std::filesystem::absolute(file, ec);
  const auto size = std::filesystem::file_size(file, ec);
  const auto time = std::filesystem::last_write_time(file, ec);
  return path.string() + ':' + std::to_string(size) + ':' +
         std::to_string(time.time_since_epoch().count());
}

// What the costs depend on: the GPU, its driver and runtime, the engine's
// code (this executable) and the model and drafter files.
std::string CostKey(const std::string& model, const std::string& drafter) {
  int device = 0, driver = 0, runtime = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&prop, device) != hipSuccess)
    return {};
  (void)hipDriverGetVersion(&driver);
  (void)hipRuntimeGetVersion(&runtime);
  return std::string("gpu=") + prop.name + " " + prop.gcnArchName +
         " driver=" + std::to_string(driver) +
         " runtime=" + std::to_string(runtime) +
         " exe=" + Stamp(platform::ExecutablePath()) +
         " model=" + Stamp(model) + " drafter=" + Stamp(drafter);
}

std::array<double*, kValues> Fields(Dflash2PolicyTable& t) {
  return {&t.one[1],           &t.one[2],   &t.one[3],   &t.one[4],
          &t.one[5],           &t.one[6],   &t.one[7],   &t.one[8],
          &t.base[1],          &t.base[2],  &t.base[3],  &t.base[4],
          &t.base[5],          &t.base[6],  &t.base[7],  &t.base[8],
          &t.slope[0],         &t.slope[1], &t.slope[2], &t.draft,
          &t.draft_per_session};
}

bool ReadCosts(const std::filesystem::path& file, const std::string& key,
               Dflash2PolicyTable& t) {
  std::ifstream in(file);
  std::string magic, stored, values;
  if (!std::getline(in, magic) || magic != kMagic ||
      !std::getline(in, stored) || stored != key || !std::getline(in, values))
    return false;
  std::istringstream row(values);
  Dflash2PolicyTable read = t;
  for (double* v : Fields(read))
    if (!(row >> *v) || !std::isfinite(*v) || *v < 0)
      return false;
  t = read;
  return true;
}

// A complete file or none, as the warm system prompt's: a sibling, renamed.
void SaveCosts(const std::filesystem::path& file, const std::string& key,
               Dflash2PolicyTable& t) {
  std::error_code ec;
  std::filesystem::create_directories(file.parent_path(), ec);
  auto tmp = file;
  tmp += ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    out << kMagic << '\n' << key << '\n';
    char v[32];
    for (double* x : Fields(t)) {
      std::snprintf(v, sizeof v, "%.4f ", *x);
      out << v;
    }
    out << '\n';
    if (!out)
      return;
  }
  std::filesystem::rename(tmp, file, ec);
}

void PrintCosts(const Dflash2PolicyTable& t, const std::string& how) {
  char line[512];
  std::snprintf(line, sizeof line,
                "(ms): one %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f; base %.2f "
                "%.2f %.2f %.2f %.2f %.2f %.2f %.2f; slope %.2f %.2f %.2f; "
                "draft %.2f + %.2f per session\n",
                t.one[1], t.one[2], t.one[3], t.one[4], t.one[5], t.one[6],
                t.one[7], t.one[8], t.base[1], t.base[2], t.base[3], t.base[4],
                t.base[5], t.base[6], t.base[7], t.base[8], t.slope[0],
                t.slope[1], t.slope[2], t.draft, t.draft_per_session);
  std::cerr << "DFlash2 costs " << how << ' ' << line;
}

}  // namespace

bool Model::MeasureDflash2Costs(const std::string& model_path,
                                std::string* error_msg) {
  const auto& priors = options_.traits->dflash2_priors();
  d2_policy_ = {};
  d2_policy_.greedy_prior = priors.greedy_prior;
  d2_policy_.sampled_prior = priors.sampled_prior;
  d2_policy_.long_run_rate = priors.long_run_rate;

  const std::string key = CostKey(model_path, options_.dflash_model_path);
  std::filesystem::path file;
  if (!options_.cost_cache_directory.empty() && !key.empty()) {
    const std::string id = crypto::Sha256Hex(
        {reinterpret_cast<const std::uint8_t*>(key.data()), key.size()});
    file = options_.cost_cache_directory / "draft-costs-v1" /
           (id.substr(0, 32) + ".txt");
    if (ReadCosts(file, key, d2_policy_)) {
      PrintCosts(d2_policy_, "read from " + file.string());
      return true;
    }
  }

  const auto started = std::chrono::steady_clock::now();
  std::vector<std::int32_t> text = Tokenize(kText);
  constexpr int kSessions = Dflash2::kMaxSessions;
  // Each session starts kSessions tokens apart, and each timed pass keeps one
  // token; repeat the text until every session has enough.
  const std::size_t need = kPrompt + kSessions + 512;
  if (text.empty()) {
    Fail(error_msg, "empty prompt");
    return false;
  }
  for (std::size_t i = 0; text.size() < need; ++i)
    text.push_back(text[i]);
  const std::uint32_t context =
      std::min<std::uint32_t>(options_.max_context, 2048);

  std::vector<std::unique_ptr<Session>> sessions;
  std::vector<std::size_t> cursor;
  for (int i = 0; i < kSessions; ++i) {
    auto s = CreateSession(core::SessionMode::kSpeculative, context, error_msg);
    if (!s)
      return false;
    const auto from = static_cast<std::size_t>(i);
    if (!s->Sync(std::span(text).subspan(from, kPrompt), error_msg))
      return false;
    sessions.push_back(std::move(s));
    cursor.push_back(from + kPrompt);
  }
  auto& exec = *executor_;
  const hipStream_t stream = exec.stream();
  const auto chain = [&](int i, int rows) {
    return std::span<const std::int32_t>(text).subspan(cursor[i], rows);
  };
  // Times `pass` (which must leave the stream's work queued or done) to the
  // end of the stream's work, `kWarmup` + `kRuns` times; the median.
  const auto time = [&](auto&& pass) -> double {
    std::vector<double> ms;
    for (int run = 0; run < kWarmup + kRuns; ++run) {
      if (hipStreamSynchronize(stream) != hipSuccess)
        return -1;
      const auto t0 = std::chrono::steady_clock::now();
      if (!pass())
        return -1;
      if (hipStreamSynchronize(stream) != hipSuccess)
        return -1;
      const std::chrono::duration<double, std::milli> dt =
          std::chrono::steady_clock::now() - t0;
      if (run >= kWarmup)
        ms.push_back(dt.count());
    }
    return Median(std::move(ms));
  };
  // A verification pass of `n` sessions with `rows` rows each, then the
  // rollback to its first row (as when every draft is rejected).
  const auto verify = [&](int n, int rows) {
    return time([&] {
      exec.ClearDflashFeatures(false);
      const auto mode = rows > 1 ? rocm::Executor::ForwardMode::kVerify
                                 : rocm::Executor::ForwardMode::kDecode;
      if (n == 1) {
        if (!exec.Forward(*sessions[0]->session_, chain(0, rows),
                          static_cast<std::uint32_t>(rows), nullptr, mode,
                          error_msg))
          return false;
      } else {
        std::vector<rocm::Executor::BatchItem> items;
        for (int i = 0; i < n; ++i)
          items.push_back(
              {sessions[i]->session_.get(), chain(i, rows), rows > 1});
        if (!exec.ForwardBatch(items, error_msg))
          return false;
      }
      for (int i = 0; i < n; ++i) {
        if (rows > 1 && !exec.Rollback(*sessions[i]->session_, 1, error_msg))
          return false;
        ++cursor[i];
      }
      return true;
    });
  };
  // The drafter's proposals for `n` sessions (seven drafts each, greedy).
  const auto draft = [&](int n) {
    return time([&] {
      std::vector<Dflash2::Request> rq(n);
      for (int i = 0; i < n; ++i) {
        auto& s = *sessions[i];
        const std::int32_t anchor = text[cursor[i]];
        rq[i].st = &s.d2_;
        rq[i].anchor = anchor;
        rq[i].subset = s.D2DraftSubset(anchor);
        rq[i].pos = s.session_->position();
        rq[i].n = Dflash2::kMaxDraft;
      }
      try {
        dflash_->Propose(stream, rq);
      } catch (const std::exception& e) {
        Fail(error_msg, e.what());
        return false;
      }
      return true;
    });
  };

  std::array<double, 9> one{}, base{};
  for (int rows = 1; rows <= 8; ++rows)
    if ((one[rows] = verify(1, rows)) < 0)
      return false;
  base[1] = one[1];
  for (int n = 2; n <= kSessions; ++n)
    if ((base[n] = verify(n, 1)) < 0)
      return false;
  // Each further row at 3, 4 and 8 sessions: two and three rows each,
  // fitted through the one-row pass (Dflash2Costs::Verify's line).
  std::array<double, 3> slope{};
  const int slope_sessions[3] = {3, 4, kSessions};
  for (int k = 0; k < 3; ++k) {
    const int n = slope_sessions[k];
    const double two = verify(n, 2), three = verify(n, 3);
    if (two < 0 || three < 0)
      return false;
    slope[k] =
        std::max(0.0, ((two - base[n]) + 2 * (three - base[n])) / (5.0 * n));
  }
  const double draft1 = draft(1), draft_all = draft(kSessions);
  if (draft1 < 0 || draft_all < 0)
    return false;

  // Steps of 1% of the one-row pass; never cheaper with more rows or sessions.
  const double step = std::max(0.01, std::round(one[1]) / 100.0);
  const auto round = [&](double ms) { return std::round(ms / step) * step; };
  for (int r = 1; r <= 8; ++r) {
    d2_policy_.one[r] = round(std::max(one[r], one[r - 1]));
    d2_policy_.base[r] = round(std::max(base[r], base[r - 1]));
  }
  for (int k = 0; k < 3; ++k)
    d2_policy_.slope[k] = round(slope[k]);
  d2_policy_.draft = round(draft1);
  d2_policy_.draft_per_session =
      round(std::max(0.0, (draft_all - draft1) / (kSessions - 1)));

  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - started;
  char how[64];
  std::snprintf(how, sizeof how, "measured in %.1f s", took.count());
  PrintCosts(d2_policy_, how);
  if (!file.empty())
    SaveCosts(file, key, d2_policy_);
  return true;
}

}  // namespace gufo::models::qwen4exp
