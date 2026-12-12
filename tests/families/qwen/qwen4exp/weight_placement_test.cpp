#include "src/families/qwen/qwen4exp_engine/weight_placement.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qfn = gufo::models::qwen4exp;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

qfn::TensorRef Rows(std::uint64_t cols) {
  qfn::TensorRef t;
  t.cols = cols;
  t.rows = 4;
  return t;
}

}  // namespace

int main() {
  // Rows of whole 256-element k-iterations stay inside the tensor; the
  // Flash-Next down projections (K = 640) and HC up (K = 320) do not.
  Check(qfn::ReadsWithinTensor(Rows(2560)), "K 2560 reads within");
  Check(qfn::ReadsWithinTensor(Rows(256)), "K 256 reads within");
  Check(!qfn::ReadsWithinTensor(Rows(640)), "K 640 over-reads");
  Check(!qfn::ReadsWithinTensor(Rows(320)), "K 320 over-reads");
  Check(!qfn::ReadsWithinTensor(Rows(4)), "K 4 over-reads");

  std::string error;
  gufo::ext::ParsedOptions options;
  Check(
      qfn::ParseWeightPlacement(options, &error) == qfn::WeightPlacement::kCopy,
      "absent option copies");
  options["--weights-placement"] = std::string("auto");
  Check(
      qfn::ParseWeightPlacement(options, &error) == qfn::WeightPlacement::kAuto,
      "auto parses");
  options["--weights-placement"] = std::string("copy");
  Check(
      qfn::ParseWeightPlacement(options, &error) == qfn::WeightPlacement::kCopy,
      "copy parses");
  options["--weights-placement"] = std::string("in-place");
  Check(!qfn::ParseWeightPlacement(options, &error).has_value() &&
            error.find("in-place") != std::string::npos,
        "other spellings are refused");

  constexpr std::uintptr_t kPage = 4096;
  constexpr std::uintptr_t kBase = 0x100000;
  // Shard 0: two tensors sharing a page merge; one 3 pages later stays apart
  // with no gap allowance and merges with one. Shard 1 never merges with 0.
  const std::vector<qfn::ShardRange> ranges{
      {.shard = 1, .begin = kBase + 100, .end = kBase + 200},
      {.shard = 0, .begin = kBase + 5000, .end = kBase + 6000},
      {.shard = 0, .begin = kBase + 100, .end = kBase + 4500},
      {.shard = 0, .begin = kBase + 5 * kPage + 32, .end = kBase + 6 * kPage},
      {.shard = 0, .begin = kBase + 7, .end = kBase + 7},
  };
  const auto tight = qfn::MergeShardRanges(ranges, kPage, 0);
  Check(tight.size() == 3, "tight merge keeps three ranges");
  if (tight.size() == 3) {
    Check(tight[0].shard == 0 && tight[0].begin == kBase &&
              tight[0].end == kBase + 2 * kPage,
          "page-sharing tensors merge and round out");
    Check(tight[1].shard == 0 && tight[1].begin == kBase + 5 * kPage &&
              tight[1].end == kBase + 6 * kPage,
          "distant tensor stays apart");
    Check(tight[2].shard == 1 && tight[2].begin == kBase &&
              tight[2].end == kBase + kPage,
          "other shard stays apart");
    Check(qfn::FindShardRange(tight, 0, kBase + 5000, kBase + 6000) == 0,
          "finds the first range");
    Check(qfn::FindShardRange(tight, 0, kBase + 5 * kPage + 32,
                              kBase + 6 * kPage) == 1,
          "finds the second range");
    Check(!qfn::FindShardRange(tight, 0, kBase + kPage, kBase + 3 * kPage),
          "a tensor past a range's end is not found");
    Check(!qfn::FindShardRange(tight, 0, kBase + 3 * kPage, kBase + 4 * kPage),
          "a gap is not found");
    Check(qfn::FindShardRange(tight, 1, kBase + 100, kBase + 200) == 2,
          "finds by shard");
    Check(!qfn::FindShardRange(tight, 2, kBase, kBase + 1), "unknown shard");
  }
  const auto loose = qfn::MergeShardRanges(ranges, kPage, 3 * kPage);
  Check(loose.size() == 2 && loose[0].end == kBase + 6 * kPage,
        "ranges within the gap merge");

  qfn::PlacementTally tally;
  tally.Add(qfn::PlacementClass::kInPlace, std::uint64_t{3} << 30);
  tally.Add(qfn::PlacementClass::kPartialRows, std::uint64_t{1} << 30);
  const auto line = tally.Format();
  Check(line.find("3.000 GiB in place (1 tensors), 1.000 GiB copied: "
                  "zero-tailed view not mapped, locked or registered "
                  "1.000 GiB (1)") == 0,
        line.c_str());
  return failures == 0 ? 0 : 1;
}
