#include "src/runtime/cache/checkpoint_schedule.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace gufo::cache;

namespace {

using Ages = std::vector<std::uint64_t>;

// One new turn: every kept checkpoint ages by one, the new turn's record
// is admitted at age 1, and the schedule drops until nothing may go.
// Returns the number dropped.
std::size_t Turn(Ages& ages, int d) {
  for (auto& age : ages)
    ++age;
  ages.insert(ages.begin(), 1);
  std::size_t dropped = 0;
  while (const auto drop = NextDoublingDrop(ages, d)) {
    ages.erase(ages.begin() + static_cast<std::ptrdiff_t>(*drop));
    ++dropped;
  }
  return dropped;
}

// The smallest x with F(x, d) >= t: how many a conversation of t turns
// keeps.
std::size_t ExpectedCount(std::uint64_t t, int d) {
  std::size_t x = 0;
  while (DoublingOffset(x, d) < t)
    ++x;
  return x;
}

void TestOffsets() {
  const std::vector<std::uint64_t> d1 = {1, 3, 7, 15, 31, 63, 127};
  for (std::size_t x = 0; x < d1.size(); ++x)
    assert(DoublingOffset(x + 1, 1) == d1[x]);
  const std::vector<std::uint64_t> d4 = {1,  2,  3,  4,  6,  8,  10, 12,
                                         16, 20, 24, 28, 36, 44, 52, 60};
  for (std::size_t x = 0; x < d4.size(); ++x)
    assert(DoublingOffset(x + 1, 4) == d4[x]);
  assert(DoublingOffset(0, 4) == 0 && DoublingOffset(7, 0) == 7);
  assert(DoublingOffset(100000, 1) == UINT64_MAX);
}

// Up to 1,024 turns: the caps hold, at most one record goes per turn, the
// count matches F, and the first turn's record stays the oldest.
void TestSchedule() {
  for (int d = 1; d <= 4; ++d) {
    Ages ages;
    for (std::uint64_t t = 1; t <= 1024; ++t) {
      assert(Turn(ages, d) <= 1);
      assert(DoublingHolds(ages, d));
      assert(ages.size() == ExpectedCount(t, d));
      assert(ages.back() == t);
    }
  }
}

// The ages the design's simulator printed (work/checkpoint-doubling/sim.py).
void TestKnownAges() {
  Ages ages;
  for (int t = 0; t < 50; ++t)
    Turn(ages, 4);
  assert((ages == Ages{1, 2, 3, 4, 6, 8, 10, 12, 14, 18, 22, 26, 34, 42, 50}));
  ages.clear();
  for (int t = 0; t < 200; ++t)
    Turn(ages, 1);
  assert((ages == Ages{1, 2, 4, 8, 24, 40, 72, 200}));
  ages.clear();
  for (int t = 0; t < 10; ++t)
    Turn(ages, 2);
  assert((ages == Ages{1, 2, 4, 6, 10}));
}

void TestEveryTurnAndNone() {
  Ages ages;
  for (int t = 0; t < 300; ++t)
    assert(Turn(ages, CheckpointDoubling::kEveryTurn) == 0);
  assert(ages.size() == 300);
  assert(!NextDoublingDrop(ages, CheckpointDoubling::kNone));
}

// Pressure removes one middle record: the schedule drops nothing that
// worsens it, holds again within 5 turns and keeps at most 3 more records
// than an undisturbed conversation meanwhile.
void TestSelfHeal() {
  std::size_t worst_turns = 0, worst_extra = 0;
  for (int d = 1; d <= 4; ++d)
    for (const int turns : {50, 200}) {
      Ages base;
      for (int t = 0; t < turns; ++t)
        Turn(base, d);
      for (std::size_t i = 0; i + 1 < base.size(); ++i) {
        Ages hurt = base, ref = base;
        hurt.erase(hurt.begin() + static_cast<std::ptrdiff_t>(i));
        bool healed = false;
        for (std::size_t k = 1; k < 40 && !healed; ++k) {
          Turn(hurt, d);
          Turn(ref, d);
          if (DoublingHolds(hurt, d)) {
            healed = true;
            worst_turns = std::max(worst_turns, k);
            if (hurt.size() > ref.size())
              worst_extra = std::max(worst_extra, hurt.size() - ref.size());
          }
        }
        assert(healed);
      }
    }
  assert(worst_turns <= 5 && worst_extra <= 3);
}

void TestBrokenInput() {
  assert(!NextDoublingDrop(Ages{}, 4));
  assert(!NextDoublingDrop(Ages{3}, 4));
  assert(!NextDoublingDrop(Ages{2, 2, 5}, 4));
  assert(!NextDoublingDrop(Ages{5, 3}, 4));
  assert(!DoublingHolds(Ages{2, 2}, 4));
}

}  // namespace

int main() {
  TestOffsets();
  TestSchedule();
  TestKnownAges();
  TestEveryTurnAndNone();
  TestSelfHeal();
  TestBrokenInput();
  std::puts("checkpoint_schedule_test: ok");
  return 0;
}
