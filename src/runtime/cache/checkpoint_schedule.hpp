#ifndef GUFO_CACHE_CHECKPOINT_SCHEDULE_HPP_
#define GUFO_CACHE_CHECKPOINT_SCHEDULE_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace gufo::cache {

// --checkpoint-doubling: how far apart a conversation's kept turn
// checkpoints may grow. Counting back from the newest, the x-th kept one is
// at most F(x, d) turns old, where F(0, d) = 0 and
// F(x, d) = 2^floor((x - 1) / d) + F(x - 1, d): the gap between kept
// checkpoints x - 1 and x doubles every d checkpoints. d = 0 keeps every
// turn; d = -1 keeps no turn checkpoints.
struct CheckpointDoubling {
  static constexpr int kEveryTurn = 0;
  static constexpr int kNone = -1;
  static constexpr int kDefault = 4;
  int d{kDefault};
};

// The process's --checkpoint-doubling setting, set once before a runner
// creates its cache: nullopt (the default) keeps Gufo's own retention.
void SetCheckpointDoubling(std::optional<CheckpointDoubling>) noexcept;
[[nodiscard]] std::optional<CheckpointDoubling>
CheckpointDoublingSetting() noexcept;

// Under a doubling setting, adjacent turns (agent tool round trips) share a
// turn checkpoint until the prompt grew by more than this many tokens since
// the conversation's last one.
inline constexpr std::size_t kCheckpointCoalesceTokens = 4096;

// The largest gap allowed between kept checkpoints x - 1 and x (x >= 1),
// in turns: 2^floor((x - 1) / d), 1 for d = 0; saturates instead of
// overflowing.
[[nodiscard]] std::uint64_t DoublingGapCap(std::size_t x, int d) noexcept;

// F(x, d): the most turns the x-th kept checkpoint may lie back.
[[nodiscard]] std::uint64_t DoublingOffset(std::size_t x, int d) noexcept;

// Whether `ages` meet every gap cap. An age is the number of turns from the
// live state back to a kept turn checkpoint: 1 for the newest turn's record
// once it is admitted. Newest first, each larger than the one before.
[[nodiscard]] bool DoublingHolds(std::span<const std::uint64_t> ages,
                                 int d) noexcept;

// The checkpoint a schedule step drops: the youngest whose removal keeps
// every gap within its cap, never the oldest (the conversation's anchor).
// Nullopt when none may go, for d = 0 (every turn kept), d = -1 (no turn
// records to schedule) and input that is not strictly increasing. Call it
// after each new turn record and again until it returns nullopt; a schedule
// that pressure broke drops nothing until it holds again.
[[nodiscard]] std::optional<std::size_t> NextDoublingDrop(
    std::span<const std::uint64_t> ages, int d) noexcept;

}  // namespace gufo::cache

#endif  // GUFO_CACHE_CHECKPOINT_SCHEDULE_HPP_
