#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_ROCM_I4R_EXPERTS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_ROCM_I4R_EXPERTS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// I4R128 routed experts (i4r_rotation.hpp) for a batch of tokens: one launch
/// for gate and up of every selected expert, one for down with the weighted
/// combine and the gated shared expert. Expert weights are in the layout
/// I4rRepack writes. Ids and weights are read on the device.
struct I4rExpertArgs {
  const std::uint8_t* gate;  ///< [n_experts][ff][hidden], repacked
  const std::uint8_t* up;    ///< [n_experts][ff][hidden], repacked
  const std::uint8_t* down;  ///< [n_experts][hidden][ff], repacked
  std::uint32_t n_experts;
  const __half* su_experts;  ///< [hidden]
  const __half* sv_gate;     ///< [ff]
  const __half* sv_up;       ///< [ff]
  const __half* su_down;     ///< [ff]
  const __half* sv_down;     ///< [hidden]
  const float* x;            ///< [n_tokens][hidden]
  const std::int32_t* ids;   ///< [n_tokens][used]
  const float* weights;      ///< [n_tokens][used]
  const float* shared_out;   ///< [n_tokens][hidden]
  const float* shared_gate;  ///< pre-sigmoid, token t at t * stride
  std::uint32_t shared_gate_stride;
  float* gate_part;         ///< [n_tokens * used][ff]
  float* up_part;           ///< [n_tokens * used][ff]
  float* down_part;         ///< [n_tokens * used][hidden]
  unsigned* up_counters;    ///< [n_tokens * used][ff / 128], zero
  unsigned* down_counters;  ///< [n_tokens][hidden / 128], zero
  float* out;               ///< [n_tokens][hidden]
  std::uint32_t hidden;
  std::uint32_t ff;
  std::uint32_t used;
  std::uint32_t n_tokens;
  /// Prompt-pass scratch (I4rPromptBatch); null: every batch takes the
  /// decode kernels.
  std::int32_t* group_offsets;  ///< [n_experts + 1]
  std::int32_t* group_cursor;   ///< [n_experts]
  std::int32_t* group_slots;    ///< [n_tokens * used]
  int2* group_items;            ///< [I4rPromptItems(slots, n_experts)]
  std::int32_t* group_n_items;  ///< [1]
  __half* xr;                   ///< [n_tokens][hidden]
  /// Prompt passes with f16 slot outputs (I4rRotatedSlots): down writes each
  /// slot's output already rotated (sv_down * H), leaves the weighted sum and
  /// the shared expert to the caller and skips its own combine.
  bool rotated_slots{false};
  /// F16 copy of x ([n_tokens][hidden]) for prompt passes; when set the input
  /// rotation reads it instead of x (whose F32 rows the mixer may skip when
  /// the epilogue is deferred).
  const __half* x_half{nullptr};
};

/// Batches wider than verify take the prompt-pass kernels.
[[nodiscard]] constexpr bool I4rPromptBatch(std::uint32_t n_tokens,
                                            std::uint32_t used) {
  return n_tokens > 32 || n_tokens * used > 256;
}
/// Whether I4rDown can leave rotated f16 slot outputs (rotated_slots) for a
/// batch: prompt passes on the f16 route, i.e. not GUFO_PRECISION=exact.
[[nodiscard]] bool I4rRotatedSlots(std::uint32_t n_tokens, std::uint32_t used,
                                   std::uint32_t hidden);
/// Most prompt-pass work items a batch of `slots` can list.
[[nodiscard]] constexpr std::uint32_t I4rPromptItems(std::uint32_t slots,
                                                     std::uint32_t n_experts) {
  return n_experts + (slots + 63) / 64;
}

/// Whether the kernels are built for this hidden size and expert width.
[[nodiscard]] bool I4rExpertsSupported(std::uint32_t hidden, std::uint32_t ff);
/// Leaves the down input of every slot in gate_part.
[[nodiscard]] bool I4rGateUp(const I4rExpertArgs& a, hipStream_t stream);
/// Reads gate_part and shared_out; writes out.
[[nodiscard]] bool I4rDown(const I4rExpertArgs& a, hipStream_t stream);
/// Measurement only (GUFO_ROUTE_TRACE), after I4rDown with the same args:
/// norms[slot] = the L2 norm of the slot's routed expert output as the
/// combine adds it, sv_down * H(down row) per 128-row block, before its
/// router weight. Reads down_part and sv_down; writes only `norms`.
[[nodiscard]] bool I4rSlotNorms(const I4rExpertArgs& a, float* norms,
                                hipStream_t stream);
/// Research switch (GUFO_MOE_SKIP_CONTRIB), after I4rSlotNorms filled
/// `norms`: zeroes the skipped slots' weights (MoeSkipContrib; a.weights is
/// the executor's routing scratch) and, unless rotated_slots leaves the sum
/// to the caller's epilogue, writes out again with them.
[[nodiscard]] bool I4rSkipContrib(const I4rExpertArgs& a, const float* norms,
                                  float share, hipStream_t stream);
/// Moves the codes of n_blocks GGUF blocks (66 bytes) to the front of dst and
/// their scales behind them. src and dst do not overlap.
[[nodiscard]] bool I4rRepack(const void* src, void* dst, std::size_t n_blocks,
                             hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_ROCM_I4R_EXPERTS_HPP_
