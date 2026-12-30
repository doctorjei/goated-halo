#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_FORMATS_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_FORMATS_HIP_HPP_

#include <cstddef>
#include <type_traits>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/rocm/goat_expert_format.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/nvfp4_expert_format.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

// The formats the expert kernels (i4r_experts.hip.cpp) run. A kernel is
// a template over a format and knows nothing else about it; a new format is a
// struct with the members below and a line in ExpertFormats. All decode at
// compile time: a kernel is built per format.
//
//   kType              the GGUF tensor type
//   kRotated           whether the matrix is stored rotated on both sides
//                      (i4r_rotation.hpp); a layer's three formats agree
//   kInputSums         whether Lane::Dot reads the input's sums
//   Row<NB>            row `row` of expert `expert`, NB blocks of 128 weights
//   Lane<NB>           what quarter q of a row needs for its dot product, in
//                      registers. Repeat() before each use makes the compiler
//                      unpack the codes there, not once for all of them.
//     Dot(xs, sums)    the quarter's part of row * input. xs is the input,
//                      rotated if kRotated, as Stage leaves it, sums[4 b + j]
//                      the sum of values 32 j.. of its block b.
//   Block              one block of a row, decoded as it is used
//     Load(row, b)
//     Weights(q, part) f16 weights 16 part.. of the block, where q = part % 4
//                      is a compile-time constant
//
// and a rotated one, for the kernels that own whole tiles, also with
//
//   Row<NB>::SlabBytes(rows)      bytes of an expert's matrix
//   Row<NB>(matrix, rows, row)    a row of the matrix at `matrix`
//   Quarter<NB>        quarter q of a row as stored, in registers that a loop
//                      can index: kParts parts of kPart blocks
//     Load(row, q)     requests all of it
//     Replace(row, b, q), Await(b)
//                      the same block by block, where blocks are unrolled:
//                      registers take the next row's after their last use, and
//                      a block's are waited for before they are used
//     NextPart()       on to the next kPart blocks
//   Operands           what Open takes besides weights, once per kernel
//   Open(quarter, b, q, operands)
//                      quarter q of block b, unpacked
//     Dot(xs, sums, q, acc)
//                      acc plus its part of row * input, both the block's
//
// Kernels share a format's members. Where a measurement shows that one kernel
// needs its own, derive from the format, replace that member and launch the
// kernel with the derived struct; the format and the other kernels stay as is.

/// Row widths kernels are built for, in blocks of 128.
template<int... NB>
struct Widths {};

/// A format with the hidden sizes and expert widths its kernels are built for.
template<class F, class HiddenWidths, class FfWidths>
struct ExpertFormat {
  using Format = F;
  using Hidden = HiddenWidths;
  using Ff = FfWidths;
};

template<class... Entries>
struct FormatList {};

/// `F` for hidden 2,048 and ff 512 (Qwen4), 2,560 and 640 (Flash-Next).
template<class F>
using ModelExperts = ExpertFormat<F, Widths<16, 20>, Widths<4, 5>>;

/// The list, with every Goat format.
template<std::size_t... I>
auto ListExpertFormats(std::index_sequence<I...>)
    -> FormatList<ModelExperts<Goat<quant::kGoatFormats[I]>>...,
                  ModelExperts<Nvfp4>>;
using ExpertFormats = decltype(ListExpertFormats(
    std::make_index_sequence<quant::kGoatFormats.size()>{}));

/// Whether the listed format of type `type` is stored rotated.
template<class... Entries>
constexpr bool RotatedExperts(FormatList<Entries...>, std::uint32_t type) {
  return ((type == Entries::Format::kType && Entries::Format::kRotated) || ...);
}

/// Calls fn.operator()<NB, Format>() for the listed format of type `type` and
/// its width of `width` weights (a hidden size with kHidden, else an expert
/// width). False when the list has none.
template<bool kHidden, class Fn, class... Entries>
bool WithExpertFormat(FormatList<Entries...>, std::uint32_t type,
                      std::uint32_t width, Fn&& fn) {
  const auto at = [&]<class F, int... NB>(Widths<NB...>) {
    return ((width == NB * 128 && (fn.template operator()<NB, F>(), true)) ||
            ...);
  };
  const auto entry = [&]<class E>() {
    using Listed =
        std::conditional_t<kHidden, typename E::Hidden, typename E::Ff>;
    return type == E::Format::kType &&
           at.template operator()<typename E::Format>(Listed{});
  };
  return (entry.template operator()<Entries>() || ...);
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_FORMATS_HIP_HPP_
