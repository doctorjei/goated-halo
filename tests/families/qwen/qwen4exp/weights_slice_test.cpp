// SliceRows: row views of fused tensors, HT4 ones with their own rotation;
// HasEncodedWeights.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/quant/ht4_store.hpp"

namespace q = gufo::models::qwen4exp;
using gufo::core::GgmlType;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

constexpr std::uint64_t kCols = 256;
constexpr std::uint64_t kRows = 384;  // three 128-row bands

/// An f16 vector of `n` entries.
q::TensorRef Vector(const std::vector<std::uint16_t>& v) {
  return q::TensorRef{
      .data = v.data(), .type = GgmlType::kF16, .cols = v.size()};
}

/// f16 bits of a random magnitude in [0.5, 2) with a random sign: sv carries
/// each row's scale, su a sign.
std::vector<std::uint16_t> RandomHalves(std::size_t n, std::mt19937& rng) {
  std::vector<std::uint16_t> v(n);
  for (auto& h : v) {
    const auto bits = static_cast<std::uint16_t>(rng());
    h = static_cast<std::uint16_t>((bits & 0x8000U) | 0x3800U |
                                   (bits & 0x7FFU));
  }
  return v;
}

/// Rows of `t` decoded with its own state.
std::vector<float> Decode(const q::TensorRef& t) {
  const auto& s = *static_cast<const q::EncodedDense*>(t.format_state);
  std::vector<float> out(t.cols * t.rows);
  std::string error;
  if (s.su.cols != t.cols || s.sv.cols != t.rows ||
      !gufo::quant::DecodeHt4(t.data, t.cols, t.rows,
                              static_cast<const std::uint16_t*>(s.su.data),
                              static_cast<const std::uint16_t*>(s.sv.data),
                              out.data(), &error, 1)) {
    std::fprintf(stderr, "decode failed: %s\n", error.c_str());
    return {};
  }
  return out;
}

void TestHt4() {
  std::mt19937 rng(1234);
  // Any bytes are valid trellis codes.
  std::vector<std::uint8_t> payload(kRows * kCols / 2);
  for (auto& b : payload)
    b = static_cast<std::uint8_t>(rng());
  const auto su = RandomHalves(kCols, rng);
  const auto sv = RandomHalves(kRows, rng);
  std::deque<q::EncodedDense> states;
  const q::EncodedDense& whole_state = states.emplace_back(q::EncodedDense{
      .type = GgmlType::kHT4, .su = Vector(su), .sv = Vector(sv)});
  const q::TensorRef whole{.data = payload.data(),
                           .type = GgmlType::kHT4,
                           .cols = kCols,
                           .rows = kRows,
                           .file_offset = 4096,
                           .format_state = &whole_state};
  const auto all = Decode(whole);
  Check(all.size() == kCols * kRows, "whole tensor decodes");

  const q::TensorRef head = q::SliceRows(whole, 0, 128, &states);
  const q::TensorRef tail = q::SliceRows(whole, 128, 256, &states);
  Check(!head.empty() && !tail.empty(), "band-aligned slices bind");
  Check(head.format_state != whole.format_state &&
            tail.format_state != whole.format_state &&
            head.format_state != tail.format_state,
        "each HT4 slice has its own state");
  Check(tail.data == payload.data() + 128 * kCols / 2 &&
            tail.file_offset == 4096 + 128 * kCols / 2 && tail.rows == 256,
        "tail views its own rows");
  const auto& ts = *static_cast<const q::EncodedDense*>(tail.format_state);
  Check(ts.su.data == su.data() && ts.su.cols == kCols, "su is shared");
  Check(ts.sv.data == sv.data() + 128 && ts.sv.cols == 256,
        "sv covers the slice's rows");
  Check(states.size() == 3 && &states.front() == &whole_state,
        "states keep their addresses");

  const auto head_rows = Decode(head);
  const auto tail_rows = Decode(tail);
  Check(head_rows.size() == 128 * kCols &&
            std::memcmp(head_rows.data(), all.data(),
                        head_rows.size() * sizeof(float)) == 0,
        "head decodes as the whole tensor's first rows");
  Check(tail_rows.size() == 256 * kCols &&
            std::memcmp(tail_rows.data(), all.data() + 128 * kCols,
                        tail_rows.size() * sizeof(float)) == 0,
        "tail decodes as the whole tensor's last rows");

  // The tail bound on its own (as a separate tensor with its own vectors).
  const std::vector<std::uint16_t> sv_tail(sv.begin() + 128, sv.end());
  const q::EncodedDense apart_state{
      .type = GgmlType::kHT4, .su = Vector(su), .sv = Vector(sv_tail)};
  const q::TensorRef apart{.data = payload.data() + 128 * kCols / 2,
                           .type = GgmlType::kHT4,
                           .cols = kCols,
                           .rows = 256,
                           .format_state = &apart_state};
  const auto apart_rows = Decode(apart);
  Check(apart_rows.size() == tail_rows.size() &&
            std::memcmp(apart_rows.data(), tail_rows.data(),
                        tail_rows.size() * sizeof(float)) == 0,
        "tail decodes as the same rows bound apart");

  Check(q::SliceRows(whole, 64, 128, &states).empty(),
        "a slice splitting a band is refused");
  Check(q::SliceRows(whole, 0, 192, &states).empty(),
        "a slice ending inside a band is refused");
  Check(q::SliceRows(whole, 256, 256, &states).empty(),
        "a slice past the rows is refused");
  Check(q::SliceRows(whole, 0, 128, nullptr).empty(),
        "an HT4 slice needs somewhere to keep its state");
}

void TestOtherFormats() {
  // F32 rows split anywhere and share no state.
  std::vector<float> values(8 * 4);
  const q::TensorRef whole{.data = values.data(),
                           .type = GgmlType::kF32,
                           .cols = 4,
                           .rows = 8,
                           .file_offset = 64};
  const q::TensorRef t = q::SliceRows(whole, 3, 5, nullptr);
  Check(t.data == values.data() + 12 && t.file_offset == 64 + 48 &&
            t.rows == 5 && t.cols == 4 && t.format_state == nullptr,
        "F32 slice views rows 3..7");
  // Q6G64 keeps its type-only state.
  const q::EncodedDense q6{.type = GgmlType::kQ6G64};
  std::vector<std::uint8_t> bytes(8 * 64);
  const q::TensorRef q6_whole{.data = bytes.data(),
                              .type = GgmlType::kQ6G64,
                              .cols = 64,
                              .rows = 8,
                              .format_state = &q6};
  const q::TensorRef q6_tail = q::SliceRows(q6_whole, 5, 3, nullptr);
  Check(q6_tail.format_state == &q6 && q6_tail.rows == 3 &&
            q6_tail.data == bytes.data() + 5 * q6_whole.RowBytes(),
        "Q6G64 slice shares its state");
}

/// HasEncodedWeights: I4R128 experts (trunk or MTP block) or encoded dense
/// projections each need the weight source; stock weights need none.
void TestHasEncodedWeights() {
  q::ModelWeights w;
  w.layers.resize(2);
  w.encoded_dense = std::make_shared<std::deque<q::EncodedDense>>();
  Check(!q::HasEncodedWeights(w), "stock weights are not encoded");
  q::MtpWeights mtp;
  Check(!q::HasEncodedWeights(w, &mtp), "stock MTP block is not encoded");
  w.encoded_dense->emplace_back();
  Check(q::HasEncodedWeights(w), "encoded dense projections need a source");
  w.encoded_dense->clear();
  w.layers[1].rotation.rotated = true;
  Check(q::HasEncodedWeights(w), "I4R128 experts need a source");
  w.layers[1].rotation.rotated = false;
  mtp.block.rotation.rotated = true;
  Check(q::HasEncodedWeights(w, &mtp), "I4R128 MTP experts need a source");
  w.encoded_dense.reset();
  Check(!q::HasEncodedWeights(w), "no encoded_dense deque is not encoded");
}

}  // namespace

int main() {
  TestHt4();
  TestOtherFormats();
  TestHasEncodedWeights();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("weights_slice_test: ok");
  return 0;
}
