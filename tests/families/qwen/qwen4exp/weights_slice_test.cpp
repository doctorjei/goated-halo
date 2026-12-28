// SliceRows: row views of fused tensors, encoded ones with their own
// rotation; HasEncodedWeights.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/runtime/quant/format_ids.hpp"
#include "src/runtime/quant/tensor_format.hpp"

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

void TestEncoded() {
  std::mt19937 rng(1234);
  const auto su = RandomHalves(kCols, rng);
  const auto sv = RandomHalves(kRows, rng);
  // An EXL3-5b projection kept in place: SliceRows reads only its format id.
  static const gufo::quant::TensorFormat kFormat{.id = gufo::quant::kExl3b5,
                                                 .name = "EXL3-5b"};
  auto stored = std::make_shared<gufo::quant::FormattedTensor>();
  stored->format = &kFormat;
  stored->cols = kCols;
  stored->rows = kRows;
  std::deque<q::EncodedDense> states;
  const q::EncodedDense& whole_state = states.emplace_back(q::EncodedDense{
      .format = gufo::quant::kExl3b5, .su = Vector(su), .sv = Vector(sv)});
  const q::TensorRef whole{.type = GgmlType::kQ8_0,
                           .cols = kCols,
                           .rows = kRows,
                           .shard = q::kHostShard,
                           .format_state = &whole_state,
                           .converted = stored};
  Check(q::IsEncodedDense(whole), "the projection is encoded");

  const q::TensorRef head = q::SliceRows(whole, 0, 128, &states);
  const q::TensorRef tail = q::SliceRows(whole, 128, 256, &states);
  Check(!head.empty() && !tail.empty(), "band-aligned slices bind");
  Check(head.format_state != whole.format_state &&
            tail.format_state != whole.format_state &&
            head.format_state != tail.format_state,
        "each encoded slice has its own state");
  Check(head.converted == stored && tail.converted == stored &&
            head.converted_row == 0 && tail.converted_row == 128 &&
            tail.rows == 256,
        "tail views its own rows");
  const auto& ts = *static_cast<const q::EncodedDense*>(tail.format_state);
  Check(ts.format == gufo::quant::kExl3b5, "the slice keeps its format");
  Check(ts.su.data == su.data() && ts.su.cols == kCols, "su is shared");
  Check(ts.sv.data == sv.data() + 128 && ts.sv.cols == 256,
        "sv covers the slice's rows");
  Check(states.size() == 3 && &states.front() == &whole_state,
        "states keep their addresses");

  Check(q::SliceRows(whole, 64, 128, &states).empty(),
        "a slice splitting a band is refused");
  Check(q::SliceRows(whole, 0, 192, &states).empty(),
        "a slice ending inside a band is refused");
  Check(q::SliceRows(whole, 256, 256, &states).empty(),
        "a slice past the rows is refused");
  Check(q::SliceRows(whole, 0, 128, nullptr).empty(),
        "an encoded slice needs somewhere to keep its state");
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
}

/// HasEncodedWeights: stored experts (trunk or MTP block) or encoded dense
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
  w.layers[1].rotation.stored = true;
  Check(q::HasEncodedWeights(w), "stored experts need a source");
  w.layers[1].rotation.stored = false;
  mtp.block.rotation.stored = true;
  Check(q::HasEncodedWeights(w, &mtp), "stored MTP experts need a source");
  w.encoded_dense.reset();
  Check(!q::HasEncodedWeights(w), "no encoded_dense deque is not encoded");
}

}  // namespace

int main() {
  TestEncoded();
  TestOtherFormats();
  TestHasEncodedWeights();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("weights_slice_test: ok");
  return 0;
}
