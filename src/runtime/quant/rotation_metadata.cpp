#include "src/runtime/quant/rotation_metadata.hpp"

#include <gufo/tensor_rotation.h>

#include <deque>
#include <stdexcept>
#include <variant>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::quant {
namespace {

std::string_view View(GufoRotationText text) noexcept {
  return {reinterpret_cast<const char*>(text.data), text.len};
}

GufoRotationText Text(std::string_view text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

struct ReadState {
  const core::GgufReader& reader;
  /// The string arrays lent to Rust, which must not move.
  std::deque<std::vector<GufoRotationText>> texts{};
  RotationRecords records{};
  std::string error{};
  core::ffi::CallbackFailure failure{};
};

int FindValue(void* context, GufoRotationText key,
              GufoRotationValue* value) noexcept {
  return core::ffi::Call<ReadState>(context, 0, [&](ReadState& state) {
    const auto* found = state.reader.FindMetadata(View(key));
    if (found == nullptr)
      return 0;
    if (const auto* number = std::get_if<std::uint64_t>(&found->value)) {
      value->kind = GUFO_ROTATION_KIND_UNSIGNED;
      value->number = *number;
    } else if (const auto* strings =
                   std::get_if<std::vector<std::string_view>>(&found->value)) {
      auto& texts = state.texts.emplace_back();
      texts.reserve(strings->size());
      for (const auto text : *strings)
        texts.push_back(Text(text));
      value->kind = GUFO_ROTATION_KIND_TEXTS;
      value->texts = texts.data();
      value->len = texts.size();
    } else if (const auto* unsigneds =
                   std::get_if<std::vector<std::uint64_t>>(&found->value)) {
      value->kind = GUFO_ROTATION_KIND_UNSIGNEDS;
      value->unsigneds = unsigneds->data();
      value->len = unsigneds->size();
    } else if (const auto* signeds =
                   std::get_if<std::vector<std::int64_t>>(&found->value)) {
      value->kind = GUFO_ROTATION_KIND_SIGNEDS;
      value->signeds = signeds->data();
      value->len = signeds->size();
    }
    return 1;
  });
}

int FindTensor(void* context, GufoRotationText name,
               GufoRotationTensor* tensor) noexcept {
  return core::ffi::Call<ReadState>(context, 0, [&](ReadState& state) {
    const auto* found = state.reader.FindTensor(View(name));
    if (found == nullptr)
      return 0;
    tensor->ggml_type = static_cast<std::uint32_t>(found->type);
    tensor->dimensions = found->dimensions.data();
    tensor->dimension_count = found->dimensions.size();
    if (found->data != nullptr)
      tensor->bytes = {static_cast<const std::uint8_t*>(found->data),
                       found->size_bytes};
    return 1;
  });
}

void AddRecord(void* context, const GufoRotationRecord* record) noexcept {
  core::ffi::Call<ReadState>(context, [&](ReadState& state) {
    state.records.emplace(
        View(record->tensor),
        RotationRecord{
            .input = {.block = record->input_block,
                      .signs = std::string(View(record->input_signs))},
            .output = {.block = record->output_block,
                       .signs = std::string(View(record->output_signs))}});
  });
}

void SetError(void* context, GufoRotationText message) noexcept {
  core::ffi::Call<ReadState>(
      context, [&](ReadState& state) { state.error = View(message); });
}

}  // namespace

std::optional<RotationRecords> ReadRotationMetadata(
    const core::GgufReader& reader, std::string* error) {
  ReadState state{reader};
  const GufoRotationStatus status = gufo_rotation_read(
      {.context = &state, .find_value = FindValue, .find_tensor = FindTensor},
      AddRecord, SetError);
  state.failure.Rethrow();
  if (status == GUFO_ROTATION_INTERNAL)
    throw std::logic_error("Rust rotation metadata reader failed internally");
  if (status == GUFO_ROTATION_OK)
    return std::move(state.records);
  if (error != nullptr)
    *error = "rotation metadata: " + state.error;
  return std::nullopt;
}

std::vector<std::string> Rotation128Signs(const core::GgufReader& file,
                                          const core::GgufTensorInfo& tensor) {
  constexpr std::uint32_t kBlock = 128;
  const auto records = ReadRotationMetadata(file);
  if (!records)
    return {};
  const auto record = records->find(tensor.name);
  if (record == records->end() || record->second.input.block != kBlock ||
      record->second.output.block != kBlock)
    return {};
  return {record->second.input.signs, record->second.output.signs};
}

}  // namespace gufo::quant
