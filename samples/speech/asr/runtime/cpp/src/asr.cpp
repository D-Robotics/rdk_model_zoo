// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "asr.hpp"
#include "frontend.hpp"
#include "sha256.h"
#include <fstream>
#include <stdexcept>
#include <utility>

// Only SDK builds and the host SDK fixture need device handles.
#ifdef ASR_ENABLE_UCP
#include "inc/dnn_raii.hpp"
#ifndef RDK_DNN_STACK_UCP
#error "ASR requires the S-series UCP SDK"
#endif
#include <cstring>
#endif

namespace asr {
namespace {
std::string digest(std::string value) {
  if (value.size() != 64 ||
      !std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F');
      }))
    throw std::invalid_argument("Expected a 64-digit model SHA-256");
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return value;
}
} // namespace

void verify_preflight(const SdkModel &model, const std::string &expected_sha256,
                      const std::string &vocabulary,
                      const rdk::NativeIdentity &actual) {
  if (model.target != "s100" && model.target != "s600")
    throw std::invalid_argument("ASR native target must be s100 or s600");
  const auto expected = digest(expected_sha256);
  if (rdk::identify_target(actual) != model.target)
    throw std::invalid_argument(
        "Local board identity is unknown or does not match target " +
        model.target);
  std::ifstream file(model.path, std::ios::binary);
  if (!file || file.peek() == std::ifstream::traits_type::eof())
    throw std::invalid_argument("Missing or empty ASR model");
  if (rdk::sha256_file(model.path) != expected)
    throw std::invalid_argument("Model SHA-256 mismatch");
  if (rdk::sha256_file(vocabulary) != kVocabularySha256)
    throw std::invalid_argument("Vocabulary SHA-256 mismatch: expected fixed "
                                "3503-token ASR vocabulary");
}
SdkPreflight make_preflight(std::string expected_sha256,
                            std::string vocabulary) {
  expected_sha256 = digest(std::move(expected_sha256));
  return [expected_sha256, vocabulary](const SdkModel &model) {
    verify_preflight(model, expected_sha256, vocabulary,
                     rdk::read_native_identity());
  };
}

#ifdef ASR_ENABLE_UCP
using rdk::dnn::check_status;

namespace {
void validate_tensor(const hbDNNTensorProperties &p,
                     const std::vector<int> &shape) {
  if (p.tensorType != HB_DNN_TENSOR_TYPE_F32 || p.quantiType != NONE ||
      p.validShape.numDimensions != static_cast<int>(shape.size()) ||
      p.alignedByteSize <= 0)
    throw std::invalid_argument("Expected fixed FLOAT32 tensor with explicit "
                                "allocation and no quantization");
  int64_t span = 4;
  for (int axis = static_cast<int>(shape.size()) - 1; axis >= 0; --axis) {
    if (shape[axis] <= 0 || p.validShape.dimensionSize[axis] != shape[axis] ||
        p.stride[axis] < span || p.stride[axis] % 4)
      throw std::invalid_argument(
          "Tensor dimensions or byte strides do not match ASR");
    // All accepted spans fit within the signed SDK allocation size; bound each
    // multiplication before computing it, including padded batch stride.
    if (p.stride[axis] > p.alignedByteSize / shape[axis])
      throw std::invalid_argument("Tensor strides exceed allocation");
    span = int64_t(p.stride[axis]) * shape[axis];
  }
}
} // namespace
struct SdkRunner::Impl {
  rdk::dnn::PackedModelOwner packed;
  hbDNNHandle_t model = nullptr;
  rdk::dnn::TensorOwner input, output;
  SdkMetadata metadata;
};
SdkRunner::SdkRunner(SdkModel spec, SdkPreflight preflight)
    : impl_(std::make_unique<Impl>()) {
  if (spec.target != "s100" && spec.target != "s600")
    throw std::invalid_argument("ASR native target must be s100 or s600");
#ifdef ASR_BUILD_TARGET
  if (spec.target != ASR_BUILD_TARGET)
    throw std::invalid_argument("ASR model target differs from the build target");
#endif
  if (!preflight)
    throw std::invalid_argument(
        "Provide board/model/vocabulary preflight before SDK use");
  preflight(spec);
  std::ifstream file(spec.path, std::ios::binary);
  if (!file || file.peek() == std::ifstream::traits_type::eof())
    throw std::invalid_argument("Missing or empty ASR model");
  impl_->packed.init_from_file(spec.path.c_str());
  if (!impl_->packed)
    throw std::runtime_error("SDK returned null packed model");
  const char **names = nullptr;
  int count = 0;
  check_status(hbDNNGetModelNameList(&names, &count, impl_->packed.get()),
               "Model names");
  if (count != 1 || !names || !names[0] || !names[0][0])
    throw std::invalid_argument("Expected one named ASR model");
  impl_->metadata.model_name = names[0];
  check_status(hbDNNGetModelHandle(&impl_->model, impl_->packed.get(), names[0]),
               "Model handle");
  if (!impl_->model)
    throw std::runtime_error("SDK returned null model handle");
  int32_t ni = 0, no = 0;
  check_status(hbDNNGetInputCount(&ni, impl_->model), "Input count");
  check_status(hbDNNGetOutputCount(&no, impl_->model), "Output count");
  if (ni != 1 || no != 1)
    throw std::invalid_argument("Expected one ASR input and output");
  hbDNNTensorProperties input{}, output{};
  check_status(hbDNNGetInputTensorProperties(&input, impl_->model, 0),
               "Input properties");
  check_status(hbDNNGetOutputTensorProperties(&output, impl_->model, 0),
               "Output properties");
  validate_tensor(input, {1, 30000});
  if (output.validShape.numDimensions != 3 ||
      output.validShape.dimensionSize[1] <= 0)
    throw std::invalid_argument("Expected ASR logits [1,T,3503]");
  validate_tensor(output, {1, output.validShape.dimensionSize[1], 3503});
  impl_->metadata.steps = output.validShape.dimensionSize[1];
  impl_->metadata.input_strides = {input.stride[0], input.stride[1]};
  impl_->metadata.output_strides = {output.stride[0], output.stride[1],
                                    output.stride[2]};
  impl_->metadata.input_bytes = input.alignedByteSize;
  impl_->metadata.output_bytes = output.alignedByteSize;
  check_status(impl_->input.allocate(input), "Input allocation");
  check_status(impl_->output.allocate(output), "Output allocation");
}
SdkRunner::~SdkRunner() = default;
const SdkMetadata &SdkRunner::metadata() const { return impl_->metadata; }
std::vector<float> SdkRunner::infer(const std::vector<float> &prepared) {
  if (prepared.size() != 30000 ||
      std::any_of(prepared.begin(), prepared.end(),
                  [](float v) { return !std::isfinite(v); }))
    throw std::invalid_argument("Expected finite prepared FLOAT32 [1,30000]");
  // Zero physical padding before copying samples into the SDK byte strides.
  auto *dst = static_cast<unsigned char *>(impl_->input.vir_addr());
  std::memset(dst, 0, impl_->metadata.input_bytes);
  for (size_t i = 0; i < prepared.size(); ++i)
    std::memcpy(dst + i * impl_->metadata.input_strides[1], &prepared[i], 4);
  check_status(impl_->input.flush_clean(), "Input cache clean");
  check_status(
      rdk::dnn::infer_sync(&impl_->output.tensor(), &impl_->input.tensor(),
                           impl_->model),
      "Inference");
  check_status(impl_->output.flush_invalidate(), "Output cache invalidate");
  std::vector<float> result(impl_->metadata.steps * 3503);
  const auto *src = static_cast<const unsigned char *>(impl_->output.vir_addr());
  for (size_t t = 0; t < impl_->metadata.steps; ++t)
    for (size_t v = 0; v < 3503; ++v)
      std::memcpy(&result[t * 3503 + v],
                  src + t * impl_->metadata.output_strides[1] +
                      v * impl_->metadata.output_strides[2],
                  4);
  return result;
}
#endif // ASR_ENABLE_UCP

namespace {
void validate_configuration(const Runner &runner, size_t steps,
                            const std::vector<std::string> &vocabulary,
                            DecodeMode mode) {
  validate_vocabulary(vocabulary);
  if (!runner || !steps || vocabulary.size() != 3503 ||
      steps > std::numeric_limits<size_t>::max() / vocabulary.size() ||
      (mode != DecodeMode::Ctc && mode != DecodeMode::Legacy))
    throw std::invalid_argument("ASR requires a runner, positive steps, 3503 "
                                "tokens and a valid decoder mode");
}
} // namespace

ASR::ASR(Runner runner, size_t steps, std::vector<std::string> vocabulary,
         DecodeMode mode)
    : runner_(std::move(runner)), steps_(steps),
      vocabulary_(std::move(vocabulary)), mode_(mode) {
  validate_configuration(runner_, steps_, vocabulary_, mode_);
}
// The native constructor owns the UCP runner (board SDK build or the host
// fixture's clearly marked transport double); SDK-free library builds keep
// only the injectable constructor above, and the runner interface below
// exists solely so those builds link: every use rejects at runtime.
#if !defined(ASR_ENABLE_UCP) && !defined(ASR_HOST_FIXTURE)
struct SdkRunner::Impl {};
SdkRunner::SdkRunner(SdkModel, SdkPreflight) {
  throw std::runtime_error(
      "ASR native runner requires the S-series UCP SDK or the host fixture");
}
SdkRunner::~SdkRunner() = default;
const SdkMetadata &SdkRunner::metadata() const {
  throw std::runtime_error(
      "ASR native runner requires the S-series UCP SDK or the host fixture");
}
std::vector<float> SdkRunner::infer(const std::vector<float> &) {
  throw std::runtime_error(
      "ASR native runner requires the S-series UCP SDK or the host fixture");
}
#endif
ASR::ASR(const SdkModel &model, const SdkPreflight &preflight,
         std::vector<std::string> vocabulary, DecodeMode mode)
    : native_(std::make_unique<SdkRunner>(model, preflight)) {
  steps_ = native_->metadata().steps;
  runner_ = [this](const std::vector<float> &values) {
    return native_->infer(values);
  };
  vocabulary_ = std::move(vocabulary);
  mode_ = mode;
  validate_configuration(runner_, steps_, vocabulary_, mode_);
}
const SdkMetadata &ASR::metadata() const {
  if (!native_)
    throw std::logic_error("ASR metadata requires the native runtime");
  return native_->metadata();
}
PreparedChunk ASR::preprocess(const AudioChunk &audio) const {
  return prepare_chunk(audio);
}
std::vector<float> ASR::infer(const PreparedChunk &input) const {
  if (input.values.size() != 30000 || !input.valid_samples ||
      input.valid_samples > 30000 ||
      std::any_of(input.values.begin(), input.values.end(),
                  [](float v) { return !std::isfinite(v); }))
    throw std::invalid_argument(
        "Expected finite prepared audio [1,30000] with valid sample count");
  return runner_(input.values);
}
std::string ASR::postprocess(const std::vector<float> &raw) const {
  return decode_logits(raw, steps_, vocabulary_, mode_);
}
Prediction ASR::predict(const AudioChunk &audio) const {
  const auto prepared = preprocess(audio);
  return Prediction{postprocess(infer(prepared)), prepared.valid_samples};
}
} // namespace asr
