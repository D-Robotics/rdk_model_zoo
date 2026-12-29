/*
 * Copyright (c) 2026, D-Robotics.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "backend.hpp"
#include "reid.hpp"

namespace yolo {

static OutputPlan bind_output(const hbDNNTensorProperties &properties) {
  // Accept a flat vector or a 1x1 feature map in NCHW or NHWC order.
  const auto &dims = properties.validShape.dimensionSize;
  const int rank = properties.validShape.numDimensions;
  const bool flat = rank == 2 && dims[1] == 512;
  const bool feature_map = rank == 4 && dims[2] == 1 &&
                           ((dims[1] == 512 && dims[3] == 1) ||
                            (dims[1] == 1 && dims[3] == 512));
  if ((!flat && !feature_map) || dims[0] != 1 || properties.alignedByteSize <= 0)
    throw std::invalid_argument("Expected one 512-dimensional descriptor");
  const int feature_axis = dims[1] == 512 ? 1 : 3;

  OutputPlan plan{};
  size_t element_bytes = 4;
  switch (properties.tensorType) {
  case HB_DNN_TENSOR_TYPE_F32:
    plan.type = OutputPlan::F32;
    break;
  case HB_DNN_TENSOR_TYPE_S8:
    plan.type = OutputPlan::I8;
    element_bytes = 1;
    break;
  case HB_DNN_TENSOR_TYPE_S16:
    plan.type = OutputPlan::I16;
    element_bytes = 2;
    break;
  case HB_DNN_TENSOR_TYPE_S32:
    plan.type = OutputPlan::I32;
    break;
#ifndef YOLO_DNN_STACK_X5
  case HB_DNN_TENSOR_TYPE_U8:
    plan.type = OutputPlan::U8;
    element_bytes = 1;
    break;
#endif
  default:
    throw std::invalid_argument("Unsupported feature type");
  }

  // Expand tensor-wide or per-channel SCALE parameters once at load time.
  if (plan.type == OutputPlan::F32 && properties.quantiType != NONE)
    throw std::invalid_argument("Unexpected float quantization");
  if (plan.type != OutputPlan::F32) {
    const auto scale_count = properties.scale.scaleLen;
    const auto zero_count = properties.scale.zeroPointLen;
    if (properties.quantiType != SCALE ||
        (scale_count != 1 && scale_count != 512) || !properties.scale.scaleData ||
        (scale_count == 512 && properties.quantizeAxis != feature_axis &&
         properties.quantizeAxis != feature_axis - rank) ||
        (zero_count != 0 && zero_count != 1 && zero_count != scale_count) ||
        (zero_count && !properties.scale.zeroPointData))
      throw std::invalid_argument("Invalid SCALE");

    for (int i = 0; i < 512; i++) {
      const float scale = properties.scale.scaleData[scale_count == 1 ? 0 : i];
      if (!std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Invalid scale");
      plan.scale.push_back(scale);
      const auto zero_index = zero_count == 1 ? 0 : i;
      plan.zero.push_back(zero_count ? properties.scale.zeroPointData[zero_index]
                                     : 0);
    }
  }

  // Walk from the innermost dimension out to account for hardware padding.
  size_t span = element_bytes;
  for (int i = rank - 1; i >= 0; --i) {
#ifdef YOLO_DNN_STACK_X5
    // X5 provides aligned dimensions, so derive the stride in bytes.
    if (properties.alignedShape.numDimensions != rank ||
        properties.alignedShape.dimensionSize[i] < dims[i])
      throw std::invalid_argument("Invalid aligned shape");
    if (i == feature_axis)
      plan.stride = span;
    const size_t extent = properties.alignedShape.dimensionSize[i];
    if (span > size_t(properties.alignedByteSize) / extent)
      throw std::invalid_argument("Truncated aligned tensor");
    span *= extent;
#else
    // UCP reports byte strides directly. Each must cover its inner dimensions.
    if (properties.stride[i] <= 0 || size_t(properties.stride[i]) < span ||
        properties.stride[i] % element_bytes)
      throw std::invalid_argument("Invalid byte stride");
    if (i == feature_axis)
      plan.stride = properties.stride[i];
    span += (dims[i] - 1) * size_t(properties.stride[i]);
#endif
  }

  // Include the last feature itself, but ignore any trailing alignment bytes.
  plan.required_bytes = 511 * plan.stride + element_bytes;
  if (plan.required_bytes > size_t(properties.alignedByteSize))
    throw std::invalid_argument("Truncated embedding");
  return plan;
}

struct Yolo26ReID::Impl {
  Impl(const std::string &path) { initialize(path); }

  void initialize(const std::string &path) {
    // Resolve the single graph handle while its packed model is alive.
    const char *model_file = path.c_str();
    if (hbDNNInitializeFromFiles(&packed_model.handle, &model_file, 1) != 0)
      throw std::runtime_error("Failed to initialize model from file");

    const char **model_name_list = nullptr;
    int model_count = 0;
    if (hbDNNGetModelNameList(&model_name_list, &model_count,
                              packed_model.handle) != 0 ||
        model_count != 1 || model_name_list == nullptr ||
        model_name_list[0] == nullptr)
      throw std::runtime_error("Expected exactly one named model");
    const char *model_name = model_name_list[0];

    if (hbDNNGetModelHandle(&model_handle, packed_model.handle, model_name) !=
        0)
      throw std::runtime_error("Failed to get model handle");

    std::string protocol_error;
    plan = probe_input_protocol(model_handle, &protocol_error);
    if (plan.protocol == InputProtocol::kUnknown)
      throw std::runtime_error("Unsupported model input: " + protocol_error);

    int32_t output_count = 0;
    if (hbDNNGetOutputCount(&output_count, model_handle) != 0)
      throw std::runtime_error("Failed to get output count");
    if (output_count != 1)
      throw std::runtime_error(
          "ReID model should have exactly 1 output, but has " +
          std::to_string(output_count));

    if (hbDNNGetOutputTensorProperties(&output_properties, model_handle, 0) !=
        0)
      throw std::runtime_error("Failed to get output tensor properties");

    // Bind both sides before allocating the reusable SDK buffers.
    if (plan.input_h != 448 || plan.input_w != 448)
      throw std::invalid_argument("Expected 448x448 NV12");
    output_plan = bind_output(output_properties);
    if (!input.allocate(model_handle, plan))
      throw std::runtime_error("Failed to allocate model input tensors");
    if (output_owner.allocate(output_properties) != 0)
      throw std::runtime_error("Failed to allocate output tensor");

    std::cerr << "[INFO] Model name: " << model_name << std::endl;
    std::cerr << "[INFO] Input: "
              << (plan.protocol == InputProtocol::kPackedNv12
                      ? "packed NV12 "
                      : "split Y/UV NV12 ")
              << plan.input_w << "x" << plan.input_h << std::endl;
  }

  // Reverse destruction order frees all tensor storage before the model.
  PackedModelOwner packed_model;
  hbDNNHandle_t model_handle = nullptr;
  InputPlan plan;
  Nv12Input input;
  OutputTensorOwner output_owner;
  hbDNNTensorProperties output_properties{};

  OutputPlan output_plan;
};

Yolo26ReID::Yolo26ReID(const std::string &path) : impl_(new Impl(path)) {}
Yolo26ReID::~Yolo26ReID() = default;

Yolo26ReID::Prepared Yolo26ReID::preprocess(const cv::Mat &image) const {
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected BGR pixels");

  // Stretch the full crop with OpenCV's default bilinear interpolation.
  cv::Mat resized;
  cv::resize(image, resized, cv::Size(448, 448));
  cv::Mat i420;
  cv::cvtColor(resized, i420, cv::COLOR_BGR2YUV_I420);

  // I420 stores U and V separately. NV12 keeps Y and interleaves each UV pair.
  const size_t pixels =
      static_cast<size_t>(impl_->plan.input_h) * impl_->plan.input_w;
  const uint8_t *luma = i420.ptr<uint8_t>();
  const uint8_t *u_plane = luma + pixels;
  const uint8_t *v_plane = u_plane + pixels / 4;

  Prepared prepared;
  prepared.y_plane.assign(luma, luma + pixels);
  prepared.uv_plane.resize(pixels / 2);
  for (size_t i = 0; i < pixels / 4; ++i) {
    prepared.uv_plane[2 * i] = u_plane[i];
    prepared.uv_plane[2 * i + 1] = v_plane[i];
  }
  return prepared;
}

Yolo26ReID::RawResult Yolo26ReID::infer(const Prepared &prepared) {
  // Validate both compact planes before copying into the SDK allocations.
  const size_t count =
      static_cast<size_t>(impl_->plan.input_h) * impl_->plan.input_w;
  if (prepared.y_plane.size() != count || prepared.uv_plane.size() != count / 2)
    throw std::invalid_argument(
        "prepared input does not match the NV12 contract");

  if (!impl_->input.upload_planes(
          impl_->plan, prepared.y_plane.data(), prepared.y_plane.size(),
          prepared.uv_plane.data(), prepared.uv_plane.size()))
    throw std::runtime_error("Failed to upload the prepared frame");

  // Wait for completion before reading the device output on the CPU.
  hbDNNTensor *output = &impl_->output_owner.tensor;
  if (infer_sync(output, impl_->input.tensors(), impl_->input.input_count(),
                 impl_->model_handle) != 0)
    throw std::runtime_error("Inference failed");

  // Discard stale CPU cache lines and copy the output before buffer reuse.
  if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(*output), HB_SYS_MEM_CACHE_INVALIDATE) != 0)
    throw std::runtime_error("Failed to invalidate output cache");
  const auto *bytes =
      static_cast<const uint8_t *>(YOLO_SYS_MEM(*output)->virAddr);
  const size_t byte_count =
      static_cast<size_t>(impl_->output_properties.alignedByteSize);

  RawResult raw;
  raw.output_bytes.assign(bytes, bytes + byte_count);
  raw.plan = impl_->output_plan;
  return raw;
}

template <class T>
static double read_value(const std::vector<uint8_t> &bytes, size_t offset) {
  if (offset > bytes.size() || bytes.size() - offset < sizeof(T))
    throw std::invalid_argument("Truncated features");
  T value;
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return double(value);
}

std::vector<double> normalized_embedding(const Yolo26ReID::RawResult &raw) {
  // RawResult can outlive the SDK session. Check its saved span before reading.
  const auto &plan = raw.plan;
  const size_t element_bytes =
      (plan.type == OutputPlan::I8 || plan.type == OutputPlan::U8)
          ? 1
          : (plan.type == OutputPlan::I16 ? 2 : 4);
  if (plan.stride < element_bytes || plan.stride % element_bytes ||
      plan.required_bytes < element_bytes ||
      plan.required_bytes > raw.output_bytes.size() ||
      plan.stride > (plan.required_bytes - element_bytes) / 511 ||
      plan.required_bytes != 511 * plan.stride + element_bytes)
    throw std::invalid_argument("Invalid descriptor span");
  if (plan.type != OutputPlan::F32 &&
      (plan.scale.size() != 512 || plan.zero.size() != 512))
    throw std::invalid_argument("Invalid SCALE factors");

  // Follow the physical byte stride, skipping any padding between features.
  std::vector<double> result(512);
  double squared_norm = 0;
  for (size_t i = 0; i < result.size(); ++i) {
    const size_t offset = i * plan.stride;
    double value;
    switch (plan.type) {
    case OutputPlan::I8:
      value = read_value<int8_t>(raw.output_bytes, offset);
      break;
    case OutputPlan::U8:
      value = read_value<uint8_t>(raw.output_bytes, offset);
      break;
    case OutputPlan::I16:
      value = read_value<int16_t>(raw.output_bytes, offset);
      break;
    case OutputPlan::I32:
      value = read_value<int32_t>(raw.output_bytes, offset);
      break;
    case OutputPlan::F32:
      value = read_value<float>(raw.output_bytes, offset);
      break;
    default:
      throw std::invalid_argument("Unknown output type");
    }

    // Restore each integer feature with its own zero point and scale.
    if (plan.type != OutputPlan::F32)
      value = (value - plan.zero.at(i)) * plan.scale.at(i);
    result[i] = value;
    squared_norm += value * value;
  }

  // A unit vector makes subsequent dot products equal cosine similarities.
  if (!std::isfinite(squared_norm) || squared_norm <= 0)
    throw std::invalid_argument("Invalid embedding norm");
  const double norm = std::sqrt(squared_norm);
  for (auto &value : result)
    value /= norm;
  return result;
}

std::vector<double> Yolo26ReID::postprocess(const RawResult &raw) {
  return normalized_embedding(raw);
}
} // namespace yolo
