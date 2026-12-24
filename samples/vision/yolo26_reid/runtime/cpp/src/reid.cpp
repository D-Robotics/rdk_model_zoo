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
static OutputPlan bind_output(const hbDNNTensorProperties &p) {
  const auto &d = p.validShape.dimensionSize;
  const int rank = p.validShape.numDimensions;
  if (!((rank == 2 && d[1] == 512) ||
        (rank == 4 && d[2] == 1 && ((d[1] == 512 && d[3] == 1) ||
                                     (d[1] == 1 && d[3] == 512)))) ||
      d[0] != 1 || p.alignedByteSize <= 0)
    throw std::invalid_argument("Expected one 512-dimensional descriptor");
  const int axis = d[1] == 512 ? 1 : 3;
  OutputPlan plan{};
  size_t step = 4;
  switch (p.tensorType) {
  case HB_DNN_TENSOR_TYPE_F32:
    plan.type = OutputPlan::F32;
    break;
  case HB_DNN_TENSOR_TYPE_S8:
    plan.type = OutputPlan::I8;
    step = 1;
    break;
  case HB_DNN_TENSOR_TYPE_S16:
    plan.type = OutputPlan::I16;
    step = 2;
    break;
  case HB_DNN_TENSOR_TYPE_S32:
    plan.type = OutputPlan::I32;
    break;
#ifndef YOLO_DNN_STACK_X5
  case HB_DNN_TENSOR_TYPE_U8:
    plan.type = OutputPlan::U8;
    step = 1;
    break;
#endif
  default:
    throw std::invalid_argument("Unsupported feature type");
  }
  if (plan.type == OutputPlan::F32 && p.quantiType != NONE)
    throw std::invalid_argument("Unexpected float quantization");
  if (plan.type != OutputPlan::F32) {
    const auto n = p.scale.scaleLen;
    const auto z = p.scale.zeroPointLen;
    if (p.quantiType != SCALE || (n != 1 && n != 512) || !p.scale.scaleData ||
        (n == 512 && p.quantizeAxis != axis &&
         p.quantizeAxis != axis - rank) ||
        (z != 0 && z != 1 && z != n) || (z && !p.scale.zeroPointData))
      throw std::invalid_argument("Invalid SCALE");
    for (int i = 0; i < 512; i++) {
      float k = p.scale.scaleData[n == 1 ? 0 : i];
      if (!std::isfinite(k) || k <= 0)
        throw std::invalid_argument("Invalid scale");
      plan.scale.push_back(k);
      plan.zero.push_back(z ? p.scale.zeroPointData[z == 1 ? 0 : i] : 0);
    }
  }
  const size_t width = step;
  for (int i = rank - 1; i >= 0; --i) {
#ifdef YOLO_DNN_STACK_X5
    if (p.alignedShape.numDimensions != rank ||
        p.alignedShape.dimensionSize[i] < d[i])
      throw std::invalid_argument("Invalid aligned shape");
    if (i == axis)
      plan.stride = step;
    const size_t extent = p.alignedShape.dimensionSize[i];
    if (step > size_t(p.alignedByteSize) / extent)
      throw std::invalid_argument("Truncated aligned tensor");
    step *= extent;
#else
    if (p.stride[i] <= 0 || size_t(p.stride[i]) < step || p.stride[i] % width)
      throw std::invalid_argument("Invalid byte stride");
    if (i == axis)
      plan.stride = p.stride[i];
    step += (d[i] - 1) * size_t(p.stride[i]);
#endif
  }
  plan.required_bytes = 511 * plan.stride + width;
  if (plan.required_bytes > size_t(p.alignedByteSize))
    throw std::invalid_argument("Truncated embedding");
  return plan;
}
struct Yolo26ReID::Impl {
  Impl(const std::string &path) { initialize(path); }

  void initialize(const std::string &path) {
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

    if (plan.input_h != 448 || plan.input_w != 448)
      throw std::invalid_argument("Expected 448x448 NV12");
    dense_plan = bind_output(output_properties);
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

  PackedModelOwner packed_model;
  hbDNNHandle_t model_handle = nullptr;
  InputPlan plan;
  Nv12Input input;
  OutputTensorOwner output_owner;
  hbDNNTensorProperties output_properties{};

  OutputPlan dense_plan;
};
Yolo26ReID::Yolo26ReID(const std::string &path) : impl_(new Impl(path)) {}
Yolo26ReID::~Yolo26ReID() = default;
Yolo26ReID::Prepared Yolo26ReID::preprocess(const cv::Mat &image) const {
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected BGR pixels");
  Prepared prepared;
  cv::Mat preprocessed;
  cv::resize(image, preprocessed, cv::Size(448, 448));
  cv::Mat yuv;
  cv::cvtColor(preprocessed, yuv, cv::COLOR_BGR2YUV_I420);
  const uint8_t *y = yuv.ptr<uint8_t>();
  const size_t count =
      static_cast<size_t>(impl_->plan.input_h) * impl_->plan.input_w;
  const uint8_t *u = y + count;
  const uint8_t *v = u + count / 4;
  prepared.y_plane.assign(y, y + count);
  prepared.uv_plane.resize(count / 2);
  for (size_t i = 0; i < count / 4; ++i) {
    prepared.uv_plane[2 * i] = u[i];
    prepared.uv_plane[2 * i + 1] = v[i];
  }
  return prepared;
}
Yolo26ReID::RawResult Yolo26ReID::infer(const Prepared &prepared) {
  // Length validation at entry, before any SDK call.
  const size_t count =
      static_cast<size_t>(impl_->plan.input_h) * impl_->plan.input_w;
  if (prepared.y_plane.size() != count || prepared.uv_plane.size() != count / 2)
    throw std::invalid_argument(
        "prepared input does not match the NV12 contract");

  if (!impl_->input.upload_planes(
          impl_->plan, prepared.y_plane.data(), prepared.y_plane.size(),
          prepared.uv_plane.data(), prepared.uv_plane.size()))
    throw std::runtime_error("Failed to upload the prepared frame");

  hbDNNTensor *output = &impl_->output_owner.tensor;
  if (infer_sync(output, impl_->input.tensors(), impl_->input.input_count(),
                 impl_->model_handle) != 0)
    throw std::runtime_error("Inference failed");

  // Invalidate and take an owned copy of the raw features.
  if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(*output), HB_SYS_MEM_CACHE_INVALIDATE) != 0)
    throw std::runtime_error("Failed to invalidate output cache");
  const auto *bytes =
      static_cast<const uint8_t *>(YOLO_SYS_MEM(*output)->virAddr);
  const size_t byte_count =
      static_cast<size_t>(impl_->output_properties.alignedByteSize);

  RawResult raw;
  raw.output_bytes.assign(bytes, bytes + byte_count);

  raw.plan = impl_->dense_plan;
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
  const auto &p = raw.plan;
  const size_t width = (p.type == OutputPlan::I8 || p.type == OutputPlan::U8)
                           ? 1 : (p.type == OutputPlan::I16 ? 2 : 4);
  if (p.stride < width || p.stride % width || p.required_bytes < width ||
      p.required_bytes > raw.output_bytes.size() ||
      p.stride > (p.required_bytes - width) / 511 ||
      p.required_bytes != 511 * p.stride + width)
    throw std::invalid_argument("Invalid descriptor span");
  if (p.type != OutputPlan::F32 &&
      (p.scale.size() != 512 || p.zero.size() != 512))
    throw std::invalid_argument("Invalid SCALE factors");
  std::vector<double> result(512);
  double sum = 0;
  for (size_t i = 0; i < result.size(); ++i) {
    const size_t pos = i * p.stride;
    double v;
    switch (p.type) {
    case OutputPlan::I8:
      v = read_value<int8_t>(raw.output_bytes, pos);
      break;
    case OutputPlan::U8:
      v = read_value<uint8_t>(raw.output_bytes, pos);
      break;
    case OutputPlan::I16:
      v = read_value<int16_t>(raw.output_bytes, pos);
      break;
    case OutputPlan::I32:
      v = read_value<int32_t>(raw.output_bytes, pos);
      break;
    case OutputPlan::F32:
      v = read_value<float>(raw.output_bytes, pos);
      break;
    default:
      throw std::invalid_argument("Unknown output type");
    }
    if (p.type != OutputPlan::F32)
      v = (v - p.zero.at(i)) * p.scale.at(i);
    result[i] = v;
    sum += v * v;
  }
  if (!std::isfinite(sum) || sum <= 0)
    throw std::invalid_argument("Invalid embedding norm");
  const double norm = std::sqrt(sum);
  for (auto &value : result)
    value /= norm;
  return result;
}

std::vector<double> Yolo26ReID::postprocess(const RawResult &raw) {
  return normalized_embedding(raw);
}
} // namespace yolo
