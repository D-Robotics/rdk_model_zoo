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
#include "semseg.hpp"

namespace yolo {
// At fixed 8x upsampling each destination pixel is a convex combination
// of four neighboring logits. A class whose maximum in that cell is below
// another class's minimum cannot win. Union candidates across a tile and
// keep one low-resolution pixel of halo for the original bilinear kernel.
void semantic_argmax(const std::vector<float> &logits, bool chw, int channels,
                     std::vector<uint8_t> &output) {
  if (channels <= 0 || channels > 150 ||
      logits.size() != size_t(channels) * 6400)
    throw std::invalid_argument("Invalid logits");
  // Group the class scores for each of the 80x80 locations in one row.
  cv::Mat hwc;
  if (chw) {
    cv::transpose(
        cv::Mat(channels, 6400, CV_32F, const_cast<float *>(logits.data())),
        hwc);
  } else {
    hwc = cv::Mat(6400, channels, CV_32F, const_cast<float *>(logits.data()));
  }
  output.assign(640 * 640, 0);
  cv::Mat labels(640, 640, CV_8U, output.data());
  cv::parallel_for_(cv::Range(0, 100), [&](const cv::Range &range) {
    cv::Mat best, scores, mask, plane;
    for (int tile = range.start; tile < range.end; ++tile) {
      const int x = (tile % 10) * 8, y = (tile / 10) * 8;
      const int x0 = std::max(0, x - 1), y0 = std::max(0, y - 1);
      const int x1 = std::min(80, x + 9), y1 = std::min(80, y + 9);
      bool candidate[150] = {};
      for (int row = y0; row < y1 - 1; ++row) {
        for (int col = x0; col < x1 - 1; ++col) {
          const float *a = hwc.ptr<float>(row * 80 + col);
          const float *b = a + 80 * channels;
          float lower = -std::numeric_limits<float>::infinity();
          float upper[150];
          for (int c = 0; c < channels; ++c) {
            const float lo = std::min(std::min(a[c], a[c + channels]),
                                      std::min(b[c], b[c + channels]));
            lower = std::max(lower, lo);
            upper[c] = std::max(std::max(a[c], a[c + channels]),
                                std::max(b[c], b[c + channels]));
          }
          // Keep near ties even when the two interpolation passes round.
          lower -= 1e-6f * std::max(1.f, std::abs(lower));
          for (int c = 0; c < channels; ++c)
            candidate[c] |= upper[c] >= lower;
        }
      }
      plane.create(y1 - y0, x1 - x0, CV_32F);
      cv::Mat dst = labels(cv::Rect(x * 8, y * 8, 64, 64));
      // Resize with the halo, then write only the central 64x64 output tile.
      const cv::Rect core((x - x0) * 8, (y - y0) * 8, 64, 64);
      bool first = true;
      for (int c = 0; c < channels; ++c) {
        if (!candidate[c])
          continue;
        for (int row = y0; row < y1; ++row) {
          float *p = plane.ptr<float>(row - y0);
          for (int col = x0; col < x1; ++col)
            p[col - x0] = hwc.ptr<float>(row * 80 + col)[c];
        }
        cv::resize(plane, scores, cv::Size(), 8, 8, cv::INTER_LINEAR);
        if (first) {
          scores(core).copyTo(best);
          dst.setTo(c);
          first = false;
        } else {
          // Visit classes in ID order so a strict comparison keeps the first tie.
          cv::compare(scores(core), best, mask, cv::CMP_GT);
          dst.setTo(c, mask);
          cv::max(best, scores(core), best);
        }
      }
    }
  });
}

static OutputPlan bind_output(const hbDNNTensorProperties &p, bool &chw) {
  const auto &d = p.validShape.dimensionSize;
  if (p.validShape.numDimensions != 4 || d[0] != 1 || d[2] != 80 ||
      !((d[1] == 150 && d[3] == 80) || (d[1] == 80 && d[3] == 150)) ||
      p.alignedByteSize <= 0)
    throw std::invalid_argument("Expected batch-one 150x80x80 logits");
  chw = d[1] == 150;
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
    throw std::invalid_argument("Unsupported logit type");
  }
  if (plan.type != OutputPlan::F32) {
    const auto n = p.scale.scaleLen;
    const auto z = p.scale.zeroPointLen;
    if (p.quantiType != SCALE || (n != 1 && n != 150) || !p.scale.scaleData ||
        (n == 150 && p.quantizeAxis != (chw ? 1 : 3) &&
         p.quantizeAxis != (chw ? -3 : -1)) ||
        (z != 0 && z != 1 && z != n) || (z && !p.scale.zeroPointData))
      throw std::invalid_argument("Invalid SCALE");
    // Expand scalar metadata once so each class has a scale and zero point.
    for (int i = 0; i < 150; i++) {
      float k = p.scale.scaleData[n == 1 ? 0 : i];
      if (!std::isfinite(k) || k <= 0)
        throw std::invalid_argument("Invalid scale");
      plan.scale.push_back(k);
      plan.zero.push_back(z ? p.scale.zeroPointData[z == 1 ? 0 : i] : 0);
    }
  }

  // Walk outward from the innermost element. X5 exposes padded extents,
  // while UCP supplies byte strides directly for each physical dimension.
  for (int i = 3; i >= 1; i--) {
    int extent = d[i];
#ifdef YOLO_DNN_STACK_X5
    if (p.alignedShape.numDimensions != 4 ||
        p.alignedShape.dimensionSize[i] < extent)
      throw std::invalid_argument("Invalid alignment");
    extent = p.alignedShape.dimensionSize[i];
#else
    if (p.stride[i] <= 0 || size_t(p.stride[i]) < step)
      throw std::invalid_argument("Invalid byte stride");
    step = p.stride[i];
#endif
    if (step > size_t(p.alignedByteSize) / extent)
      throw std::invalid_argument("Undersized output");
    plan.stride[i - 1] = step;
    step *= extent;
  }
  return plan;
}

struct Yolo26SemSeg::Impl {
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
          "Semantic model should have exactly 1 output, but has " +
          std::to_string(output_count));

    if (hbDNNGetOutputTensorProperties(&output_properties, model_handle, 0) !=
        0)
      throw std::runtime_error("Failed to get output tensor properties");

    if (plan.input_h != 640 || plan.input_w != 640)
      throw std::invalid_argument("Expected 640x640 NV12");
    dense_plan = bind_output(output_properties, channels_first);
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
  bool channels_first = false;
};

Yolo26SemSeg::Yolo26SemSeg(const std::string &path) : impl_(new Impl(path)) {}
Yolo26SemSeg::~Yolo26SemSeg() = default;

Yolo26SemSeg::Prepared Yolo26SemSeg::preprocess(const cv::Mat &image) const {
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected BGR pixels");

  // Round up before centering so odd padding falls on the right or bottom.
  double ratio = 640. / std::max(image.rows, image.cols);
  int w = std::min(640, int(std::ceil(image.cols * ratio))),
      h = std::min(640, int(std::ceil(image.rows * ratio)));
  Prepared prepared;
  prepared.transform = {double(w) / image.cols, double(h) / image.rows,
                        (640 - w) / 2, (640 - h) / 2};
  cv::Mat preprocessed(640, 640, CV_8UC3, cv::Scalar::all(114));
  cv::resize(image, preprocessed(cv::Rect((640 - w) / 2, (640 - h) / 2, w, h)),
             cv::Size(w, h));

  // I420 stores Y, U and V consecutively. Retain 640x640 Y and interleave
  // the two 320x320 chroma planes into NV12 UV pairs for both backends.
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

Yolo26SemSeg::RawResult Yolo26SemSeg::infer(const Prepared &prepared) {
  // A 2x2 luma block shares one UV pair, so chroma uses half as many bytes.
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

  // Discard stale CPU cache lines after the BPU writes. Copy the entire
  // aligned buffer so its byte strides remain valid after the next frame.
  if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(*output), HB_SYS_MEM_CACHE_INVALIDATE) != 0)
    throw std::runtime_error("Failed to invalidate output cache");
  const auto *bytes =
      static_cast<const uint8_t *>(YOLO_SYS_MEM(*output)->virAddr);
  const size_t byte_count =
      static_cast<size_t>(impl_->output_properties.alignedByteSize);

  RawResult raw;
  raw.output_bytes.assign(bytes, bytes + byte_count);

  raw.plan = impl_->dense_plan;
  raw.chw = impl_->channels_first;
  raw.channels = 150;
  raw.transform = prepared.transform;
  return raw;
}

template <class T>
static float read_value(const std::vector<uint8_t> &bytes, size_t offset) {
  if (offset > bytes.size() || bytes.size() - offset < sizeof(T))
    throw std::invalid_argument("Truncated logits");
  T value;
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return float(value);
}

cv::Mat Yolo26SemSeg::postprocess(const RawResult &raw) {
  if (raw.channels != 150)
    throw std::invalid_argument("Expected 150 channels");
  const auto &p = raw.plan;
  std::vector<float> logits(150 * 6400);

  // Follow physical byte strides to skip padding, keeping the original
  // CHW or HWC axis order in the dense float buffer.
  for (int a = 0; a < (raw.chw ? 150 : 80); a++)
    for (int b = 0; b < 80; b++)
      for (int d = 0; d < (raw.chw ? 80 : 150); d++) {
        size_t pos = a * p.stride[0] + b * p.stride[1] + d * p.stride[2];
        float v;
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
        // Dequantize by class before interpolation so scores share a scale.
        int c = raw.chw ? a : d;
        if (p.type != OutputPlan::F32)
          v = (v - p.zero.at(c)) * p.scale.at(c);
        if (!std::isfinite(v))
          throw std::invalid_argument("Nonfinite score");
        logits[(a * 80 + b) * (raw.chw ? 80 : 150) + d] = v;
      }

  // Clone the ID map before its local vector goes out of scope.
  std::vector<uint8_t> labels;
  semantic_argmax(logits, raw.chw, raw.channels, labels);
  return cv::Mat(640, 640, CV_8U, labels.data()).clone();
}
} // namespace yolo
