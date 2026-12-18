// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backend.hpp"
#include "cli.hpp"
#include "rtdetr_decode.hpp"
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace yolo {
class RTDetr {
 public:
  using Input = YoloDetect::Input;
  using Prepared = YoloDetect::Prepared;
  using Result = YoloDetect::Result;
  struct RawResult {
    std::vector<std::vector<float>> levels;
    int width, height;
  };

  explicit RTDetr(const Options& options) : threshold_(options.score_threshold) {
    Ort::SessionOptions config;
    config.SetIntraOpNumThreads(2);
    config.SetInterOpNumThreads(1);
    decoder_ = Ort::Session(env_, options.decoder_path.c_str(), config);
    Ort::AllocatorWithDefaultOptions allocator;
    if (decoder_.GetInputCount() != 3 || decoder_.GetOutputCount() != 1 ||
        std::string(decoder_.GetOutputNameAllocated(0, allocator).get()) != "queries")
      throw std::invalid_argument("Expected a three-input RT-DETR decoder");
    for (int i = 0; i < 3; ++i) {
      auto info = decoder_.GetInputTypeInfo(i);
      auto tensor = info.GetTensorTypeAndShapeInfo();
      const auto shape = tensor.GetShape();
      const int n = 80 >> i;
      if (i == 0 && shape.size() == 4 && (shape[1] == 256 || shape[1] == 384))
        channels_ = static_cast<int>(shape[1]);
      if (std::string(decoder_.GetInputNameAllocated(i, allocator).get()) != names_[i] ||
          tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          shape != std::vector<int64_t>{1, channels_, n, n})
        throw std::invalid_argument("Invalid decoder pyramid input");
    }
    const char* file = options.model_path.c_str();
    const char** models = nullptr;
    int count = 0;
    if (hbDNNInitializeFromFiles(&packed_.handle, &file, 1) ||
        hbDNNGetModelNameList(&models, &count, packed_.handle) ||
        count != 1 || !models || !models[0] ||
        hbDNNGetModelHandle(&handle_, packed_.handle, models[0]))
      throw std::runtime_error("Cannot load RT-DETR encoder");
    std::string error;
    plan_ = probe_input_protocol(handle_, &error);
    if (plan_.protocol == InputProtocol::kUnknown || input_h() != 640 ||
        input_w() != 640 || !input_.allocate(handle_, plan_))
      throw std::runtime_error("Expected a 640x640 NV12 encoder: " + error);
    outputs_.bind(handle_, 3, [this](const std::vector<OutputShape>& shapes) {
      order_ = pyramid_indices(shapes, channels_);
    });
    outputs_.allocate();
  }

  int input_h() const { return plan_.input_h; }
  int input_w() const { return plan_.input_w; }

  Prepared preprocess(const Input& image) const {
    if (image.source_rows <= 0 || image.source_cols <= 0 ||
        image.bgr.size() != size_t(image.source_rows) * image.source_cols * 3)
      throw std::invalid_argument("Invalid RT-DETR BGR frame");
    cv::Mat src(image.source_rows, image.source_cols, CV_8UC3,
                const_cast<uint8_t*>(image.bgr.data()));
    cv::Mat frame, yuv;
    cv::resize(src, frame, {640, 640}, 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(frame, yuv, cv::COLOR_BGR2YUV_I420);
    const uint8_t* y = yuv.ptr<uint8_t>();
    constexpr int size = 640 * 640;
    Prepared p;
    p.source_rows = image.source_rows;
    p.source_cols = image.source_cols;
    p.y_plane.assign(y, y + size);
    p.uv_plane.resize(size / 2);
    for (int i = 0; i < size / 4; ++i) {
      p.uv_plane[2 * i] = y[size + i];
      p.uv_plane[2 * i + 1] = y[size + size / 4 + i];
    }
    return p;
  }

  RawResult infer(const Prepared& p) {
    if (!input_.upload_planes(plan_, p.y_plane.data(), p.y_plane.size(),
                              p.uv_plane.data(), p.uv_plane.size()) ||
        infer_sync(outputs_.tensors(), input_.tensors(), input_.input_count(), handle_))
      throw std::runtime_error("RT-DETR encoder inference failed");
    return {outputs_.read(), p.source_cols, p.source_rows};
  }

  Result postprocess(const RawResult& raw) {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<std::vector<float>, 3> nchw;
    std::vector<Ort::Value> tensors;
    for (int i = 0; i < 3; ++i) {
      const int n = 80 >> i;
      const auto& src = raw.levels.at(order_[i]);
      if (src.size() != size_t(n * n * channels_))
        throw std::invalid_argument("Unexpected RT-DETR feature length");
      nchw[i].resize(src.size());
      for (int j = 0; j < n * n; ++j)
        for (int c = 0; c < channels_; ++c)
          nchw[i][c * n * n + j] = src[j * channels_ + c];
      const int64_t shape[] = {1, channels_, n, n};
      tensors.push_back(Ort::Value::CreateTensor<float>(
          memory, nchw[i].data(), src.size(), shape, 4));
    }
    const char* output = "queries";
    auto values = decoder_.Run(Ort::RunOptions{nullptr}, names_, tensors.data(), 3, &output, 1);
    auto info = values[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{1, 300, 84})
      throw std::runtime_error("Expected 300 COCO queries");
    return decode_queries(values[0].GetTensorData<float>(), raw.width, raw.height, threshold_);
  }

 private:
  float threshold_;
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "rtdetr"};
  Ort::Session decoder_{nullptr};
  const char* names_[3] = {"p3", "p4", "p5"};
  int channels_ = 0;
  std::array<int, 3> order_{};
  PackedModelOwner packed_;
  hbDNNHandle_t handle_ = nullptr;
  InputPlan plan_;
  Nv12Input input_;
  TaskOutputs outputs_;
};
}  // namespace yolo
