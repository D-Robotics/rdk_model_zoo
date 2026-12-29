/*
 * Copyright (c) 2026, D-Robotics.
 * SPDX-License-Identifier: Apache-2.0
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

// Private X5 and S-series SDK bindings for synchronous inference and NV12
// allocation and upload. Plane packing lives in reid.cpp.

#include "backend.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace yolo {
namespace {
void check_ret(int ret, const char *action) {
  if (ret != 0)
    throw std::runtime_error(std::string(action) + " failed with SDK code " +
                             std::to_string(ret));
}

bool same_plan(const InputPlan &requested, const InputPlan &actual) {
  return requested.protocol == actual.protocol &&
         requested.input_h == actual.input_h &&
         requested.input_w == actual.input_w &&
         requested.y_stride == actual.y_stride &&
         requested.uv_stride == actual.uv_stride;
}

bool geometry(int height, int width) {
  // NV12 subsamples both axes and needs 1.5 bytes per pixel in an int allocation.
  return height > 0 && width > 0 && !(height & 1) && !(width & 1) &&
         static_cast<int64_t>(height) * width <=
             std::numeric_limits<int>::max() / 3 * 2;
}

bool split_properties(hbDNNTensorProperties &desc, int height, int width,
                      int channels) {
  // Each split tensor describes one NHWC plane with byte-sized components.
  if (desc.quantiType != NONE || desc.validShape.numDimensions != 4 ||
      desc.validShape.dimensionSize[0] != 1 ||
      desc.validShape.dimensionSize[1] != height ||
      desc.validShape.dimensionSize[2] != width ||
      desc.validShape.dimensionSize[3] != channels)
    return false;
  bool type_ok = desc.tensorType == HB_DNN_TENSOR_TYPE_S8;
#if !defined(YOLO_DNN_STACK_X5)
  type_ok = type_ok || desc.tensorType == HB_DNN_TENSOR_TYPE_U8;
#endif
  if (!type_ok)
    return false;

  // Resolve dynamic (-1) strides before validating the full padded plane.
  // The SDK uses a 64-byte row alignment when it omits the row stride.
  const int64_t row_bytes = static_cast<int64_t>(width) * channels;
  const int64_t aligned_row = (row_bytes + 63) / 64 * 64;
  if (aligned_row > std::numeric_limits<int>::max())
    return false;
  if (desc.stride[3] == -1)
    desc.stride[3] = 1;
  if (desc.stride[2] == -1)
    desc.stride[2] = channels;
  if (desc.stride[1] == -1)
    desc.stride[1] = aligned_row;
  if (desc.stride[3] != 1 || desc.stride[2] != channels ||
      desc.stride[1] < row_bytes)
    return false;

  const int64_t plane_bytes = static_cast<int64_t>(desc.stride[1]) * height;
  if (plane_bytes <= 0 || plane_bytes > std::numeric_limits<int>::max())
    return false;
  if (desc.stride[0] == -1)
    desc.stride[0] = plane_bytes;
  if (desc.stride[0] < plane_bytes)
    return false;
  if (desc.alignedByteSize == -1)
    desc.alignedByteSize = desc.stride[0];
  return desc.alignedByteSize >= desc.stride[0];
}

// One path resolves both probe and allocation metadata, before any allocation.
bool inspect(hbDNNHandle_t model, InputPlan &plan,
             hbDNNTensorProperties (&properties)[2], std::string *error) {
  auto fail = [&](const char *text) {
    if (error)
      *error = text;
    return false;
  };
  int32_t count = 0;
  if (hbDNNGetInputCount(&count, model) != 0 || (count != 1 && count != 2))
    return fail("Expected one packed or two split NV12 inputs");
  for (int i = 0; i < count; ++i)
    if (hbDNNGetInputTensorProperties(&properties[i], model, i) != 0)
      return fail("Cannot query NV12 input descriptor");

  if (count == 1) {
    // A packed input needs contiguous Y and UV, even for logical NCHW shapes.
#if defined(YOLO_DNN_STACK_X5)
    const auto &desc = properties[0];
    if (desc.tensorType != HB_DNN_IMG_TYPE_NV12 || desc.quantiType != NONE ||
        desc.validShape.numDimensions != 4 ||
        desc.alignedShape.numDimensions != 4 ||
        desc.validShape.dimensionSize[0] != 1 ||
        (desc.tensorLayout != HB_DNN_LAYOUT_NCHW &&
         desc.tensorLayout != HB_DNN_LAYOUT_NHWC))
      return fail("Expected a batch-one packed NV12 input");
    const int channel = desc.tensorLayout == HB_DNN_LAYOUT_NCHW ? 1 : 3;
    const int height_axis = desc.tensorLayout == HB_DNN_LAYOUT_NCHW ? 2 : 1;
    const int width_axis = desc.tensorLayout == HB_DNN_LAYOUT_NCHW ? 3 : 2;
    if (desc.validShape.dimensionSize[channel] != 3)
      return fail("Packed NV12 descriptor must declare three RGB channels");
    for (int i = 0; i < 4; ++i)
      if (desc.validShape.dimensionSize[i] != desc.alignedShape.dimensionSize[i])
        return fail("Padded packed NV12 storage is unsupported");
    const int height = desc.validShape.dimensionSize[height_axis];
    const int width = desc.validShape.dimensionSize[width_axis];
    if (!geometry(height, width) ||
        desc.alignedByteSize < static_cast<int64_t>(height) * width * 3 / 2)
      return fail("Invalid packed NV12 geometry or allocation");
    plan.protocol = InputProtocol::kPackedNv12;
    plan.input_h = height;
    plan.input_w = width;
    return true;
#else
    return fail("Packed NV12 requires the X5 stack");
#endif
  }

  // The second tensor stores one UV pair per 2x2 block of luma pixels.
  const auto &shape = properties[0].validShape;
  if (shape.numDimensions != 4)
    return fail("Expected rank-four split NV12");
  const int height = shape.dimensionSize[1], width = shape.dimensionSize[2];
  if (!geometry(height, width) ||
      !split_properties(properties[0], height, width, 1) ||
      !split_properties(properties[1], height / 2, width / 2, 2))
    return fail("Invalid split NV12 shape/type/stride/allocation");
  plan.protocol = InputProtocol::kSplitNv12;
  plan.input_h = height;
  plan.input_w = width;
  plan.y_stride = properties[0].stride[1];
  plan.uv_stride = properties[1].stride[1];
  return true;
}
} // namespace

int infer_sync(hbDNNTensor *outputs, hbDNNTensor *inputs, int input_count,
               hbDNNHandle_t model) {
  if (input_count != 1 && input_count != 2)
    return -1;
  if (!outputs || !inputs || !model)
    return -1;
#if defined(YOLO_DNN_STACK_X5)
  // X5 submits during hbDNNInfer. Release any acquired handle even on failure.
  hbDNNTaskHandle_t task = nullptr;
  hbDNNInferCtrlParam control;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&control);
  hbDNNTensor *output_ptr = outputs;
  int result = hbDNNInfer(&task, &output_ptr, inputs, model, &control);
  if (result == 0)
    result = task ? hbDNNWaitTaskDone(task, 0) : -1;
  const int released = task ? hbDNNReleaseTask(task) : 0;
#else
  // UCP creates the task first. Submit it to an available core, then wait.
  hbUCPTaskHandle_t task = nullptr;
  int result = hbDNNInferV2(&task, outputs, inputs, model);
  if (result == 0 && !task)
    result = -1;
  if (result == 0) {
    hbUCPSchedParam sched;
    HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
    sched.backend = HB_UCP_BPU_CORE_ANY;
    result = hbUCPSubmitTask(task, &sched);
    if (result == 0)
      result = hbUCPWaitTaskDone(task, 0);
  }
  const int released = task ? hbUCPReleaseTask(task) : 0;
#endif
  // Preserve the first failure and surface release errors on success.
  return result != 0 ? result : released;
}

InputPlan probe_input_protocol(hbDNNHandle_t model, std::string *error) {
  InputPlan plan;
  hbDNNTensorProperties properties[2]{};
  if (!inspect(model, plan, properties, error))
    return InputPlan{};
  if (error)
    error->clear();
  return plan;
}

void Nv12Input::allocate(hbDNNHandle_t model, const InputPlan &plan) {
  check_ret(release(), "NV12 input release");
  // Recheck the layout before allocating memory for the probed plan.
  InputPlan actual;
  hbDNNTensorProperties properties[2]{};
  std::string error;
  if (!inspect(model, actual, properties, &error))
    throw std::runtime_error("NV12 allocation contract: " + error);
  if (!same_plan(plan, actual))
    throw std::runtime_error("NV12 input layout changed before allocation");

  input_count_ = actual.protocol == InputProtocol::kPackedNv12 ? 1 : 2;
  for (int i = 0; i < input_count_; ++i) {
    std::memset(&tensors_[i], 0, sizeof(tensors_[i]));
    tensors_[i].properties = properties[i];
    auto *memory = YOLO_SYS_MEM(tensors_[i]);
    const int rc = YOLO_SYS_ALLOC_CACHED(memory, properties[i].alignedByteSize);
    // A failed allocation may still return storage that we must free.
    allocated_[i] = memory->virAddr != nullptr;
    if (rc != 0 || !allocated_[i]) {
      release();
      check_ret(rc, "NV12 input allocation");
      throw std::runtime_error("NV12 input allocation returned a null buffer");
    }
    std::memset(memory->virAddr, 0,
                static_cast<size_t>(properties[i].alignedByteSize));
  }
  plan_ = actual;
  ready_ = true;
}

void Nv12Input::upload_planes(const InputPlan &plan, const uint8_t *y,
                              size_t y_bytes, const uint8_t *uv,
                              size_t uv_bytes) {
  if (!ready_ || !same_plan(plan, plan_) || !y || !uv)
    throw std::invalid_argument("Invalid NV12 input plan or plane pointer");
  const size_t count = static_cast<size_t>(plan_.input_h) * plan_.input_w;
  if (y_bytes != count || uv_bytes != count / 2)
    throw std::invalid_argument("Unexpected NV12 plane sizes");

  if (plan_.protocol == InputProtocol::kPackedNv12) {
    // X5 uses one buffer with UV immediately after the last luma row.
    auto *destination =
        static_cast<uint8_t *>(YOLO_SYS_MEM(tensors_[0])->virAddr);
    std::memcpy(destination, y, count);
    std::memcpy(destination + count, uv, count / 2);
  } else {
    // Each split plane may have a different row stride in device memory.
    for (int i = 0; i < 2; ++i) {
      const int rows = i == 0 ? plan_.input_h : plan_.input_h / 2;
      const int stride = i == 0 ? plan_.y_stride : plan_.uv_stride;
      const uint8_t *source = i == 0 ? y : uv;
      auto *destination =
          static_cast<uint8_t *>(YOLO_SYS_MEM(tensors_[i])->virAddr);
      for (int row = 0; row < rows; ++row)
        std::memcpy(destination + static_cast<size_t>(row) * stride,
                    source + static_cast<size_t>(row) * plan_.input_w,
                    plan_.input_w);
    }
  }

  // Flush CPU writes before the BPU reads either plane.
  for (int i = 0; i < input_count_; ++i)
    check_ret(YOLO_SYS_FLUSH(YOLO_SYS_MEM(tensors_[i]), HB_SYS_MEM_CACHE_CLEAN),
              "NV12 input cache clean");
}

int Nv12Input::release() noexcept {
  // Free every plane even on failure. Destruction must never throw.
  int first_error = 0;
  ready_ = false;
  for (int i = 0; i < 2; ++i)
    if (allocated_[i]) {
      const int rc = YOLO_SYS_FREE(YOLO_SYS_MEM(tensors_[i]));
      if (first_error == 0)
        first_error = rc;
      allocated_[i] = false;
    }
  input_count_ = 0;
  plan_ = InputPlan{};
  return first_error;
}

} // namespace yolo
