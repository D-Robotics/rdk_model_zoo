// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backend.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace yolo {

// Own each camera's memory separately. The descriptor copies passed to the SDK
// borrow those buffers and follow model order, even for interleaved planes.
class StereoInputs {
 public:
  explicit StereoInputs(hbDNNHandle_t model) {
    if (hbDNNGetInputCount(&count_, model) != 0 || (count_ != 2 && count_ != 4))
      throw std::runtime_error("Expected two packed or four split stereo tensors");
    const std::array<std::string, 4> roles = count_ == 2
        ? std::array<std::string, 4>{"left_img", "right_img", "", ""}
        : std::array<std::string, 4>{"left_img_y", "left_img_uv", "right_img_y", "right_img_uv"};
    std::array<int, 4> indices{-1, -1, -1, -1};
    for (int i = 0; i < count_; ++i) {
      const char *name = nullptr;
      if (hbDNNGetInputName(&name, model, i) != 0 || !name)
        throw std::runtime_error("Cannot read stereo input name");
      const auto end = roles.begin() + count_;
      const auto role = std::find(roles.begin(), end, name);
      if (role == end || indices[role - roles.begin()] != -1)
        throw std::runtime_error("Unexpected or duplicate stereo input name");
      indices[role - roles.begin()] = i;
    }
    const int planes = count_ / 2;
    for (int side = 0; side < 2; ++side) {
      auto &view = views_[side];
      const int *order = indices.data() + side * planes;
      if (!view.allocate_impl(model, nullptr, order))
        throw std::runtime_error("Cannot allocate stereo input");
      if (side && (view.plan_.input_h != height() || view.plan_.input_w != width()))
        throw std::runtime_error("Stereo geometry mismatch");
      for (int p = 0; p < planes; ++p)
        tensors_[order[p]] = view.tensors()[p];
    }
  }

  int height() const { return views_[0].plan_.input_h; }
  int width() const { return views_[0].plan_.input_w; }
  int count() const { return count_; }
  hbDNNTensor *tensors() { return tensors_.data(); }

  bool upload(const uint8_t *left, const uint8_t *right, size_t bytes_per_view) {
    if (!left || !right || bytes_per_view != static_cast<size_t>(height()) * width() * 3 / 2)
      return false;
    return views_[0].upload(views_[0].plan_, left) && views_[1].upload(views_[1].plan_, right);
  }

 private:
  int32_t count_ = 0;
  Nv12Input views_[2];
  std::array<hbDNNTensor, 4> tensors_{};
};

}  // namespace yolo
