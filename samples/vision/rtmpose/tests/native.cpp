// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "pose.hpp"
#include <cassert>
extern int live, failure;
int main() {
  std::string path = std::string(BOARD) == "x5" ? "body-17.bin" : "body-17.hbm";
  for (failure = 0; failure <= 7; failure++) {
    bool threw = false;
    try {
      pose::RTMPose model(path, BOARD, "body-17");
      cv::Mat bgr(161, 301, CV_8UC3, cv::Scalar(0));
      auto prepared = model.preprocess(bgr);
      auto raw = model.infer(prepared);
      auto r = model.postprocess(raw, prepared.context);
      assert(r == model.predict(bgr));
      assert(r.at(0) == cv::Vec3f(150.5, 80.5, 1));
      raw[0].setTo(0);
      assert(r == model.predict(bgr));
    } catch (const std::exception &) {
      threw = true;
    }
    assert(threw == (failure != 0));
    assert(live == 0);
  }
}
