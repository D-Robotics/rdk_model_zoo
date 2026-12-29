// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <cassert>
#include <cmath>
int main() {
  bool x5 = std::string(BOARD) == "x5";
  assert(ds::parse({}).spec.variant == (x5 ? "v2.7" : "v3.1"));
  for (auto v : {x5 ? "v2.7" : "v2.4", "v3.1"}) {
    if (std::string(BOARD) == "x5" && std::string(v) == "v3.1")
      continue;
    auto o = ds::parse({"--target", BOARD, "--variant", v});
    ds::DStereoEstimator m(o.spec, o.model);
    cv::Mat image(32, 64, CV_8UC3, cv::Scalar(11, 22, 33));
    auto r = m.predict(image, image, 100, .1);
    assert(r.disparity.size() == image.size());
    assert(cv::norm(r.disparity - 256.f / o.spec.output.width, cv::NORM_INF) <
           1e-5);
    assert(std::abs(r.depth.at<float>(0, 0) -
                    10.f * o.spec.output.width / 256) < 1e-4);
  }
  for (auto args : std::vector<std::vector<std::string>>{
           {"--target", "s100p"},
           {"--variant", "v3.2"},
           {"--variant", x5 ? "v2.4" : "v2.7"},
           {"--target", "x5", "--variant", "v3.1"},
           {"--fx", "2"},
           {"--baseline", "nan"},
           {"--model", "bad.onnx"}}) {
    try {
      ds::parse(args);
      assert(false);
    } catch (const std::exception &) {
    }
  }
  cv::Mat low = cv::Mat::zeros(9, 2, CV_32F),
          high = cv::Mat::zeros(36, 8, CV_32F);
  low.at<float>(3, 1) = 2;
  high.rowRange(12, 16).setTo(3);
  auto r = ds::DStereoEstimator::postprocess({low, high}, {8, 4}, 10, .6);
  assert(r.disparity.at<float>(3, 3) == 0 && r.depth.at<float>(3, 3) == 0 &&
         r.disparity.at<float>(3, 4) == 6);
}
