// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
int main() {
  auto o = ds::parse({"--fx", "10", "--baseline", "0.1"});
  o.model = SAMPLE "/test_data/left.png";
  o.dir = "io";
  float values[] = {0, 1, 100};
  cv::Mat a(1, 3, CV_32F, values);
  ds::save(o, {a, a});
  auto mm = cv::imread("io/depth_mm.png", cv::IMREAD_UNCHANGED);
  assert(mm.type() == CV_16U && mm.at<uint16_t>(0, 1) == 1000 &&
         mm.at<uint16_t>(0, 2) == 65535);
  assert(std::filesystem::file_size("io/disparity.npy") == 140);
  assert(cv::imread("io/disparity_color.png", cv::IMREAD_COLOR)
             .at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 0, 0));
  o.fx.reset();
  o.baseline.reset();
  ds::save(o, {a, {}});
  assert(!std::filesystem::exists("io/depth_m.npy"));
  assert(!std::filesystem::exists("io/depth_mm.png"));
  std::ifstream file("io/report.json");
  std::string json((std::istreambuf_iterator<char>(file)), {});
  assert(json.find("\"fx\": null") != std::string::npos);
  assert(json.find("\"baseline\": null") != std::string::npos);
}
