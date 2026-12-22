// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "detect.hpp"
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#define EXPECT(v)                                                              \
  do {                                                                         \
    if (!(v))                                                                  \
      throw std::runtime_error(#v);                                            \
  } while (0)
template <class F> void rejects(F fn) {
  bool bad = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  EXPECT(bad);
}
// Compare the ROI path with full-canvas thresholding and nearest resize.
void check_e26_roi(int width, int height) {
  auto g = yoloe::make_geometry(width, height, yoloe::Protocol::E26);
  std::vector<float> proto(160 * 160 * 32, 0);
  cv::Mat raw(160, 160, CV_32FC1), canvas;
  for (int i = 0; i < 160 * 160; ++i)
    proto[i * 32] = raw.ptr<float>()[i] = float(i % 17 - 8);
  cv::resize(raw, canvas, {640, 640}, 0, 0, cv::INTER_LINEAR);
  std::vector<yoloe::RawDetection> items(3);
  items[0].box = {-1, -1, 650, 650};
  items[1].box = {124.7f, 211.2f, 511.1f, 425.3f};
  items[2].box = {319.5f, 319.5f, 323, 324};
  for (auto &item : items)
    item.coefficients[0] = 1;
  auto masks = yoloe::restore_e26_masks(items, proto, g);
  EXPECT(masks.size() == items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    auto b = items[i].box;
    cv::Mat binary(640, 640, CV_8UC1), full;
    for (int y = 0; y < 640; ++y)
      for (int x = 0; x < 640; ++x)
        binary.at<uint8_t>(y, x) = canvas.at<float>(y, x) > 0 &&
            x >= b[0] && x < b[2] && y >= b[1] && y < b[3];
    cv::resize(binary(cv::Rect(g.left, g.top, g.resized_w, g.resized_h)),
               full, {width, height}, 0, 0, cv::INTER_NEAREST);
    auto box = yoloe::restore_box(b, g);
    cv::Rect roi{int(box[0]), int(box[1]), int(box[2]) - int(box[0]),
                 int(box[3]) - int(box[1])};
    EXPECT(masks[i].box == box);
    EXPECT(masks[i].mask.size() == roi.size());
    if (!roi.empty())
      EXPECT(cv::countNonZero(masks[i].mask != full(roi)) == 0);
  }
}

int main() {
  check_e26_roi(1001, 335);
  check_e26_roi(337, 999);
  check_e26_roi(320, 320);
  check_e26_roi(641, 481);
  cv::Mat black(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  EXPECT(yoloe::to_regular_nv12(black).y[0] == 0);
  EXPECT(yoloe::to_nv12(black).y[0] == 16);
  cv::Mat red(640, 640, CV_8UC3, cv::Scalar(0, 0, 255));
  for (int level : {0, 127, 255}) {
    cv::Mat gray(640, 640, CV_8UC3, cv::Scalar::all(level));
    auto input = yoloe::to_regular_nv12(gray);
    EXPECT(input.y == std::vector<uint8_t>(640 * 640, level));
    EXPECT(input.uv == std::vector<uint8_t>(640 * 320, 128));
  }
  auto checker = red.clone();
  for (int y = 0; y < 640; ++y)
    for (int x = 0; x < 640; ++x)
      if ((x + y) % 2) checker.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 0, 0);
  auto pattern = yoloe::to_regular_nv12(checker);
  for (size_t i = 0; i < pattern.y.size(); ++i)
    EXPECT(pattern.y[i] == ((i + i / 640) % 2 ? 29 : 76));
  for (size_t i = 0; i < pattern.uv.size(); ++i)
    EXPECT(pattern.uv[i] == (i % 2 ? 255 : 84));
  auto regular = yoloe::to_regular_nv12(red);
  EXPECT(regular.y[0] == 76 && regular.uv[0] == 84 && regular.uv[1] == 255);
  cv::Mat image(334, 1000, CV_8UC3, cv::Scalar(1, 2, 3));
  auto prepared = yoloe::prepare_bgr(image, yoloe::Protocol::E26);
  EXPECT(prepared.geometry.resized_h == 214);
  EXPECT(prepared.pixels.rows == 640);
  EXPECT(prepared.pixels.at<cv::Vec3b>(0, 0)[0] == 114);
  auto e11 = yoloe::prepare_bgr(image, yoloe::Protocol::E11);
  EXPECT(e11.geometry.resized_h == 213);
  EXPECT(e11.pixels.at<cv::Vec3b>(0, 0)[0] == 127);
  auto stretch = yoloe::prepare_bgr(image, yoloe::Protocol::E11, 0);
  EXPECT(stretch.pixels.at<cv::Vec3b>(0, 0)[0] == 1);
  rejects([&] { yoloe::prepare_bgr(cv::Mat(), yoloe::Protocol::E26); });
  std::vector<float> proto(160 * 160 * 32, 0);
  for (size_t i = 0; i < proto.size(); i += 32)
    proto[i] = 1;
  yoloe::RawDetection candidate;
  candidate.box = {0, 213, 640, 427};
  candidate.coefficients[0] = 1;
  auto masks = yoloe::restore_e26_masks({candidate}, proto, prepared.geometry);
  EXPECT(masks.size() == 1);
  EXPECT((masks[0].box == std::array<float, 4>{0, 0, 1000, 334}));
  EXPECT(masks[0].mask.rows == 334 && masks[0].mask.cols == 1000);
  EXPECT(cv::countNonZero(masks[0].mask) == 334000);
  candidate.box = {0, 200, 64, 210};
  masks = yoloe::restore_e26_masks({candidate}, proto, prepared.geometry);
  EXPECT(masks[0].mask.rows == 0 && masks[0].mask.cols == 100);
  candidate.box = {-10, -10, -5, -5};
  masks = yoloe::restore_e26_masks({candidate}, proto, prepared.geometry);
  EXPECT(masks[0].mask.empty());
  candidate.box = {0, 213, 640, 427};
  candidate.coefficients[0] = -1;
  masks = yoloe::restore_e26_masks({candidate}, proto, prepared.geometry);
  EXPECT(cv::countNonZero(masks[0].mask) == 0);
  rejects([&] { yoloe::restore_e26_masks({candidate}, proto, e11.geometry); });
  proto.pop_back();
  rejects(
      [&] { yoloe::restore_e26_masks({candidate}, proto, prepared.geometry); });
  proto.push_back(0);
  candidate.coefficients[0] = std::numeric_limits<float>::max();
  proto[0] = 2;
  rejects(
      [&] { yoloe::restore_e26_masks({candidate}, proto, prepared.geometry); });
  candidate.coefficients[0] = 1;
  proto[0] = std::numeric_limits<float>::quiet_NaN();
  rejects(
      [&] { yoloe::restore_e26_masks({candidate}, proto, prepared.geometry); });
  // E11: cropped raw threshold 0.5, Lanczos binary resize, optional opening.
  std::fill(proto.begin(), proto.end(), 0.f);
  for (size_t i = 0; i < proto.size(); i += 32)
    proto[i] = 1.f;
  candidate.coefficients.fill(0.f);
  candidate.coefficients[0] = 1.f;
  candidate.box = {0, 213, 640, 426};
  auto legacy =
      yoloe::restore_e11_masks({candidate}, proto, e11.geometry, false);
  EXPECT(legacy[0].mask.rows == 334 && legacy[0].mask.cols == 1000);
  EXPECT(cv::countNonZero(legacy[0].mask) == 334000);
  candidate.box = {0, 200, 64, 210};
  legacy = yoloe::restore_e11_masks({candidate}, proto, e11.geometry, true);
  EXPECT(legacy[0].mask.rows == 0 && legacy[0].mask.cols == 100);
  candidate.box = {0, 213, 640, 426};
  candidate.coefficients[0] = 0.5f;
  legacy = yoloe::restore_e11_masks({candidate}, proto, e11.geometry, false);
  EXPECT(cv::countNonZero(legacy[0].mask) == 0);
  rejects([&] {
    yoloe::restore_e11_masks({candidate}, proto, prepared.geometry, false);
  });
  // An 8x8 binary pattern produces a Lanczos overshoot of 2 at 17x17.
  auto square = yoloe::make_geometry(340, 340, yoloe::Protocol::E11);
  std::fill(proto.begin(), proto.end(), 0.f);
  int signs[8] = {1, 0, 1, 0, 0, 1, 0, 1};
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x)
      proto[(y * 160 + x) * 32] = signs[y] == signs[x] ? 1.f : 0.f;
  candidate.box = {0, 0, 32, 32};
  candidate.coefficients[0] = 1.f;
  legacy = yoloe::restore_e11_masks({candidate}, proto, square, false);
  double maximum;
  cv::minMaxLoc(legacy[0].mask, nullptr, &maximum);
  EXPECT(legacy[0].mask.rows == 17 && legacy[0].mask.cols == 17);
  EXPECT(maximum == 1);
}
