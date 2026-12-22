// SPDX-License-Identifier: Apache-2.0
#include "pipeline.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
extern int live, failure;
int main() {
  std::string ext = std::string(BOARD) == "x5" ? ".bin" : ".hbm";
  cv::Mat image(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
  for (int y = 0; y < image.rows; ++y)
    for (int x = 0; x < image.cols; ++x)
      image.at<cv::Vec3b>(y, x) = cv::Vec3b(x % 256, y, (x + y) % 256);
  for (failure = 0; failure <= 6; failure++) {
    bool threw = false;
    try {
      hand::HandPipeline pipeline("palm" + ext, "landmark" + ext);
      auto results = pipeline.predict(image);
      assert(results.size() == 1 && results[0].label() == "Left");
      assert(results[0].landmarks.size() == 21);
      hand::PalmDetector detector("palm" + ext);
      auto prepared = detector.preprocess(image);
      auto regions =
          detector.postprocess(detector.infer(prepared.nv12), prepared.context);
      assert(regions.size() == 1);
      assert(std::abs(regions[0].rotation - std::atan2(3., 4.)) < 1e-10);
      hand::HandLandmark landmark("landmark" + ext);
      auto crop = landmark.preprocess(image, regions[0]);
      std::ofstream file("crop.nv12", std::ios::binary);
      file.write(reinterpret_cast<const char *>(crop.nv12.data),
                 crop.nv12.total());
      assert(file.good());
      auto raw = landmark.infer(crop.nv12);
      auto result = landmark.postprocess(raw, crop.context);
      assert(result && result->landmarks == results[0].landmarks);
      assert(pipeline.predict(image, {.5, .3, .9, 2}).empty());
      assert(pipeline.predict(image, {1, .3, .5, 2}).empty());
      assert(raw[1][0] == .75f);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    assert(threw == (failure != 0));
    assert(live == 0);
  }
}
