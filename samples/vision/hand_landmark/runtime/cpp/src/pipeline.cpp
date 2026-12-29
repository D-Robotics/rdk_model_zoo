// SPDX-License-Identifier: Apache-2.0
#include "pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>

namespace hand {

void Config::validate() const {
  if (!(score >= 0 && score <= 1 && nms >= 0 && nms <= 1 && presence >= 0 &&
        presence <= 1 && limit > 0))
    throw std::invalid_argument("Invalid threshold or max-hands");
}

cv::Matx23d ROI::matrix() const {
  if (!(size > 0 && std::isfinite(size) && std::isfinite(cx) &&
        std::isfinite(cy) && std::isfinite(rotation)))
    throw std::invalid_argument("Invalid ROI");
  // Rotate clockwise in image coordinates and map (112, 112) to the ROI center.
  double a = std::cos(rotation) * size / 224,
         b = std::sin(rotation) * size / 224;
  return {a, -b, cx - 112 * (a - b), b, a, cy - 112 * (a + b)};
}

static void check(const cv::Mat &image) {
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected nonempty uint8 BGR image");
}

static cv::Mat nv12(const cv::Mat &bgr) {
  cv::Mat planar;
  cv::cvtColor(bgr, planar, cv::COLOR_BGR2YUV_I420);
  int area = bgr.cols * bgr.rows;
  // Copy the I420 chroma first so interleaving U and V cannot overwrite a sample.
  auto uv = planar.rowRange(bgr.rows, planar.rows).clone();
  for (int i = 0; i < area / 4; ++i) {
    planar.data[area + 2 * i] = uv.data[i];
    planar.data[area + 2 * i + 1] = uv.data[area / 4 + i];
  }
  return planar;
}

Prepared<Letterbox> PalmDetector::preprocess(const cv::Mat &image) const {
  check(image);
  // Keep fractional padding for the inverse transform used by the SSD decoder.
  double s = 192. / std::max(image.cols, image.rows),
         dx = (192 - image.cols * s) / 2, dy = (192 - image.rows * s) / 2;
  cv::Mat pixels;
  cv::warpAffine(image, pixels, cv::Matx23d(s, 0, dx, 0, s, dy), {192, 192});
  return {nv12(pixels), {s, dx, dy}};
}

std::vector<ROI> PalmDetector::postprocess(const Raw &raw, Letterbox ctx,
                                           Config cfg) const {
  cfg.validate();
  if (raw.size() != 2 || raw[0].size() != 2016 * 18 || raw[1].size() != 2016 ||
      !(ctx.scale > 0))
    throw std::invalid_argument("Invalid palm heads or context");
  std::vector<int> order(2016);
  std::iota(order.begin(), order.end(), 0);
  std::vector<double> scores;
  for (double logit : raw[1])
    scores.push_back(1 / (1 + std::exp(-std::clamp(logit, -80., 80.))));
  // Equal probabilities keep anchor order to break ties consistently in NMS.
  std::stable_sort(order.begin(), order.end(),
                   [&](int i, int j) { return scores[i] > scores[j]; });
  std::vector<ROI> regions;
  std::vector<cv::Rect2d> boxes;
  for (int i : order) {
    if (scores[i] < cfg.score)
      break;
    // The first 24×24 cells have two anchors each, the next 12×12 have six.
    int stride = i < 1152 ? 8 : 16, cell = i < 1152 ? i / 2 : (i - 1152) / 6,
        grid = 192 / stride;
    const float *r = raw[0].data() + i * 18;
    // Remove padding from cell centers before adding the scaled SSD offsets.
    double s = ctx.scale,
           x = ((cell % grid + .5) * stride - ctx.left) / s + r[0] / s,
           y = ((cell / grid + .5) * stride - ctx.top) / s + r[1] / s,
           w = r[2] / s, h = r[3] / s;
    // Subtract wrist (0) from middle MCP (2) to cancel their common anchor.
    double vx = (double(r[8]) - r[4]) / s, vy = (double(r[9]) - r[5]) / s;
    if (std::min(w, h) <= 0 || (vx == 0 && vy == 0))
      continue;
    cv::Rect2d box(x - w / 2, y - h / 2, w, h);
    bool reject = false;
    // Greedy NMS tests intersection > threshold × union against stronger palms.
    for (const auto &b : boxes) {
      double overlap = (box & b).area();
      if (overlap > cfg.nms * (box.area() + b.area() - overlap)) {
        reject = true;
        break;
      }
    }
    if (reject)
      continue;
    boxes.push_back(box);
    // Measure from vertical and shift half a box height toward the fingers.
    double angle = std::atan2(vx, -vy);
    regions.push_back({x + .5 * h * std::sin(angle),
                       y - .5 * h * std::cos(angle), 2.6 * std::max(w, h),
                       angle});
    if (int(regions.size()) == cfg.limit)
      break;
  }
  return regions;
}

std::vector<ROI> PalmDetector::predict(const cv::Mat &image, Config cfg) {
  auto p = preprocess(image);
  return postprocess(infer(p.nv12), p.context, cfg);
}

Prepared<ROI> HandLandmark::preprocess(const cv::Mat &image,
                                       std::optional<ROI> roi) const {
  check(image);
  ROI region = roi.value_or(ROI{image.cols / 2., image.rows / 2.,
                                double(std::max(image.cols, image.rows)), 0});
  cv::Mat pixels;
  // Sample the source via the crop-to-image affine, padding outside with black.
  cv::warpAffine(image, pixels, region.matrix(), {224, 224},
                 cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT,
                 cv::Scalar());
  return {nv12(pixels), region};
}

std::optional<Hand> HandLandmark::postprocess(const Raw &raw, ROI roi,
                                              Config cfg) const {
  cfg.validate();
  if (raw.size() != 3 || raw[0].size() != 63 || raw[1].size() != 1 ||
      raw[2].size() != 1)
    throw std::invalid_argument("Invalid landmark heads");
  if (raw[1][0] < cfg.presence)
    return {};
  Hand result{raw[1][0], raw[2][0], {}};
  // Map all 21 XY pairs through the crop affine. Relative Z only changes scale.
  auto m = roi.matrix();
  for (int i = 0; i < 63; i += 3) {
    auto xy = m * cv::Vec3d(raw[0][i], raw[0][i + 1], 1.);
    result.landmarks.emplace_back(xy[0], xy[1], raw[0][i + 2] * roi.size / 224);
  }
  return result;
}

std::optional<Hand> HandLandmark::predict(const cv::Mat &image,
                                          std::optional<ROI> roi, Config cfg) {
  auto p = preprocess(image, roi);
  return postprocess(infer(p.nv12), p.context, cfg);
}

HandPipeline::HandPipeline(const std::string &a, const std::string &b)
    : palm(a.empty() ? nullptr : std::make_unique<PalmDetector>(a)),
      landmark(b) {}
std::vector<Hand> HandPipeline::predict(const cv::Mat &image, Config cfg) {
  cfg.validate();
  std::vector<Hand> hands;
  if (palm) {
    // The detector caps proposals before the regressor filters by presence.
    for (auto roi : palm->predict(image, cfg))
      if (auto h = landmark.predict(image, roi, cfg))
        hands.push_back(*h);
  } else if (auto h = landmark.predict(image, {}, cfg))
    hands.push_back(*h);
  return hands;
}
} // namespace hand
