// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include "platform_identity.h"
#include "sha256.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>

namespace xfeat {

static double number(const std::string &s) {
  size_t pos = 0;
  double v = std::stod(s, &pos);
  // Reject partial conversions and nonfinite values before checking ranges.
  if (pos != s.size() || !std::isfinite(v))
    throw std::invalid_argument("Invalid number");
  return v;
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; i++) {
    std::string key = argv[i];
    if (key == "--no-save")
      o.save = false;
    else if (key == "--dry-run")
      o.preview = true;
    else if (key == "--list-models")
      o.list = true;
    else if (key == "--help") {
      std::cout
          << "--target auto|x5|s100|s100p|s600 --model-path FILE --image0 FILE "
             "[--image1 FILE] [--max-kpts N] [--min-cossim N] [--ransac-thresh "
             "N] [--output-dir DIR] [--no-save] [--dry-run] [--list-models]\n";
      o.preview = true;
      return o;
    } else {
      // Every remaining option consumes the next token, including negative cosines.
      if (++i >= argc)
        throw std::invalid_argument("Missing value for " + key);
      std::string v = argv[i];
      if (key == "--target")
        o.target = v;
      else if (key == "--model-path")
        o.model = v;
      else if (key == "--image0")
        o.image0 = v;
      else if (key == "--image1")
        o.image1 = v;
      else if (key == "--max-kpts") {
        size_t pos;
        o.limit = std::stoi(v, &pos);
        if (pos != v.size())
          throw std::invalid_argument("Expected integer");
      } else if (key == "--min-cossim")
        o.cosine = number(v);
      else if (key == "--ransac-thresh")
        o.threshold = number(v);
      else if (key == "--output-dir")
        o.output = v;
      else
        throw std::invalid_argument("Unknown argument " + key);
    }
  }
  if (o.target != "auto" && o.target != BOARD)
    throw std::invalid_argument("Unknown or incompatible target");
  // List the compiled target without probing the host or loading a graph.
  if (o.list) {
    std::cout << BOARD << " 640x480 "
              << (std::string(BOARD) == "x5" ? ".bin" : ".hbm") << "\n";
    return o;
  }
  // An auto-detected board must match the target selected at build time.
  if (o.target == "auto")
    o.target = rdk::identify_target(rdk::read_native_identity());
  if (o.target != BOARD)
    throw std::invalid_argument("Unknown or incompatible target");

  if (!o.model.empty() && std::filesystem::path(o.model).extension() !=
                              (o.target == "x5" ? ".bin" : ".hbm"))
    throw std::invalid_argument("Invalid suffix");
  if (o.threshold <= 0 || o.cosine < -1 || o.cosine > 1 || o.limit < 1 ||
      o.limit > 307200)
    throw std::invalid_argument("Invalid matching parameters");
  // A preview checks the options before requiring files for inference.
  if (o.preview)
    std::cout << BOARD << " 640x480 " << o.model << '\n';
  else if (o.model.empty() || o.image0.empty())
    throw std::invalid_argument("Provide --model-path and --image0");
  return o;
}

template <class F> static void array(std::ostream &s, size_t size, F write) {
  s << '[';
  for (size_t i = 0; i < size; ++i) {
    if (i)
      s << ',';
    write(i);
  }
  s << ']';
}

void deliver(const Options &o, const Result &r, const Matches &m,
             const cv::Mat &a, const cv::Mat &b) {
  std::ostringstream s;
  // Keep enough digits to round-trip double-precision cosines and homographies.
  s << std::setprecision(17) << "{\"model_sha256\":\""
    << rdk::sha256_file(o.model) << "\"";
  auto points = [&](const auto &p) {
    array(s, p.size(),
          [&](size_t i) { s << '[' << p[i].x << ',' << p[i].y << ']'; });
  };
  auto values = [&](const auto &v) {
    array(s, v.size(), [&](size_t i) { s << v[i]; });
  };
  size_t n = m.indices.size();
  // A second image selects the pair schema even when no matches survive.
  if (b.empty()) {
    s << ",\"keypoints\":";
    points(r.keypoints);
    s << ",\"scores\":";
    values(r.scores);
    s << ",\"descriptors\":";
    array(s, r.descriptors.size(), [&](size_t i) { values(r.descriptors[i]); });
  } else {
    s << ",\"match_count\":" << n << ",\"inlier_count\":"
      << std::count(m.inliers.begin(), m.inliers.end(), 1);
    s << ",\"points0\":";
    points(m.points0);
    s << ",\"points1\":";
    points(m.points1);
    s << ",\"cosines\":";
    values(m.cosines);
    s << ",\"indices\":";
    array(s, n, [&](size_t i) {
      s << '[' << m.indices[i][0] << ',' << m.indices[i][1] << ']';
    });
    s << ",\"inliers\":";
    array(s, n, [&](size_t i) { s << (m.inliers[i] ? "true" : "false"); });
    s << ",\"homography\":";
    if (m.homography.empty())
      s << "null";
    else
      array(s, 3, [&](size_t y) {
        array(s, 3, [&](size_t x) { s << m.homography.at<double>(y, x); });
      });
  }
  s << "}\n";
  std::cout << s.str();
  // Print the same JSON in both modes, but skip all filesystem writes for --no-save.
  if (!o.save)
    return;
  std::filesystem::path dir(o.output);
  std::filesystem::create_directories(dir);
  std::ofstream f(dir / (b.empty() ? "features.json" : "matches.json"));
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f << s.str();
  f.close();
  if (!b.empty()) {
    // Keep both images at native resolution and pad the shorter one below with black.
    cv::Mat canvas =
        cv::Mat::zeros(std::max(a.rows, b.rows), a.cols + b.cols, CV_8UC3);
    a.copyTo(canvas(cv::Rect(0, 0, a.cols, a.rows)));
    b.copyTo(canvas(cv::Rect(a.cols, 0, b.cols, b.rows)));
    // Shift only the right endpoint from image coordinates to canvas coordinates.
    for (size_t i = 0; i < n; i++)
      cv::line(canvas, m.points0[i], m.points1[i] + cv::Point2f(a.cols, 0),
               m.inliers[i] ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 220));
    if (!cv::imwrite((dir / "matches.png").string(), canvas))
      throw std::runtime_error("Cannot write matches.png");
  }
}
} // namespace xfeat
