// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include "platform_identity.h"
#include "sha256.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
namespace pose {
static double number(const std::string &s) {
  size_t pos = 0;
  double v = std::stod(s, &pos);
  // Reject trailing characters that std::stod would silently leave unparsed.
  if (pos != s.size() || !std::isfinite(v))
    throw std::invalid_argument("Invalid number");
  return v;
}
static void parse_boxes(Options &o, std::string value) {
  // Wrap a single CSV box as one row so all formats share the JSON checks.
  if (std::filesystem::path(value).extension() == ".json") {
    std::ifstream file(value);
    if (!file)
      throw std::invalid_argument("Cannot open bbox JSON");
    value.assign(std::istreambuf_iterator<char>(file), {});
  } else if (value.find_first_not_of(" \n\r\t") == std::string::npos ||
             value[value.find_first_not_of(" \n\r\t")] != '[')
    value = "[[" + value + "]]";
  cv::FileStorage json("{\"boxes\":" + value + "}",
                       cv::FileStorage::READ | cv::FileStorage::MEMORY |
                           cv::FileStorage::FORMAT_JSON);
  auto rows = json["boxes"];
  if (!rows.isSeq() || !rows.size())
    throw std::invalid_argument("Expected bbox list");
  // Retain input order so each JSON result maps back to its detector box.
  for (auto row : rows) {
    if (!row.isSeq() || row.size() != 4)
      throw std::invalid_argument("Expected xyxy");
    Box b;
    for (int j = 0; j < 4; j++) {
      if (!row[j].isInt() && !row[j].isReal())
        throw std::invalid_argument("Expected numeric bbox");
      b[j] = double(row[j]);
      if (!std::isfinite(b[j]) || std::abs(b[j]) > 1e8)
        throw std::invalid_argument("Invalid bbox");
    }
    if (b[2] <= b[0] || b[3] <= b[1])
      throw std::invalid_argument("Empty bbox");
    o.boxes.push_back(b);
  }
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
      std::cout << "--target auto|x5|s100|s100p|s600 --variant "
                   "hand-21|body-17|wholebody-133 --model-path FILE --image "
                   "FILE [--bbox xyxy|JSON] [--score-thres N] [--output-dir "
                   "DIR] [--no-save] [--list-models] [--dry-run]\n";
      o.preview = true;
      return o;
    } else {
      if (++i >= argc)
        throw std::invalid_argument("Missing value for " + key);
      std::string v = argv[i];
      if (key == "--target")
        o.target = v;
      else if (key == "--variant")
        o.variant = v;
      else if (key == "--model-path")
        o.model = v;
      else if (key == "--image")
        o.image = v;
      else if (key == "--bbox")
        parse_boxes(o, v);
      else if (key == "--output-dir")
        o.output = v;
      else if (key == "--score-thres")
        o.threshold = number(v);
      else
        throw std::invalid_argument("Unknown argument " + key);
    }
  }
  if (o.target != "auto" && o.target != BOARD)
    throw std::invalid_argument("Unknown or incompatible target");
  profile(BOARD, o.variant);
  // List the compiled board profiles without probing local hardware.
  if (o.list) {
    std::cout << BOARD << " hand-21 body-17 wholebody-133\n";
    return o;
  }
  // One empty optional requests the full image from preprocess.
  if (o.boxes.empty())
    o.boxes.push_back({});
  if (o.target == "auto")
    o.target = rdk::identify_target(rdk::read_native_identity());
  if (o.target != BOARD)
    throw std::invalid_argument("Unknown or incompatible target");

  if (!o.model.empty() && std::filesystem::path(o.model).extension() !=
                              (o.target == "x5" ? ".bin" : ".hbm"))
    throw std::invalid_argument("Invalid suffix");
  if (o.threshold < 0 || o.threshold > 1)
    throw std::invalid_argument("Expected threshold in [0,1]");
  if (o.preview)
    std::cout << o.target << " " << o.variant << " " << o.model << "\n";
  else {
    if (o.image.empty() || o.model.empty())
      throw std::invalid_argument("Provide --image and --model-path");
    // Keep the model digest on stderr so stdout remains a JSON document.
    auto digest = rdk::sha256_file(o.model);
    if (digest.empty())
      throw std::runtime_error("Cannot read model");
    std::cerr << "model_sha256=" << digest << "\n";
  }
  return o;
}
void deliver(const Options &o, cv::Mat image,
             const std::vector<Result> &results) {
  // Nine significant digits preserve float32 values across a JSON round trip.
  std::cout << std::setprecision(9) << "[";
  bool first = true;
  for (const auto &r : results) {
    if (!first)
      std::cout << ",";
    first = false;
    std::cout << "[";
    for (size_t i = 0; i < r.size(); i++) {
      auto p = r[i];
      if (i)
        std::cout << ",";
      std::cout << "[" << p[0] << "," << p[1] << "," << p[2] << "]";
      // Apply the score threshold only to drawing, after emitting the full row.
      if (o.save && double(p[2]) >= o.threshold)
        cv::circle(image, {cvRound(p[0]), cvRound(p[1])}, 3, {0, 220, 255}, -1);
    }
    std::cout << "]";
  }
  std::cout << "]\n";
  if (o.save) {
    std::filesystem::create_directories(o.output);
    if (!cv::imwrite(o.output + "/pose.png", image))
      throw std::runtime_error("Cannot save pose.png");
  }
}
} // namespace pose
