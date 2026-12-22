// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include "platform_identity.h"
#include "sha256.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
namespace ds {
namespace fs = std::filesystem;
namespace {
std::vector<Spec> models() {
  std::ifstream file(SAMPLE "/model/variants.json");
  if (!file)
    throw std::runtime_error("Missing variants.json");
  std::string json((std::istreambuf_iterator<char>(file)), {});
  cv::FileStorage data(json, cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                 cv::FileStorage::FORMAT_JSON);
  std::vector<Spec> rows;
  for (auto n : data["variants"]) {
    auto size = [&](const char *key) {
      return cv::Size(int(n[key][0]), int(n[key][1]));
    };
    rows.push_back({std::string(n["target"]), std::string(n["variant"]),
                    std::string(n["filename"]), size("input_size"),
                    size("output_size")});
    if (std::string(n["input_format"]) != "nv12")
      throw std::runtime_error("Expected NV12");
  }
  return rows;
}
void npy(fs::path path, const cv::Mat &a) {
  std::ofstream f(path, std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(a.rows) + ", " + std::to_string(a.cols) +
                       "), }";
  header.append(63 - (10 + header.size()) % 64, ' ');
  header += '\n';
  f.write("\x93NUMPY\1\0", 8);
  f.put(char(header.size() & 255));
  f.put(char(header.size() >> 8));
  f.write(header.data(), header.size());
  for (int y = 0; y < a.rows; y++)
    f.write(reinterpret_cast<const char *>(a.ptr(y)), a.cols * 4);
  f.close();
}
} // namespace
Options parse(const std::vector<std::string> &args) {
  Options o;
  std::string target = "auto", version = "auto";
  for (size_t i = 0; i < args.size(); i++) {
    auto key = args[i];
    if (key == "--list-models") {
      o.list = true;
      continue;
    }
    if (key == "--dry-run") {
      o.dry = true;
      continue;
    }
    if (++i == args.size() || args[i].empty() || args[i].rfind("--", 0) == 0)
      throw std::invalid_argument("Missing " + key);
    auto v = args[i];
    if (key == "--target")
      target = v;
    else if (key == "--variant")
      version = v;
    else if (key == "--left")
      o.left = v;
    else if (key == "--right")
      o.right = v;
    else if (key == "--output-dir")
      o.dir = v;
    else if (key == "--model")
      o.model = v;
    else {
      size_t end = 0;
      double value = std::stod(v, &end);
      if (end != v.size() || !std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Invalid " + key);
      if (key == "--fx")
        o.fx = value;
      else if (key == "--baseline")
        o.baseline = value;
      else if (key == "--vis-max-disp")
        o.maximum = value;
      else
        throw std::invalid_argument("Unknown " + key);
    }
  }
  validate(o.fx, o.baseline);
  if (o.list && target == "auto" &&
      (version == "auto" || version == "v2.4" || version == "v2.7" ||
       version == "v3.1"))
    return o;
  auto board = rdk::identify_target(rdk::read_native_identity());
  if (target == "auto")
    target = board;
  if (version == "auto")
    version = target == "x5" ? "v2.7" : "v3.1";
  if (!board.empty() && target != board)
    throw std::invalid_argument("Board mismatch");
  for (auto row : models())
    if (target == row.target && version == row.variant) {
      o.spec = row;
      if (o.model.empty())
        o.model = SAMPLE "/model/" + row.filename;
      if (fs::path(o.model).extension() != fs::path(row.filename).extension())
        throw std::invalid_argument("Model extension mismatch");
      return o;
    }
  throw std::invalid_argument("Unknown board or unsupported variant");
}
bool describe(const Options &o) {
  if (o.list) {
    for (auto s : models())
      std::cout << s.target << " " << s.variant << " " << s.filename << "\n";
  } else if (o.dry)
    std::cout << o.spec.target << " " << o.spec.variant << " " << o.model
              << "\n";
  return o.list || o.dry;
}
void save(const Options &o, const Result &r) {
  fs::path dir = o.dir;
  fs::create_directories(dir);
  npy(dir / "disparity.npy", r.disparity);
  double limit;
  cv::minMaxLoc(r.disparity, nullptr, &limit);
  limit = o.maximum.value_or(limit);
  cv::Mat index, color;
  cv::Mat clipped;
  cv::min(r.disparity, limit, clipped);
  clipped.convertTo(index, CV_8U, limit > 0 ? 255 / limit : 1);
  cv::applyColorMap(index, color, cv::COLORMAP_TURBO);
  color.setTo(cv::Scalar(), r.disparity <= 0);
  if (!cv::imwrite((dir / "disparity_color.png").string(), color))
    throw std::runtime_error("Preview write failed");
  if (!r.depth.empty()) {
    npy(dir / "depth_m.npy", r.depth);
    cv::Mat mm;
    cv::min(r.depth, 65.535, mm);
    mm.convertTo(mm, CV_16U, 1000);
    if (!cv::imwrite((dir / "depth_mm.png").string(), mm))
      throw std::runtime_error("Depth write failed");
  } else {
    for (auto name : {"depth_m.npy", "depth_mm.png"}) {
      auto path = dir / name;
      if (fs::is_directory(fs::symlink_status(path)))
        throw std::runtime_error("Expected a depth file");
      fs::remove(path);
    }
  }
  auto env = std::getenv("HB_DNN_USER_DEFINED_L2M_SIZES");
  cv::FileStorage report("report.json",
                         cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  if (!report.isOpened())
    throw std::runtime_error("Report write failed");
  report << "target" << o.spec.target << "variant" << o.spec.variant << "sha256"
         << rdk::sha256_file(o.model) << "HB_DNN_USER_DEFINED_L2M_SIZES"
         << (env ? env : "");
  if (o.fx)
    report << "fx" << *o.fx << "baseline" << *o.baseline;
  auto json = report.releaseAndGetString();
  // OpenCV FileStorage has no JSON null writer.
  if (!o.fx)
    json.insert(json.rfind('}'),
                ",\n    \"fx\": null,\n    \"baseline\": null\n");
  std::ofstream file(dir / "report.json");
  if (!(file << json).flush())
    throw std::runtime_error("Report write failed");
}
} // namespace ds
