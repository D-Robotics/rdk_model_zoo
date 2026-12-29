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

// Load the authoritative target/variant geometry matrix from model/variants.json.
std::vector<Spec> load_models() {
  std::ifstream file(SAMPLE "/model/variants.json");
  if (!file) {
    throw std::runtime_error("Missing variants.json");
  }
  std::string json((std::istreambuf_iterator<char>(file)), {});
  cv::FileStorage data(json, cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                 cv::FileStorage::FORMAT_JSON);

  std::vector<Spec> rows;
  for (auto node : data["variants"]) {
    auto read_size = [&](const char *key) {
      return cv::Size(int(node[key][0]), int(node[key][1]));
    };
    rows.push_back({std::string(node["target"]), std::string(node["variant"]),
                    std::string(node["filename"]), read_size("input_size"),
                    read_size("output_size")});
    if (std::string(node["input_format"]) != "nv12") {
      throw std::runtime_error("Expected NV12");
    }
  }
  return rows;
}

// Write a 2D CV_32F matrix in NumPy v1.0 (.npy) little-endian format.
void write_npy(fs::path path, const cv::Mat &array) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);

  // Align the 10-byte preamble + header dict to a 64-byte boundary.
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(array.rows) + ", " +
                       std::to_string(array.cols) + "), }";
  header.append(63 - (10 + header.size()) % 64, ' ');
  header += '\n';

  file.write("\x93NUMPY\1\0", 8);
  file.put(char(header.size() & 255));
  file.put(char(header.size() >> 8));
  file.write(header.data(), header.size());
  for (int y = 0; y < array.rows; ++y) {
    file.write(reinterpret_cast<const char *>(array.ptr(y)), array.cols * 4);
  }
  file.close();
}

} // namespace

Options parse(const std::vector<std::string> &args) {
  Options opts;
  std::string target = "auto";
  std::string version = "auto";

  // Step 1: Parse space-separated CLI flags and validate positive numeric options.
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &key = args[i];
    if (key == "--list-models") {
      opts.list = true;
      continue;
    }
    if (key == "--dry-run") {
      opts.dry = true;
      continue;
    }
    if (++i == args.size() || args[i].empty() || args[i].rfind("--", 0) == 0) {
      throw std::invalid_argument("Missing " + key);
    }

    const auto &val = args[i];
    if (key == "--target") {
      target = val;
    } else if (key == "--variant") {
      version = val;
    } else if (key == "--left") {
      opts.left = val;
    } else if (key == "--right") {
      opts.right = val;
    } else if (key == "--output-dir") {
      opts.dir = val;
    } else if (key == "--model") {
      opts.model = val;
    } else if (key == "--fx" || key == "--baseline" ||
               key == "--vis-max-disp") {
      size_t end = 0;
      const double numeric = std::stod(val, &end);
      if (end != val.size() || !std::isfinite(numeric) || numeric <= 0) {
        throw std::invalid_argument("Invalid " + key);
      }
      if (key == "--fx") {
        opts.fx = numeric;
      } else if (key == "--baseline") {
        opts.baseline = numeric;
      } else {
        opts.maximum = numeric;
      }
    } else {
      throw std::invalid_argument("Unknown " + key);
    }
  }

  validate(opts.fx, opts.baseline);

  // Allow listing the full matrix without querying local board identity.
  if (opts.list && target == "auto" &&
      (version == "auto" || version == "v2.4" || version == "v2.7" ||
       version == "v3.1")) {
    return opts;
  }

  // Step 2: Resolve 'auto' target/variant and enforce local board consistency.
  const auto board = rdk::identify_target(rdk::read_native_identity());
  if (target == "auto") {
    target = board;
  }
  if (version == "auto") {
    version = target == "x5" ? "v2.7" : "v3.1";
  }
  if (!board.empty() && target != board) {
    throw std::invalid_argument("Board mismatch");
  }

  // Step 3: Match the requested target/variant against variants.json.
  for (const auto &row : load_models()) {
    if (target == row.target && version == row.variant) {
      opts.spec = row;
      if (opts.model.empty()) {
        opts.model = SAMPLE "/model/" + row.filename;
      }
      if (fs::path(opts.model).extension() !=
          fs::path(row.filename).extension()) {
        throw std::invalid_argument("Model extension mismatch");
      }
      return opts;
    }
  }
  throw std::invalid_argument("Unknown board or unsupported variant");
}

bool describe(const Options &opts) {
  if (opts.list) {
    for (const auto &spec : load_models()) {
      std::cout << spec.target << " " << spec.variant << " " << spec.filename
                << "\n";
    }
  } else if (opts.dry) {
    std::cout << opts.spec.target << " " << opts.spec.variant << " "
              << opts.model << "\n";
  }
  return opts.list || opts.dry;
}

void save(const Options &opts, const Result &result) {
  const fs::path output_dir = opts.dir;
  fs::create_directories(output_dir);

  // Save float32 disparity map and render Turbo color preview (invalids black).
  write_npy(output_dir / "disparity.npy", result.disparity);
  double max_disp = 0.0;
  cv::minMaxLoc(result.disparity, nullptr, &max_disp);
  max_disp = opts.maximum.value_or(max_disp);

  cv::Mat clipped;
  cv::Mat indices;
  cv::Mat color_map;
  cv::min(result.disparity, max_disp, clipped);
  clipped.convertTo(indices, CV_8U, max_disp > 0 ? 255.0 / max_disp : 1.0);
  cv::applyColorMap(indices, color_map, cv::COLORMAP_TURBO);
  color_map.setTo(cv::Scalar(), result.disparity <= 0);
  if (!cv::imwrite((output_dir / "disparity_color.png").string(), color_map)) {
    throw std::runtime_error("Preview write failed");
  }

  // Write metric depth when calibrated; remove stale depth files otherwise.
  if (!result.depth.empty()) {
    write_npy(output_dir / "depth_m.npy", result.depth);
    cv::Mat depth_mm;
    cv::min(result.depth, 65.535, depth_mm);
    depth_mm.convertTo(depth_mm, CV_16U, 1000.0);
    if (!cv::imwrite((output_dir / "depth_mm.png").string(), depth_mm)) {
      throw std::runtime_error("Depth write failed");
    }
  } else {
    for (const auto *stale_name : {"depth_m.npy", "depth_mm.png"}) {
      const auto stale_path = output_dir / stale_name;
      if (fs::is_directory(fs::symlink_status(stale_path))) {
        throw std::runtime_error("Expected a depth file");
      }
      fs::remove(stale_path);
    }
  }

  // Write provenance JSON including artifact SHA-256 and L2M environment value.
  const auto *l2m_env = std::getenv("HB_DNN_USER_DEFINED_L2M_SIZES");
  cv::FileStorage report("report.json",
                         cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  if (!report.isOpened()) {
    throw std::runtime_error("Report write failed");
  }
  report << "target" << opts.spec.target << "variant" << opts.spec.variant
         << "sha256" << rdk::sha256_file(opts.model)
         << "HB_DNN_USER_DEFINED_L2M_SIZES" << (l2m_env ? l2m_env : "");
  if (opts.fx) {
    report << "fx" << *opts.fx << "baseline" << *opts.baseline;
  }

  std::string json = report.releaseAndGetString();
  // OpenCV FileStorage has no JSON null writer, so emit null fields explicitly.
  if (!opts.fx) {
    json.insert(json.rfind('}'),
                ",\n    \"fx\": null,\n    \"baseline\": null\n");
  }
  std::ofstream report_file(output_dir / "report.json");
  if (!(report_file << json).flush()) {
    throw std::runtime_error("Report write failed");
  }
}

} // namespace ds
