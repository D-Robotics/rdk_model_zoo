// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include "platform_identity.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

namespace hand {

Options parse(const std::vector<std::string> &args) {
  Options o;
  for (size_t i = 0; i < args.size(); ++i) {
    auto k = args[i];
    if (k == "--list-models")
      o.list = true;
    else if (k == "--dry-run")
      o.dry = true;
    else if (k == "--skip-palm")
      o.skip = true;
    else if (k == "--no-save")
      o.no_save = true;
    else if (k == "--help" || k == "-h")
      o.help = true;
    else {
      // Value options consume a separate token. Keep a following flag out of the value.
      if (++i >= args.size() || args[i].empty() || args[i].find("--") == 0)
        throw std::invalid_argument("Missing value for " + k);
      const auto &v = args[i];
      if (k == "--target")
        o.target = v;
      else if (k == "--palm-model")
        o.palm = v;
      else if (k == "--landmark-model")
        o.landmark = v;
      else if (k == "--image")
        o.image = v;
      else if (k == "--output-dir")
        o.output = v;
      else {
        size_t end = 0;
        if (k == "--max-hands")
          o.config.limit = std::stoi(v, &end);
        else if (k == "--score-thres")
          o.config.score = std::stod(v, &end);
        else if (k == "--nms-thres")
          o.config.nms = std::stod(v, &end);
        else if (k == "--hand-thres")
          o.config.presence = std::stod(v, &end);
        else
          throw std::invalid_argument("Unknown option " + k);
        // Reject trailing characters that stoi and stod would otherwise ignore.
        if (end != v.size())
          throw std::invalid_argument("Bad number for " + k);
      }
    }
  }
  o.config.validate();
  // An empty detector path tells HandPipeline to process one upright crop.
  if (o.skip)
    o.palm.clear();
  // Help and model listings also work on hosts without RDK identity files.
  if (o.help || o.list)
    return o;
  if (o.target == "auto")
    o.target = rdk::identify_target(rdk::read_native_identity());
  if (o.target != BOARD)
    throw std::invalid_argument("Target must match build " +
                                std::string(BOARD));
  for (const auto &path : {o.palm, o.landmark})
    if (!path.empty() && std::filesystem::path(path).extension() !=
                             (o.target == "x5" ? ".bin" : ".hbm"))
      throw std::invalid_argument("Wrong model suffix");
  // A preview can check the build target without local models or an image.
  if (!o.dry &&
      (o.image.empty() || o.landmark.empty() || (!o.skip && o.palm.empty())))
    throw std::invalid_argument("Supply image and model paths or see --help");
  return o;
}

bool preview(const Options &o) {
  if (o.help)
    std::cout << "--target auto|x5|s100|s100p|s600 --image FILE "
                 "--landmark-model FILE (--palm-model FILE | --skip-palm) "
                 "[--score-thres F --nms-thres F --hand-thres F --max-hands N "
                 "--output-dir DIR --no-save --list-models --dry-run]\n";
  else if (o.list) {
    for (std::string t : {"x5", "s100", "s100p", "s600"}) {
      auto ext = t == "x5" ? ".bin" : ".hbm";
      std::cout << t << " palm" << ext << " landmark" << ext << " manual\n";
    }
  } else if (o.dry)
    std::cout << o.target << " palm=" << (o.skip ? "skipped" : o.palm)
              << " landmark=" << o.landmark << " image=" << o.image << '\n';
  else
    return false;
  return true;
}

cv::Mat load(const std::string &path) {
  auto image = cv::imread(path);
  if (image.empty())
    throw std::runtime_error("Cannot read " + path);
  return image;
}

void deliver(const Options &o, const std::vector<Hand> &hands) {
  std::ostringstream out;
  // Preserve double precision when projected pixels round-trip through JSON.
  out << std::setprecision(17) << '[';
  for (size_t i = 0; i < hands.size(); ++i) {
    const auto &h = hands[i];
    if (i)
      out << ',';
    out << "{\"label\":\"" << h.label() << "\",\"hand_flag\":" << h.flag
        << ",\"handedness\":" << h.right << ",\"landmarks\":[";
    for (size_t j = 0; j < h.landmarks.size(); ++j) {
      auto p = h.landmarks[j];
      if (j)
        out << ',';
      out << '[' << p.x << ',' << p.y << ',' << p.z << ']';
    }
    out << "]}";
  }
  out << "]\n";
  std::cout << out.str();
  if (!o.no_save) {
    std::filesystem::create_directories(o.output);
    std::ofstream file(std::filesystem::path(o.output) / "hands.json");
    // Surface delayed writes as CLI errors even if opening the file succeeded.
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << out.str();
    file.close();
  }
}
} // namespace hand
