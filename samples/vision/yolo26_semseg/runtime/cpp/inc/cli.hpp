#pragma once
/*
 * Copyright (c) 2026, D-Robotics.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <opencv2/core.hpp>
#include <string>

namespace yolo {
/** Timing controls for private per-stream pipelines. */
struct BenchmarkOptions {
  int warmup_frames = 20;
  int runs_per_round = 200;
  int rounds = 3;
  int pipeline_streams = 1;
  // 0 means all online CPUs; otherwise a positive OpenCV thread count.
  int opencv_threads = 0;
  std::string runtime_source_sha256;
  std::string executable_sha256;
  std::string json_path;
};

struct Options {
  std::string model, image, output = "canvas.png";
  BenchmarkOptions benchmark;
  bool timing = false, save = true;
};
/** Parse strict native flags and reject conflicting benchmark controls. */
Options parse(int argc, char **argv);
/** Check the destination, set OpenCV threads and decode one BGR image. */
cv::Mat load_image(const Options &options);
/** Write the padded class IDs to a new PNG. */
void save_labels(const std::string &path, const cv::Mat &labels);
/** Measure independent streams on a shared, decoded frame. */
int benchmark(const Options &options, const cv::Mat &image);
} // namespace yolo
