#pragma once
/*
 * Copyright (c) 2026, D-Robotics.
 * SPDX-License-Identifier: Apache-2.0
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

#include <string>
#include <vector>

namespace cv {
class Mat;
}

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

/** Native single-crop or benchmark arguments after launcher selection. */
struct Options {
  std::string model, image, output = "embedding.json";
  BenchmarkOptions benchmark;
  int resize_type = 0;
  bool resize_type_given = false;
  bool timing = false, save = true;
};

/** Parse strict native flags and reject conflicting benchmark controls. */
Options parse(int argc, char **argv);

/** Run one prediction or benchmark independent streams on a decoded frame. */
int execute(const Options &);

namespace detail {
/** Validate output paths, configure OpenCV and decode a CV_8UC3 crop. */
cv::Mat load_image(const Options &options, int online_threads);

/** Print the unit vector and optionally save it as a flat JSON array. */
void write_embedding(const Options &options, const std::vector<double> &embedding);
} // namespace detail

} // namespace yolo
