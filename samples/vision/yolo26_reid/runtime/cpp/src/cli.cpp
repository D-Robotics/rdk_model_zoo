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

#include "cli.hpp"
#include "reid.hpp"
#include "../../../../../../utils/c_utils/sha256.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace yolo {
namespace {

struct StageTiming {
  double preprocess_ms = 0.0;
  double runtime_ms = 0.0;
  double postprocess_ms = 0.0;
  double end_to_end_ms = 0.0;
};

struct StageSamples {
  std::vector<double> preprocess;
  std::vector<double> runtime;
  std::vector<double> postprocess;
  std::vector<double> end_to_end;

  void add(const StageTiming &timing) {
    preprocess.push_back(timing.preprocess_ms);
    runtime.push_back(timing.runtime_ms);
    postprocess.push_back(timing.postprocess_ms);
    end_to_end.push_back(timing.end_to_end_ms);
  }

  void append(const StageSamples &other) {
    preprocess.insert(preprocess.end(), other.preprocess.begin(),
                      other.preprocess.end());
    runtime.insert(runtime.end(), other.runtime.begin(), other.runtime.end());
    postprocess.insert(postprocess.end(), other.postprocess.begin(),
                       other.postprocess.end());
    end_to_end.insert(end_to_end.end(), other.end_to_end.begin(),
                      other.end_to_end.end());
  }
};

struct BenchmarkRound {
  StageSamples samples;
  double wall_ms = 0.0;
  size_t completed_frames = 0;
};

// Identity and methodology fields embedded in the benchmark JSON.
struct BenchmarkMeta {
  std::string model_path;
  std::string image_path;
  std::string implementation;
  std::string output_kind = "embedding";
  std::string timing_scope = "in_memory_bgr_to_embedding";
  std::string cpu_thread_policy = "all_online";
  int pipeline_streams = 1;
  int online_cpu_threads = 0;
  int opencv_threads = 0;
  std::string runtime_source_sha256;
  std::string executable_sha256;
  int warmup_frames_per_round = 20;
  int runs_per_round = 200;
  int rounds = 3;
};

// A per-stream callback executes one complete in-memory frame pipeline and
// reports a task result count for determinism checks. The callback and its
// model/tensors must be private to that stream.
typedef std::function<bool(StageTiming *, size_t *, std::string *)>
    BenchmarkPipeline;

// `expected_outputs` may be `kAnyOutputCount` to disable result-count
// stability checking in run_benchmark_round below.
static const size_t kAnyOutputCount = std::numeric_limits<size_t>::max();

struct Statistics {
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double min = 0.0;
  double max = 0.0;
};

inline double percentile(const std::vector<double> &values, double fraction) {
  if (values.empty())
    return 0.0;
  std::vector<double> sorted(values);
  std::sort(sorted.begin(), sorted.end());
  // Interpolate between adjacent samples for fractional percentile ranks.
  const double position = (sorted.size() - 1) * fraction;
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  if (lower == upper)
    return sorted[lower];
  const double weight = position - lower;
  return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
}

inline Statistics summarize(const std::vector<double> &values) {
  Statistics result;
  if (values.empty())
    return result;
  result.mean =
      std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  result.p50 = percentile(values, 0.50);
  result.p95 = percentile(values, 0.95);
  result.min = *std::min_element(values.begin(), values.end());
  result.max = *std::max_element(values.begin(), values.end());
  return result;
}

namespace benchmark_detail {

inline std::string json_escape(const std::string &value) {
  std::string result;
  for (size_t i = 0; i < value.size(); ++i) {
    const char ch = value[i];
    if (ch == '\\' || ch == '"')
      result.push_back('\\');
    if (static_cast<unsigned char>(ch) < 32) {
      const char *hex = "0123456789abcdef";
      result += "\\u00";
      result += hex[ch >> 4];
      result += hex[ch & 15];
    } else {
      result.push_back(ch);
    }
  }
  return result;
}

inline void write_metric(std::ostream *stream, const std::string &name,
                         const std::vector<double> &values, bool comma) {
  const Statistics stats = summarize(values);
  *stream << "    \"" << name << "\": {\"mean\": " << stats.mean
          << ", \"p50\": " << stats.p50 << ", \"p95\": " << stats.p95
          << ", \"min\": " << stats.min << ", \"max\": " << stats.max << "}"
          << (comma ? "," : "") << "\n";
}

} // namespace benchmark_detail

inline bool
write_benchmark_json(const std::string &path, const BenchmarkMeta &meta,
                     const StageSamples &samples, size_t outputs_per_frame,
                     size_t completed_frames, double aggregate_wall_ms) {
  std::ofstream file;
  if (!path.empty())
    file.open(path);
  std::ostream &stream = path.empty() ? std::cout : file;
  if (!stream) {
    std::cerr << "[ERROR] Cannot write benchmark JSON: " << path << std::endl;
    return false;
  }
  // Retain sub-millisecond timings when serializing the aggregate report.
  stream << std::fixed << std::setprecision(17);
  stream << "{\n"
         << "  \"model_sha256\": \"" << rdk::sha256_file(meta.model_path) << "\",\n"
         << "  \"schema_version\": 1,\n"
         << "  \"model\": \"" << benchmark_detail::json_escape(meta.model_path)
         << "\",\n"
         << "  \"image\": \"" << benchmark_detail::json_escape(meta.image_path)
         << "\",\n"
         << "  \"implementation\": \""
         << benchmark_detail::json_escape(meta.implementation) << "\",\n"
         << "  \"output_kind\": \""
         << benchmark_detail::json_escape(meta.output_kind) << "\",\n"
         << "  \"timing_scope\": \""
         << benchmark_detail::json_escape(meta.timing_scope) << "\",\n"
         << "  \"pipeline_streams\": " << meta.pipeline_streams << ",\n"
         << "  \"runtime_submission_threads\": " << meta.pipeline_streams
         << ",\n"
         << "  \"cpu_thread_policy\": \""
         << benchmark_detail::json_escape(meta.cpu_thread_policy) << "\",\n"
         << "  \"online_cpu_threads\": " << meta.online_cpu_threads << ",\n"
         << "  \"opencv_threads\": " << meta.opencv_threads << ",\n"
         << (meta.runtime_source_sha256.empty()
                 ? ""
                 : "  \"runtime_source_sha256\": \"" +
                       benchmark_detail::json_escape(
                           meta.runtime_source_sha256) +
                       "\",\n")
         << (meta.executable_sha256.empty()
                 ? ""
                 : "  \"executable_sha256\": \"" +
                       benchmark_detail::json_escape(meta.executable_sha256) +
                       "\",\n")
         << "  \"resize_type\": 0,\n  \"warmup_frames_per_round\": "
         << meta.warmup_frames_per_round << ",\n"
         << "  \"runs_per_round\": " << meta.runs_per_round << ",\n"
         << "  \"frames_per_stream_per_round\": " << meta.runs_per_round
         << ",\n"
         << "  \"rounds\": " << meta.rounds << ",\n"
         << "  \"timed_frames\": " << completed_frames << ",\n"
         << "  \"aggregate_wall_ms\": " << aggregate_wall_ms << ",\n"
         << "  \"outputs_per_frame\": " << outputs_per_frame << ",\n"
         << "  \"metrics_ms\": {\n";
  benchmark_detail::write_metric(&stream, "preprocess", samples.preprocess,
                                 true);
  benchmark_detail::write_metric(&stream, "runtime", samples.runtime, true);
  benchmark_detail::write_metric(&stream, "postprocess", samples.postprocess,
                                 true);
  benchmark_detail::write_metric(&stream, "end_to_end", samples.end_to_end,
                                 false);
  stream << "  },\n"
         << "  \"throughput_fps\": "
         << (aggregate_wall_ms > 0.0
                 ? completed_frames * 1000.0 / aggregate_wall_ms
                 : 0.0)
         << "\n}\n";
  return bool(stream.flush());
}

// Run one synchronized round over independent task pipelines.
// `frames_per_stream` is the number of frames each pipeline processes;
// throughput uses all completed frames divided by the common wall time.
// All workers pass a start gate so the wall clock covers the full round.
inline bool run_benchmark_round(const std::vector<BenchmarkPipeline> &pipelines,
                                int frames_per_stream, size_t expected_outputs,
                                bool collect_timing, BenchmarkRound *result,
                                std::string *error) {
  if (pipelines.empty() || frames_per_stream < 0 ||
      (collect_timing && result == nullptr)) {
    if (error)
      *error = "invalid benchmark round arguments";
    return false;
  }

  std::vector<StageSamples> stream_samples(pipelines.size());
  std::vector<std::thread> workers;
  workers.reserve(pipelines.size());
  std::atomic<bool> failed(false);
  std::mutex gate_mutex;
  std::mutex error_mutex;
  std::condition_variable ready_condition;
  std::condition_variable start_condition;
  size_t ready_workers = 0;
  bool start = false;
  std::string error_message;

  // Stop all streams on the first failure and keep its diagnostic.
  const auto fail = [&](const std::string &message) {
    if (!failed.exchange(true)) {
      std::lock_guard<std::mutex> lock(error_mutex);
      error_message = message;
    }
  };

  for (size_t stream = 0; stream < pipelines.size(); ++stream) {
    workers.push_back(std::thread([&, stream]() {
      {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ++ready_workers;
        ready_condition.notify_one();
        start_condition.wait(lock, [&]() { return start; });
      }
      try {
        for (int frame = 0; frame < frames_per_stream && !failed.load();
             ++frame) {
          StageTiming timing;
          size_t output_count = 0;
          std::string pipeline_error;
          if (!pipelines[stream](&timing, &output_count, &pipeline_error)) {
            fail(pipeline_error.empty()
                     ? "pipeline stream " + std::to_string(stream) + " failed"
                     : "pipeline stream " + std::to_string(stream) + ": " +
                           pipeline_error);
            break;
          }
          if (expected_outputs != kAnyOutputCount &&
              output_count != expected_outputs) {
            fail("pipeline stream " + std::to_string(stream) +
                 " output count changed: expected " +
                 std::to_string(expected_outputs) + ", got " +
                 std::to_string(output_count));
            break;
          }
          if (collect_timing)
            stream_samples[stream].add(timing);
        }
      } catch (const std::exception &exception) {
        fail("pipeline stream " + std::to_string(stream) +
             " raised: " + exception.what());
      } catch (...) {
        fail("pipeline stream " + std::to_string(stream) +
             " raised an unknown exception");
      }
    }));
  }

  typedef std::chrono::steady_clock Clock;
  // Start all streams together so overlapping frames share one wall clock.
  Clock::time_point wall_start;
  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    ready_condition.wait(lock,
                         [&]() { return ready_workers == pipelines.size(); });
    wall_start = Clock::now();
    start = true;
  }
  start_condition.notify_all();
  for (size_t i = 0; i < workers.size(); ++i)
    workers[i].join();
  const Clock::time_point wall_end = Clock::now();

  if (failed.load()) {
    std::lock_guard<std::mutex> lock(error_mutex);
    if (error)
      *error = error_message;
    return false;
  }
  if (collect_timing) {
    result->wall_ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
            wall_end - wall_start)
            .count();
    result->samples = StageSamples();
    for (size_t stream = 0; stream < stream_samples.size(); ++stream) {
      result->samples.append(stream_samples[stream]);
    }
    result->completed_frames = result->samples.end_to_end.size();
  }
  return true;
}

// Execute all requested warmup/measured rounds, report stage statistics and
// optionally write the catalog-shaped JSON record. `outputs_per_frame` is
// checked for stability and emitted with the task's `output_kind`.
inline bool run_benchmark(const std::vector<BenchmarkPipeline> &pipelines,
                          const BenchmarkOptions &options,
                          size_t outputs_per_frame, BenchmarkMeta meta) {
  if (pipelines.empty() ||
      pipelines.size() != static_cast<size_t>(options.pipeline_streams)) {
    std::cerr << "[ERROR] Benchmark pipeline count does not match options"
              << std::endl;
    return false;
  }
  const auto print = [](const char *label, const std::vector<double> &values) {
    const Statistics stats = summarize(values);
    std::cerr << std::left << std::setw(13) << label << std::right << std::fixed
              << std::setprecision(3) << " mean=" << std::setw(8) << stats.mean
              << " ms  p50=" << std::setw(8) << stats.p50
              << "  p95=" << std::setw(8) << stats.p95
              << "  min=" << std::setw(8) << stats.min
              << "  max=" << std::setw(8) << stats.max << std::endl;
  };
  StageSamples aggregate;
  double aggregate_wall_ms = 0.0;
  size_t completed_frames = 0;
  for (int round = 0; round < options.rounds; ++round) {
    std::string error;
    if (!run_benchmark_round(pipelines, options.warmup_frames,
                             outputs_per_frame, false, nullptr, &error)) {
      std::cerr << "[ERROR] Warmup failed: " << error << std::endl;
      return false;
    }

    // Only the measured round contributes samples and elapsed time.
    BenchmarkRound measured;
    if (!run_benchmark_round(pipelines, options.runs_per_round,
                             outputs_per_frame, true, &measured, &error)) {
      std::cerr << "[ERROR] Benchmark round failed: " << error << std::endl;
      return false;
    }
    aggregate.append(measured.samples);
    aggregate_wall_ms += measured.wall_ms;
    completed_frames += measured.completed_frames;

    std::cerr << "\n[ROUND " << round + 1 << "/" << options.rounds << "]"
              << std::endl;
    print("preprocess", measured.samples.preprocess);
    print("runtime", measured.samples.runtime);
    print("postprocess", measured.samples.postprocess);
    print("end_to_end", measured.samples.end_to_end);
    std::cerr << "wall_time     " << std::fixed << std::setprecision(3)
              << measured.wall_ms << " ms for " << measured.completed_frames
              << " frames" << std::endl;
    std::cerr << "throughput    " << std::fixed << std::setprecision(3)
              << (measured.wall_ms > 0.0
                      ? measured.completed_frames * 1000.0 / measured.wall_ms
                      : 0.0)
              << " aggregate fps" << std::endl;
  }

  meta.pipeline_streams = options.pipeline_streams;
  meta.warmup_frames_per_round = options.warmup_frames;
  meta.runs_per_round = options.runs_per_round;
  meta.rounds = options.rounds;
  meta.runtime_source_sha256 = options.runtime_source_sha256;
  meta.executable_sha256 = options.executable_sha256;
  std::cerr << "\n[AGGREGATE " << aggregate.end_to_end.size() << " frames]"
            << std::endl;
  print("preprocess", aggregate.preprocess);
  print("runtime", aggregate.runtime);
  print("postprocess", aggregate.postprocess);
  print("end_to_end", aggregate.end_to_end);
  std::cerr << "wall_time     " << std::fixed << std::setprecision(3)
            << aggregate_wall_ms << " ms for " << completed_frames << " frames"
            << std::endl;
  std::cerr << "throughput    " << std::fixed << std::setprecision(3)
            << (aggregate_wall_ms > 0.0
                    ? completed_frames * 1000.0 / aggregate_wall_ms
                    : 0.0)
            << " aggregate fps" << std::endl;

  if (!write_benchmark_json(options.json_path, meta, aggregate,
                            outputs_per_frame, completed_frames,
                            aggregate_wall_ms)) {
    return false;
  }
  return true;
}

} // namespace

Options parse(int argc, char **argv) {
  Options options;
  auto &benchmark = options.benchmark;
  std::set<std::string> seen;
  bool timing_only = false;

  // Consume each option once. Only the two switches take no value.
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (!seen.insert(key).second)
      throw std::invalid_argument("Duplicate " + key);
    if (key == "--no-save") {
      options.save = false;
      continue;
    }
    if (key == "--benchmark") {
      options.timing = true;
      continue;
    }
    if (++i >= argc || !*argv[i] || std::string(argv[i]).rfind("--", 0) == 0)
      throw std::invalid_argument("Missing value " + key);
    std::string value = argv[i];
    if (key == "--resize-type") {
      options.resize_type_given = true;
      if (value != "0")
        throw std::invalid_argument("--resize-type must be 0");
      options.resize_type = 0;
    } else if (key == "--model-path")
      options.model = value;
    else if (key == "--test-img")
      options.image = value;
    else if (key == "--output")
      options.output = value;
    else if (key == "--opencv-threads" && value == "all")
      benchmark.opencv_threads = 0;
    else if (key == "--runtime-source-sha256" || key == "--executable-sha256") {
      if (value.size() != 64 ||
          value.find_first_not_of("abcdefABCDEF0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid digest for " + key);
      if (key == "--runtime-source-sha256")
        benchmark.runtime_source_sha256 = value;
      else
        benchmark.executable_sha256 = value;
      timing_only = true;
    } else if (key == "--json") {
      benchmark.json_path = value;
      timing_only = true;
    } else {
      // Consume the whole token so values like "1x" never become frame counts.
      int number = 0;
      auto end = value.data() + value.size();
      auto result = std::from_chars(value.data(), end, number);
      if (result.ec != std::errc() || result.ptr != end ||
          number < (key == "--warmup" ? 0 : 1))
        throw std::invalid_argument("Invalid " + key);
      if (key == "--opencv-threads") {
        benchmark.opencv_threads = number;
        continue;
      }
      timing_only = true;
      if (key == "--pipeline-streams" && number <= 2)
        benchmark.pipeline_streams = number;
      else if (key == "--warmup")
        benchmark.warmup_frames = number;
      else if (key == "--runs")
        benchmark.runs_per_round = number;
      else if (key == "--rounds")
        benchmark.rounds = number;
      else
        throw std::invalid_argument("Unsupported " + key);
    }
  }

  // Separate the single-image JSON destination from benchmark-only controls.
  if (!options.resize_type_given)
    options.resize_type = 0;
  if (options.image.empty() || options.model.empty() ||
      (timing_only && !options.timing) ||
      std::filesystem::path(options.output).extension() != ".json" ||
      (options.timing && seen.count("--output")))
    throw std::invalid_argument(
        "Expected model, image and compatible output options");
  return options;
}

namespace detail {

cv::Mat load_image(const Options &options, int online_threads) {
  // Reject existing output paths before opening a model or allocating tensors.
  const auto &benchmark = options.benchmark;
  const auto &destination = options.timing ? benchmark.json_path : options.output;
  if (options.save && !destination.empty() &&
      (std::filesystem::exists(destination) ||
       std::filesystem::is_symlink(destination)))
    throw std::invalid_argument("Output exists");

  // Set the OpenCV thread budget before decoding the shared input frame.
  cv::setNumThreads(benchmark.opencv_threads ? benchmark.opencv_threads
                                            : online_threads);
  auto image = cv::imread(options.image);
  if (image.empty())
    throw std::invalid_argument("Unreadable image");
  return image;
}

void write_embedding(const Options &options,
                     const std::vector<double> &embedding) {
  // Use the same round-trip precision for stdout and the optional JSON file.
  auto write = [&](std::ostream &stream) {
    stream << std::setprecision(17) << "[";
    for (size_t i = 0; i < embedding.size(); ++i)
      stream << (i ? "," : "") << embedding[i];
    stream << "]" << std::endl;
    if (!stream)
      throw std::runtime_error("Embedding write failed");
  };
  write(std::cout);
  if (options.save) {
    std::ofstream file(options.output);
    write(file);
  }
}

} // namespace detail

int execute(const Options &options) {
  const int online_threads = std::max(1u, std::thread::hardware_concurrency());
  const auto image = detail::load_image(options, online_threads);
  // Direct callers of execute() can also request a single embedding.
  if (!options.timing) {
    Yolo26ReID model(options.model);
    detail::write_embedding(options, model.predict(image));
    return 0;
  }

  auto benchmark = options.benchmark;
  if (!options.save)
    benchmark.json_path.clear();

  BenchmarkMeta meta;
  meta.model_path = options.model;
  meta.image_path = options.image;
  meta.implementation = "native_cpp_yolo26_reid";
  meta.online_cpu_threads = online_threads;
  if (benchmark.opencv_threads)
    meta.cpu_thread_policy = "fixed";
  meta.opencv_threads = cv::getNumThreads();

  // Share the decoded pixels, but keep the SDK session and tensors per stream.
  std::vector<BenchmarkPipeline> streams;
  for (int i = 0; i < benchmark.pipeline_streams; i++) {
    auto model = std::make_shared<Yolo26ReID>(options.model);
    streams.emplace_back(
        [model, &image](StageTiming *timing, size_t *count, std::string *) {
          using Clock = std::chrono::steady_clock;
          using Ms = std::chrono::duration<double, std::milli>;

          // Measure the same three stages as predict, excluding image decoding.
          auto start = Clock::now();
          auto input = model->preprocess(image);
          auto preprocessed = Clock::now();
          auto raw = model->infer(input);
          auto inferred = Clock::now();
          auto embedding = model->postprocess(raw);
          auto end = Clock::now();
          *timing = {Ms(preprocessed - start).count(),
                     Ms(inferred - preprocessed).count(),
                     Ms(end - inferred).count(), Ms(end - start).count()};
          *count = embedding.size();
          return true;
        });
  }
  return run_benchmark(streams, benchmark, 512, meta) ? 0 : 2;
}
} // namespace yolo
