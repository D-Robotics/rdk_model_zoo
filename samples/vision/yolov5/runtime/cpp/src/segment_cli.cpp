// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
// Segmentation-specific result reporting and benchmark orchestration.
#include "cli.hpp"
#include "segment.hpp"
#include "benchmark.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace yolov5 {

int benchmark_segment(const RuntimeOptions& options, const Yolov5::Input& input,
                      YoloV5Segment& model, size_t expected_count) {
  cv::setNumThreads(options.opencv_threads == 0 ? cv::getNumberOfCPUs() : options.opencv_threads);
  std::unique_ptr<YoloV5Segment> second;
  std::vector<YoloV5Segment*> models{&model};
  // Each concurrent stream needs independent SDK buffers and a model handle.
  if (options.pipeline_streams == 2) {
    second = std::make_unique<YoloV5Segment>(YoloV5Segment::Config{
        options.target, options.model_path, options.score_threshold,
        options.nms_threshold, options.max_det});
    models.push_back(second.get());
  }
  std::vector<benchmark::BenchmarkPipeline> pipelines;
  for (auto* stream : models) {
    pipelines.push_back([stream, &input](benchmark::StageTiming* timing, size_t* count, std::string* error) {
      try {
        // Keep image loading and rendering outside the per-frame timings.
        const auto start = std::chrono::steady_clock::now();
        auto prepared = stream->preprocess(input);
        const auto after_pre = std::chrono::steady_clock::now();
        auto raw = stream->infer(prepared);
        const auto after_infer = std::chrono::steady_clock::now();
        auto result = stream->postprocess(raw);
        const auto end = std::chrono::steady_clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        *timing = {Ms(after_pre-start).count(), Ms(after_infer-after_pre).count(),
                   Ms(end-after_infer).count(), Ms(end-start).count()};
        *count = result.size();
        return true;
      } catch (const std::exception& e) {
        *error = e.what();
        return false;
      }
    });
  }
  benchmark::BenchmarkOptions bench;
  bench.warmup_frames = options.warmup;
  bench.runs_per_round = options.runs;
  bench.rounds = options.rounds;
  bench.pipeline_streams = options.pipeline_streams;
  bench.resize_type = 1;
  bench.max_det = options.max_det;
  bench.score_threshold = options.score_threshold;
  bench.nms_threshold = options.nms_threshold;
  bench.executable_sha256 = sha256_file(current_binary_path(options.argv.empty() ? "" : options.argv.front()));
  bench.json_path = options.json_path;
  benchmark::BenchmarkMeta meta;
  meta.model_path = options.model_path;
  meta.image_path = options.image_path;
  meta.implementation = "yolov5_v7_segment_cpp";
  meta.output_kind = "instance_masks";
  meta.timing_scope = "in_memory_bgr_to_instance_masks";
  meta.cpu_thread_policy = options.opencv_threads == 0 ? "all_online" : "fixed";
  meta.online_cpu_threads = cv::getNumberOfCPUs();
  meta.opencv_threads = cv::getNumThreads();
  return benchmark::run_benchmark(pipelines, bench, expected_count, meta) ? 0 : 2;
}

int report_segment(const RuntimeOptions& options, const YoloV5Segment::Result& result,
                   SourceImage& source) {
  if (!options.save_result) return 0;
  if (!options.dump_dir.empty()) {
    const std::filesystem::path dir(options.dump_dir);
    std::filesystem::create_directories(dir);
    std::ofstream manifest(dir / "instances.json");
    if (!manifest) throw std::runtime_error("Cannot open segmentation result manifest");
    manifest << std::setprecision(9)
             << "{\"image_width\":" << source.cols() << ",\"image_height\":" << source.rows()
             << ",\"instances\":[";
    for (size_t i=0; i<result.size(); ++i) {
      const auto& b=result[i].box;
      std::string file="mask_"+std::to_string(i)+".png";
      if (!cv::imwrite((dir/file).string(), result[i].mask))
        throw std::runtime_error("Cannot write ROI mask");
      if (i) manifest << ',';
      manifest << "{\"xyxy\":[" << b.x1 << ',' << b.y1 << ',' << b.x2 << ',' << b.y2
               << "],\"score\":" << b.score << ",\"class_id\":" << b.class_id
               << ",\"mask\":\"" << file << "\"}";
    }
    manifest << "]}\n";
    if (!manifest) throw std::runtime_error("Cannot write segmentation result manifest");
  }
  // A mask is relative to the truncated box origin, not the full image.
  cv::Mat canvas = source.canvas();
  const auto labels = load_labels(options.label_path);
  for (const auto& instance : result) {
    const auto& b = instance.box;
    cv::Rect rect(int(b.x1), int(b.y1), instance.mask.cols, instance.mask.rows);
    cv::Mat roi = canvas(rect);
    cv::Mat color(roi.size(), roi.type(), cv::Scalar(0, 180, 70));
    cv::Mat blended;
    cv::addWeighted(roi, .55, color, .45, 0, blended);
    blended.copyTo(roi, instance.mask);
    cv::rectangle(canvas, rect, cv::Scalar(0, 180, 70), 2);
    const std::string label = b.class_id < int(labels.size()) ? labels[b.class_id] : std::to_string(b.class_id);
    cv::putText(canvas, label, rect.tl(),
                cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(0, 180, 70), 1);
  }
  if (!cv::imwrite(options.output_path, canvas))
    throw std::runtime_error("Cannot write segmentation result");
  return 0;
}

}  // namespace yolov5
