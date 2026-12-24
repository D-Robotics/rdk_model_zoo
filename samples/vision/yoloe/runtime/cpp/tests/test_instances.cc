// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <cstdio>
#include <fstream>
#include <stdexcept>

int main() {
  yoloe::CliOptions cli;
  cli.output = ".";
  cli.config.score_threshold = .375f;
  yolo::BenchmarkOptions opts;
  yolo::BenchmarkMeta meta;
  bool failed = false;
  try {
    yoloe::configure_benchmark(cli, "", opts, meta);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  if (!failed) throw std::runtime_error("Accepted empty executable digest");
  for (bool e26 : {false, true}) {
    cli.config.protocol = e26 ? yoloe::Protocol::E26 : yoloe::Protocol::E11;
    cli.config.resize_type = e26 ? 1 : 0;
    cli.config.max_det = e26 ? 17 : 300;
    if (!e26) cli.config.nms_threshold = .625f;
    else cli.config.nms_threshold.reset();
    yoloe::configure_benchmark(cli, std::string(64, 'a'), opts, meta);
    opts.pipeline_streams = opts.rounds = opts.runs_per_round = 1;
    opts.warmup_frames = 0;
    yolo::BenchmarkPipeline pipeline = [](yolo::StageTiming *t, size_t *n, std::string *) {
      *t = {};
      *n = 0;
      return true;
    };
    if (!yolo::run_benchmark({pipeline}, opts, 0, meta))
      throw std::runtime_error("Benchmark failed");
    std::ifstream input(opts.json_path);
    std::string json((std::istreambuf_iterator<char>(input)), {});
    std::remove(opts.json_path.c_str());
    auto has = [&](std::string key) { return json.find(key) != std::string::npos; };
    if (!has("\"score_threshold\": 0.375") ||
        !has(e26 ? "\"max_det\": 17" : "\"max_det\": 300") ||
        !has(e26 ? "\"resize_type\": 1" : "\"resize_type\": 0") ||
        (e26 ? has("nms_threshold") : !has("\"nms_threshold\": 0.625")))
      throw std::runtime_error(json);
  }
}
