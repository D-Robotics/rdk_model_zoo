// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "benchmark.hpp"
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace bench = yoloe::benchmark;

int main() {
  yoloe::CliOptions cli;
  cli.output = ".";
  cli.config.score_threshold = .375f;
  bool failed = false;
  try {
    bench::configure_benchmark(cli, "");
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
    cli.streams = e26 ? 2 : 1;
    auto opts = bench::configure_benchmark(cli, std::string(64, 'a'));
    opts.rounds = opts.runs_per_round = 1;
    opts.warmup_frames = 0;
    bench::BenchmarkPipeline pipeline = [](bench::StageTiming *t, size_t *n, std::string *) {
      *t = {};
      *n = 0;
      return true;
    };
    std::vector<bench::BenchmarkPipeline> streams(cli.streams, pipeline);
    if (!bench::run_benchmark(streams, opts, 0))
      throw std::runtime_error("Benchmark failed");
    std::ifstream input(opts.json_path);
    std::string json((std::istreambuf_iterator<char>(input)), {});
    std::remove(opts.json_path.c_str());
    auto has = [&](std::string key) { return json.find(key) != std::string::npos; };
    if (!has(e26 ? "\"timed_frames\": 2" : "\"timed_frames\": 1") ||
        !has("\"score_threshold\": 0.375") ||
        !has(e26 ? "\"max_det\": 17" : "\"max_det\": 300") ||
        !has(e26 ? "\"resize_type\": 1" : "\"resize_type\": 0") ||
        (e26 ? has("nms_threshold") : !has("\"nms_threshold\": 0.625")))
      throw std::runtime_error(json);
  }
}
