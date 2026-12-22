// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "pose.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
using Times = std::array<double, 4>;
constexpr int warmup = 20;
constexpr int frames = 500;

struct Stream {
  pose::RTMPose model;
  std::vector<Times> times;
  Clock::time_point finish;
  Stream(const char *path, const char *variant)
      : model(path, BOARD, variant), times(frames) {}
};

double ms(Clock::duration d) {
  return std::chrono::duration<double, std::milli>(d).count();
}

Times run(pose::RTMPose &model, const cv::Mat &image, const pose::Box &box,
          const pose::Result &reference) {
  auto start = Clock::now();
  auto input = model.preprocess(image, box);
  auto ready = Clock::now();
  auto outputs = model.infer(input);
  auto done = Clock::now();
  auto result = model.postprocess(outputs, input.context);
  auto end = Clock::now();
  if (result != reference)
    throw std::runtime_error("Result differs from single-stream prediction");
  return {ms(ready - start), ms(done - ready), ms(end - done), ms(end - start)};
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 9 || (std::string(argv[4]) != "1" && std::string(argv[4]) != "2"))
    throw std::invalid_argument(
        "Usage: rtmpose_bench MODEL VARIANT IMAGE STREAMS X1 Y1 X2 Y2");
  int count = std::stoi(argv[4]);
  cv::setNumThreads(std::max(1u, std::thread::hardware_concurrency()));
  const cv::Mat image = cv::imread(argv[3]);
  if (image.empty())
    throw std::invalid_argument("Cannot read image");
  const pose::Box box{std::stod(argv[5]), std::stod(argv[6]),
                      std::stod(argv[7]), std::stod(argv[8])};
  std::vector<std::unique_ptr<Stream>> streams;
  for (int i = 0; i < count; ++i)
    streams.push_back(std::make_unique<Stream>(argv[1], argv[2]));
  const auto reference = streams.front()->model.predict(image, box);
  if (reference.empty())
    throw std::runtime_error("Empty result");
  for (auto &stream : streams)
    for (int i = 0; i < warmup; ++i)
      run(stream->model, image, box, reference);

  std::vector<std::future<void>> workers;
  std::promise<void> gate;
  auto signal = gate.get_future().share();
  std::vector<std::promise<void>> ready(count);
  for (int i = 0; i < count; ++i) {
    workers.push_back(std::async(std::launch::async, [&, i] {
      auto &s = *streams[i];
      ready[i].set_value();
      signal.get();
      for (auto &row : s.times)
        row = run(s.model, image, box, reference);
      s.finish = Clock::now();
    }));
  }
  for (auto &p : ready)
    p.get_future().get();
  auto start = Clock::now();
  gate.set_value();
  auto end = start;
  for (int i = 0; i < count; ++i) {
    workers[i].get();
    end = std::max(end, streams[i]->finish);
  }
  std::cout << std::setprecision(12) << "BENCH " << count << " " << frames
            << " " << warmup << " " << cv::getNumThreads() << " "
            << ms(end - start) << "\n";
  for (int i = 0; i < count; ++i)
    for (const auto &row : streams[i]->times)
      std::cout << "FRAME " << i << " " << row[0] << " " << row[1] << " "
                << row[2] << " " << row[3] << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
