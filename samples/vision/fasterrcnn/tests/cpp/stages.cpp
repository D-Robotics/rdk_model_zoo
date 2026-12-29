// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
// Exercise CPU decoding and person association without constructing an SDK session.
#include "detect.hpp"

#include <stdexcept>

int main() {
  using fasterrcnn::FasterRCNN;
  const auto context = fasterrcnn::letterbox_geometry(320, 640);
  FasterRCNN::RawOutputs raw;
  if (FasterRCNN::postprocess(raw, context).size() != 0) return 1;

  // Identical person proposals collapse to one box, then scale by two.
  raw.proposals = {10, 20, 30, 40, 10, 20, 30, 40};
  raw.class_logits.resize(2 * fasterrcnn::kNumClasses);
  raw.class_logits[1] = raw.class_logits[fasterrcnn::kNumClasses + 1] = 20;
  raw.box_regression.resize(raw.class_logits.size() * 4);
  const auto result = FasterRCNN::postprocess(raw, context);
  if (result.size() != 1 || result.labels[0] != 1 ||
      result.boxes != std::vector<float>{20, 40, 60, 80}) return 2;
  raw.box_regression.pop_back();
  try {
    FasterRCNN::postprocess(raw, context);
    return 3;
  } catch (const std::invalid_argument&) {
    // An incomplete row must fail before pointer-based decoding.
  }

  bytetrack::ByteTracker tracker;
  const bytetrack::Detection person{20, 40, 60, 80, 0.9F};
  const auto first = tracker.update({person}, 320, 640);
  if (first.size() != 1 || !tracker.update({}, 320, 640).empty()) return 4;
  const auto recovered = tracker.update({person}, 320, 640);
  if (recovered.size() != 1 || recovered[0].track_id != first[0].track_id) return 5;
  tracker.reset();
  const auto next = tracker.update({person}, 320, 640);
  if (next.size() != 1 || next[0].track_id <= first[0].track_id) return 6;
  // An expired ID gets one grace frame and leaves no stale track object.
  bytetrack::TrackingConfig config;
  config.track_buffer = 1;
  bytetrack::ByteTracker short_stream(config);
  const auto initial = short_stream.update({person}, 320, 640);
  short_stream.update({}, 320, 640);
  short_stream.update({}, 320, 640);
  const auto grace = short_stream.update({person}, 320, 640);
  if (initial.size() != 1 || grace.size() != 1 || grace[0].track_id != initial[0].track_id)
    return 7;
  short_stream.update({}, 320, 640);
  if (short_stream.persistent_track_count() != 0) return 8;
  return 0;
}
