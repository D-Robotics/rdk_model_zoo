// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
/// CPU ByteTrack for person detections in original image pixels.
/// Each stream owns an independent ID counter that survives reset().
/// Python uses a process-wide counter, so compare IDs within one stream.
#ifndef FASTERRCNN_RUNTIME_CPP_TRACKING_HPP_
#define FASTERRCNN_RUNTIME_CPP_TRACKING_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bytetrack {

/// Source tracking defaults; frame_rate scales track_buffer/30. Thresholds
/// are double like the Python dataclass: the score *grouping* comparisons
/// deliberately round through float32 (numpy compares a float32 array to a
/// python float in float32), while the assignment cost limit and det_thresh
/// arithmetic stay double.
struct TrackingConfig {
  double track_thresh = .3;
  int track_buffer = 30;
  double match_thresh = .8;
  int frame_rate = 30;
  bool mot20 = false;
};

/// One person detection in original image pixels, XYXY + score. Coordinates
/// stay float like detector outputs: the Python baseline keeps the tlbr->tlwh
/// width/height subtraction in float32 before the Kalman filter converts to
/// double, and this port preserves that boundary.
struct Detection {
  float x1 = 0.f, y1 = 0.f, x2 = 0.f, y2 = 0.f;
  float score = 0.f;
};

/// Owned snapshot of one output track: ID, XYXY double in original pixels,
/// score and frame index. Values are copies; later frames never mutate them.
struct Track {
  int track_id = 0;
  double tlbr[4] = {0., 0., 0., 0.};
  double score = 0.;
  int frame_id = 0;
};

/// Thrown for invalid stream inputs (NaN coordinates/scores, negative boxes).
class TrackingInputError : public std::invalid_argument {
 public:
  explicit TrackingInputError(const std::string& what) : std::invalid_argument(what) {}
};

/// Invalid configuration (out-of-range thresholds/buffer/frame rate).
class TrackingConfigError : public std::invalid_argument {
 public:
  explicit TrackingConfigError(const std::string& what) : std::invalid_argument(what) {}
};

/// The CPU BYTETracker. One ordered frame stream per instance; include empty
/// frames as empty vectors, exactly like the Python update path. The
/// constructor throws TrackingConfigError on invalid config. threads caps the
/// internal per-track Kalman / IoU parallelism (>=1, clamped to hardware);
/// results are identical for any thread count because parallel sections write
/// disjoint outputs and association stays sequential.
class ByteTracker {
 public:
  /// Validate config and build the tracker (buffer = frame_rate/30*buffer).
  explicit ByteTracker(const TrackingConfig& config = TrackingConfig{},
                       unsigned threads = 1);

  ByteTracker(const ByteTracker&) = delete;
  ByteTracker& operator=(const ByteTracker&) = delete;

  /// Advance one frame: `detections` are person boxes in original pixels
  /// (XYXY + score); img_h/img_w describe the source image the boxes live
  /// in (the Python baseline is fed the same shape twice, i.e. scale == 1).
  /// Throws TrackingInputError for non-positive image sizes, NaN
  /// coordinates/scores or zero/negative-area boxes (the Python person
  /// filter rejects zero/negative area before the tracker sees them).
  std::vector<Track> update(const std::vector<Detection>& detections, int img_h, int img_w);

  /// Current 1-based frame index (number of update calls).
  int frame_id() const;

  /// Number of active and lost tracklets held between frames.
  std::size_t persistent_track_count() const;

  /// Parallel-region accounting since construction (not cleared by reset()).
  /// Small chunks run inline even if multiple worker slots are available.
  struct ParallelUsage {
    std::size_t engaged = 0;          ///< regions executed on worker threads
    std::size_t inline_fallback = 0;  ///< regions below the chunk thresholds
    unsigned slots = 0;               ///< pool slots (0 = no pool, threads=1)
  };
  ParallelUsage parallel_usage() const;

  /// Discard stream history but keep the instance ID counter monotonic
  /// (no ID reuse across resets within one stream owner).
  void reset();

  ~ByteTracker();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;  // STrack/Kalman internals stay out of the header
};

}  // namespace bytetrack

#endif  // FASTERRCNN_RUNTIME_CPP_TRACKING_HPP_
