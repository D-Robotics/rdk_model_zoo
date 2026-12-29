# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Person tracking around the Faster R-CNN detector.

Filter the detector's original COCO IDs and pass only person boxes to the
local CPU ByteTrack implementation. Each task owns one ordered stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from samples.vision.fasterrcnn.runtime.python.detect import (
    PERSON_LABEL,
    FasterRCNNTask,
)


@dataclass(frozen=True)
class TrackingConfig:
    """ByteTrack association settings.

    Attributes:
        track_thresh: Confidence separating strong and weak detections.
        track_buffer: Lost-track lifetime at 30 frames per second.
        match_thresh: Assignment cost limit for strong detections.
        frame_rate: Frames per second used to scale the buffer.
        mot20: Disable confidence fusion for association.
    """
    track_thresh: float = 0.3
    track_buffer: int = 30
    match_thresh: float = 0.8
    frame_rate: int = 30
    mot20: bool = False


@dataclass(frozen=True)
class Track:
    """Snapshot of one confirmed person.

    Attributes:
        track_id: Monotonic identity within the process.
        tlbr: Original-pixel xyxy coordinates.
        score: Latest matched detection confidence.
        frame_id: One-based frame number since reset.
    """
    track_id: int
    tlbr: tuple[float, float, float, float]
    score: float
    frame_id: int

    @property
    def tlwh(self) -> tuple[float, float, float, float]:
        """Return left, top, width and height in source pixels."""
        x1, y1, x2, y2 = self.tlbr
        return x1, y1, x2 - x1, y2 - y1


def _create_tracker(config: TrackingConfig) -> Any:
    # Keep LAP, SciPy and cython_bbox optional for image-only inference.
    from ._tracker import ByteTracker

    return ByteTracker(config)


class PersonTrackerTask:
    """One ordered frame stream: detect, keep label-1 rows, update tracker.

    Preprocessing and inference leave stream history untouched. Decoding
    advances the tracker once per frame, including empty frames. Use one
    instance per stream and call it serially.
    """

    def __init__(self, detector: FasterRCNNTask, *, config: TrackingConfig | None = None,
                 tracker_factory=None):
        """Start an empty stream.

        Args:
            detector: Loaded Faster R-CNN detector for sequential use.
            config: Optional thresholds and frame rate.
            tracker_factory: Optional constructor accepting TrackingConfig.

        Raises:
            ImportError: A dependency of the CPU tracker is unavailable.
        """
        self.detector = detector
        self.config = config or TrackingConfig()
        self._tracker_factory = tracker_factory or _create_tracker
        self.tracker = self._tracker_factory(self.config)
        self.last_tracker_us: float = 0.0

    @property
    def frame_index(self) -> int:
        """Return the number of frames processed since the latest reset."""
        return int(self.tracker.frame_id)

    def reset(self) -> None:
        """Discard stream history; detector, parameters and id monotonicity stay."""
        self.tracker = self._tracker_factory(self.config)

    def preprocess(self, image):
        """Prepare the next video frame without changing track history.

        Args:
            image: Nonempty uint8 HWC BGR frame (H, W, 3).

        Returns:
            PreparedInput with 320×320 uint8 NV12 tensors and geometry.

        Raises:
            ValueError: The detector cannot resize or encode this frame.
        """
        return self.detector.preprocess(image)

    def infer(self, prepared):
        """Execute the two detector graphs and intervening CPU stages.

        Args:
            prepared: PreparedInput for one video frame.

        Returns:
            RawOutputs with float32 canvas boxes (N, 4), logits (N, 91)
            and regression deltas (N, 364).

        Raises:
            ValueError: Detector tensors are invalid.
            RuntimeError: A board session failed.
        """
        return self.detector.infer(prepared)

    def postprocess(self, outputs, context):
        """Decode person boxes and advance CPU association once.

        Args:
            outputs: RawOutputs for this frame.
            context: Corresponding letterbox geometry.

        Returns:
            Tuple of confirmed Track snapshots with source-pixel xyxy boxes.

        Raises:
            ValueError: Detector outputs are malformed.
            RuntimeError: Association failed and the stream needs a reset.
        """
        import numpy as np

        result = self.detector.postprocess(outputs, context)
        # Clipping to the original image can collapse boxes in the padding.
        person = (result.labels == PERSON_LABEL) & \
                 (result.boxes[:, 2] > result.boxes[:, 0]) & \
                 (result.boxes[:, 3] > result.boxes[:, 1])
        if np.any(person):
            values = np.column_stack((result.boxes[person], result.scores[person])).copy()
        else:
            values = np.empty((0, 5), dtype=np.float32)
        # Both shapes match because the detector already undid letterboxing.
        shape = context.original_size
        import time

        started = time.perf_counter()
        try:
            tracks = self.tracker.update(values, shape, shape)
        except Exception as exc:
            raise RuntimeError(
                f"tracker update failed; reset the stream before reuse: {exc}") from exc
        finally:
            self.last_tracker_us = (time.perf_counter() - started) * 1e6
        return tuple(Track(int(t.track_id), tuple(float(v) for v in t.tlbr),
                           float(t.score), self.frame_index) for t in tracks)

    def predict(self, image):
        """Track people in the next ordered frame.

        Args:
            image: Nonempty uint8 BGR frame (H, W, 3).

        Returns:
            Tuple of Track snapshots in original-image pixels.

        Raises:
            ValueError: Image or detector tensors are invalid.
            RuntimeError: Inference or association failed.
        """
        prepared = self.preprocess(image)
        raw = self.infer(prepared)
        return self.postprocess(raw, prepared.context)


__all__ = ["PersonTrackerTask", "Track", "TrackingConfig"]
