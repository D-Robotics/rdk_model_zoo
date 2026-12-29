# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Stateful person tracking around the local YOLOv5 detector.

The detector publications differ by target — X5 packed-NV12 640x640 .bin
(raw F32 heads) and S split-NV12 672x672 .hbm (legacy dequantized heads or
explicitly selected rebuilt raw-F32 heads) — but the
tracking stage is target-independent CPU code fed with original-pixel
person detections.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrackingConfig:
    """Source tracking defaults; frame_rate scales track_buffer/30.

    Thresholds are finite [0,1], buffer is a nonnegative integer, and frame_rate
    is a positive integer. mot20 preserves the source optional matching mode.
    """

    track_thresh: float = 0.3
    track_buffer: int = 60
    match_thresh: float = 0.8
    frame_rate: int = 30
    mot20: bool = False

    def __post_init__(self):
        for value in (self.track_thresh, self.match_thresh):
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Tracking thresholds must be finite [0,1].')
        if type(self.track_buffer) is not int or self.track_buffer < 0:
            raise ValueError('track_buffer must be a nonnegative integer.')
        if type(self.frame_rate) is not int or self.frame_rate <= 0:
            raise ValueError('frame_rate must be a positive integer.')
        if type(self.mot20) is not bool:
            raise ValueError('mot20 must be bool.')


@dataclass(frozen=True)
class Track:
    """Owned snapshot: ID, F64 XYXY tuple in original pixels, score and frame index.

    IDs use the source process-global increasing counter. Track objects returned
    by one update do not change when later frames update internal Kalman state.
    """

    track_id: int
    tlbr: tuple[float, float, float, float]
    score: float
    frame_id: int

    @property
    def tlwh(self):
        """Return original-coordinate XYWH as an immutable tuple."""
        x1, y1, x2, y2 = self.tlbr
        return x1, y1, x2 - x1, y2 - y1


def _create_tracker(config):
    # Optional CPU dependencies are imported only when constructing a stream.
    from .tracker_backend.byte_tracker import BYTETracker

    return BYTETracker(config, frame_rate=config.frame_rate)


class ByteTrackTask:
    """One ordered frame stream. Stateless detector stages + one tracking update.

    preprocess and infer do not advance tracking. postprocess decodes,
    keeps only COCO person (class 0), then updates the CPU tracker once, including
    on empty detections. predict composes exactly those three operations.
    The detector stages are the local YOLOv5 task interface
    (``preprocess``/``infer``/``postprocess`` on ``YOLOv5Task``).
    Not thread safe; do not share a task across independent videos. reset clears
    history/frame index but does not reset the process-global ID counter. After
    a backend update exception, reset before reusing the stream.
    """

    def __init__(self, detector, *, config=None, tracker_factory=None):
        """Wrap one detector with tracker state; see the class docstring.

        Args:
            detector: Detector task exposing preprocess/infer/postprocess
                (e.g. ``YOLOv5Task``); constructed for you by ``from_model``.
            config: Optional :class:`TrackingConfig`; source defaults apply.
            tracker_factory: Optional tracker constructor seam (host tests).

        Returns:
            None.
        """
        self.detector = detector
        self.config = config or TrackingConfig()
        self._tracker_factory = tracker_factory or _create_tracker
        self.tracker = self._tracker_factory(self.config)

    @classmethod
    def from_model(
        cls,
        selection,
        *,
        config=None,
        score_thres=0.25,
        nms_thres=0.45,
        tracker_factory=None,
        runtime_factory=None,
    ):
        """Construct the tracker from a resolved detector selection.

        Builds and loads the local YOLOv5 detector for this ByteTrack
        publication — X5 (packed NV12 640, raw F32 heads) or S (split NV12
        672, declared dequant) — then wraps it with tracker state; ``main``
        uses this named constructor instead of creating runners or bindings
        itself. Scheduling differences stay in the detector's runner,
        which speaks the named-model container convention for every target.

        Args:
            selection: Manifest-backed selection from ``cli.resolve_selection``
                (x5 assets reuse the YOLOv5 publication identity).
            config: Optional :class:`TrackingConfig`; source defaults apply.
            score_thres: Detection confidence threshold (source default .25).
                It gates which detections reach the tracker and therefore
                ByteTrack's low-score association pool; keep the source
                default unless comparing against another configuration.
            nms_thres: Detection NMS IoU threshold (source default .45).
            tracker_factory: Optional tracker constructor seam (host tests).
            runtime_factory: Optional SDK-object factory seam (host tests).

        Returns:
            ByteTrackTask: Loaded tracker ready for ordered ``predict`` calls.

        Raises:
            TypeError: The selection is not a detector ModelSelection.
            ValueError: Configuration or local model settings are invalid.
            RuntimeError: Board identity or SDK loading fails.
        """
        from .detection import YOLOv5Task

        detector = YOLOv5Task(
            selection, runtime_factory=runtime_factory, score_thres=score_thres, nms_thres=nms_thres
        )
        return cls(detector, config=config, tracker_factory=tracker_factory)

    @property
    def frame_index(self):
        return int(self.tracker.frame_id)

    def reset(self):
        """Discard stream history, preserve detector/parameters, keep IDs monotonic."""
        self.tracker = self._tracker_factory(self.config)

    def preprocess(self, image):
        """Prepare a frame without advancing the track history.

        Args:
            image: Nonempty uint8 BGR image of shape (H, W, 3).

        Returns:
            PreparedInput with packed X5 or split S uint8 NV12 tensors and
            the geometry needed to restore original pixel coordinates.

        Raises:
            ValueError: Invalid frame dimensions or pixel format.
        """
        return self.detector.preprocess(image)

    def infer(self, tensors):
        """Run the detector without changing tracker state.

        Args:
            tensors: Named NV12 inputs from the prepared frame.

        Returns:
            Three native detection heads keyed by their bound tensor names.

        Raises:
            ValueError: The tensor layout differs from the detector binding.
        """
        return self.detector.infer(tensors)

    def postprocess(self, outputs, context):
        """Decode person detections and advance the tracker once, even on empty frames.

        Args:
            outputs: Native detection heads returned by infer.
            context: Resize geometry from the corresponding frame.

        Returns:
            Tuple of owned Track snapshots with original-pixel XYXY boxes,
            scores, track IDs and frame indices.

        Raises:
            RuntimeError: Tracker update failed and the stream needs a reset.
        """
        import numpy as np

        detections = self.detector.postprocess(outputs, context)
        # Clipping a detection wholly in letterbox padding can leave zero area.
        # Kalman XYAH initialization divides by height; keep these out of state.
        person = (
            (detections.class_ids == 0)
            & (detections.boxes[:, 2] > detections.boxes[:, 0])
            & (detections.boxes[:, 3] > detections.boxes[:, 1])
        )
        values = (
            np.column_stack((detections.boxes[person], detections.scores[person])).copy()
            if np.any(person)
            else np.empty((0, 5), dtype=np.float32)
        )
        shape = context.original_size
        try:
            tracks = self.tracker.update(values, shape, shape)
        except Exception as exc:
            raise RuntimeError(
                f'tracker update failed; reset the stream before reuse: {exc}'
            ) from exc
        return tuple(
            Track(
                int(t.track_id), tuple(float(x) for x in t.tlbr), float(t.score), self.frame_index
            )
            for t in tracks
        )

    def predict(self, image):
        """Track people in the next frame of this ordered stream.

        Args:
            image: Nonempty uint8 BGR image of shape (H, W, 3).

        Returns:
            Owned Track snapshots in original pixels, or an empty tuple.

        Raises:
            ValueError: The frame violates the detector input contract.
            RuntimeError: The tracker could not update the stream.
        """
        prepared = self.preprocess(image)
        raw = self.infer(prepared.tensors)
        return self.postprocess(raw, prepared.context)
