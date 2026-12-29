# Copyright (c) 2021 Yifu Zhang
# SPDX-License-Identifier: MIT
"""ByteTrack motion and association for original-pixel COCO person detections.

Adapted from https://github.com/ifzhang/ByteTrack (see ByteTrack-LICENSE).
Only the CPU path for float32 (N, 5) xyxy + confidence arrays is needed.
"""

from itertools import count

import lap
import numpy as np
from cython_bbox import bbox_overlaps
from scipy.linalg import cho_factor, cho_solve


# State is (center x, center y, aspect ratio, height) and its velocity.
_MOTION = np.eye(8)
_MOTION[:4, 4:] = np.eye(4)
_OBSERVATION = np.eye(4, 8)
_IDS = count(1)


class _Tracklet:
    """A candidate box, promoted to a Kalman state when a new ID is issued."""

    def __init__(self, row):
        # Subtract in the detector's float32 precision, then track in float64.
        box = row[:4].copy()
        box[2:] -= box[:2]
        self.box = box.astype(np.float64)
        self.score = row[4]
        self.expired = False
        self.mean = None
        self.confirmed = False
        self.lost = False

    @property
    def tlbr(self):
        if self.mean is None:
            box = self.box.copy()
        else:
            box = self.mean[:4].copy()
            box[2] *= box[3]
            box[:2] -= box[2:] / 2
        box[2:] += box[:2]
        return box

    def measurement(self):
        box = self.box.copy()
        box[:2] += box[2:] / 2
        box[2] /= box[3]
        return box

    def activate(self, frame):
        self.track_id = next(_IDS)
        self.start_frame = self.frame_id = frame
        self.confirmed = frame == 1
        self.mean = np.r_[self.measurement(), np.zeros(4)]
        position = (2 / 20) * self.mean[3]
        velocity = (10 / 160) * self.mean[3]
        self.covariance = np.diag(np.square([
            position, position, 1e-2, position, velocity, velocity, 1e-5, velocity,
        ]))

    def correct(self, detection, frame):
        # The measurement observes position and scale, never velocity directly.
        noise = self.mean[3] * (1 / 20)
        projected = np.linalg.multi_dot((_OBSERVATION, self.covariance, _OBSERVATION.T))
        projected += np.diag(np.square([noise, noise, 1e-1, noise]))
        factor = cho_factor(projected, lower=True, check_finite=False)
        gain = cho_solve(factor, (self.covariance @ _OBSERVATION.T).T, check_finite=False).T
        innovation = detection.measurement() - _OBSERVATION @ self.mean
        self.mean += innovation @ gain.T
        self.covariance -= np.linalg.multi_dot((gain, projected, gain.T))
        self.frame_id = frame
        self.score = detection.score
        self.confirmed = True
        self.lost = False


def _predict(tracks):
    """Advance the joint pool one frame, freezing height velocity while lost."""
    if not tracks:
        return
    means = np.array([track.mean for track in tracks])
    covariances = np.array([track.covariance for track in tracks])
    for index, track in enumerate(tracks):
        if track.lost:
            means[index, 7] = 0
    position = means[:, 3] * (1 / 20)
    velocity = means[:, 3] * (1 / 160)
    ones = np.ones_like(position)
    variances = np.square(np.array([
        position, position, 1e-2 * ones, position, velocity, velocity, 1e-5 * ones, velocity,
    ])).T
    means = means @ _MOTION.T
    left = np.dot(_MOTION, covariances).transpose(1, 0, 2)
    covariances = np.dot(left, _MOTION.T)
    for track, mean, covariance, variance in zip(tracks, means, covariances, variances):
        track.mean = mean
        track.covariance = covariance + np.diag(variance)


def _distance(tracks, detections):
    """Use ByteTrack's inclusive pixel extents for association."""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)))
    return 1 - bbox_overlaps(np.array([track.tlbr for track in tracks]),
                             np.array([det.tlbr for det in detections]))


def _associate(tracks, detections, limit, fuse=False):
    """Return matched pairs and unmatched objects in their input order."""
    cost = _distance(tracks, detections)
    if not cost.size:
        return [], tracks, detections
    if fuse:
        cost = 1 - (1 - cost) * np.array([det.score for det in detections])
    _, rows, cols = lap.lapjv(cost, extend_cost=True, cost_limit=limit)
    matches = [(tracks[i], detections[j]) for i, j in enumerate(rows) if j >= 0]
    return (matches, [tracks[i] for i in np.flatnonzero(rows < 0)],
            [detections[j] for j in np.flatnonzero(cols < 0)])


class ByteTracker:
    """Keep active and lost person tracks for a single ordered stream."""

    def __init__(self, config):
        """Create an empty stream with process-wide monotonic IDs.

        Args:
            config: TrackingConfig with score gates and a frame-rate scaled buffer.
        """
        self.config = config
        self.max_lost = int(config.frame_rate / 30.0 * config.track_buffer)
        self.frame_id = 0
        self.active = []
        self.lost = []

    def update(self, values, image_size, input_size):
        """Associate one frame, including empty frames.

        Args:
            values: Float32 (N, 5) rows of xyxy pixels and confidence.
            image_size: Original (height, width).
            input_size: Coordinate space of the rows, equal to image_size.

        Returns:
            Confirmed tracklets in stable stream order.

        Raises:
            ValueError: Boxes are outside the original-image coordinate system.
        """
        if image_size != input_size:
            raise ValueError("Expected detections in original pixels.")
        self.frame_id += 1
        scores = values[:, 4]
        threshold = self.config.track_thresh
        strong = [_Tracklet(row) for row in values[scores > threshold]]
        weak = [_Tracklet(row) for row in values[(scores > 0.1) & (scores < threshold)]]
        pending = [track for track in self.active if not track.confirmed]
        pool = [track for track in self.active if track.confirmed] + self.lost
        _predict(pool)

        # High scores may recover lost tracks. Weak boxes can only extend live IDs.
        fuse = not self.config.mot20
        matches, missed, remaining = _associate(pool, strong, self.config.match_thresh, fuse)
        recovered = [track for track, _ in matches if track.lost]
        live = [track for track in missed if not track.lost]
        second, newly_lost, _ = _associate(live, weak, 0.5)
        confirmations, _, candidates = _associate(pending, remaining, 0.7, fuse)
        for track, detection in matches + second + confirmations:
            track.correct(detection, self.frame_id)
        for track in newly_lost:
            track.lost = True

        # Preserve the previous active order, then append new and recovered IDs.
        self.active = [track for track in self.active if track.frame_id == self.frame_id]
        for detection in candidates:
            if detection.score >= threshold + 0.1:
                detection.activate(self.frame_id)
                self.active.append(detection)
        self.active.extend(recovered)
        # ByteTrack removes expired IDs one update after marking them. Keep
        # that grace frame without retaining a cumulative list of dead tracks.
        retained = [track for track in self.lost + newly_lost if track.lost and not track.expired]
        for track in self.lost:
            if self.frame_id - track.frame_id > self.max_lost:
                track.expired = True
        self.lost = retained
        self._suppress_duplicates()
        return [track for track in self.active if track.confirmed]

    def _suppress_duplicates(self):
        # If an active and lost box overlap strongly, retain the longer history.
        rows, cols = np.where(_distance(self.active, self.lost) < 0.15)
        drop_active, drop_lost = set(), set()
        for row, col in zip(rows, cols):
            active, lost = self.active[row], self.lost[col]
            if active.frame_id - active.start_frame > lost.frame_id - lost.start_frame:
                drop_lost.add(col)
            else:
                drop_active.add(row)
        self.active = [t for i, t in enumerate(self.active) if i not in drop_active]
        self.lost = [t for i, t in enumerate(self.lost) if i not in drop_lost]
