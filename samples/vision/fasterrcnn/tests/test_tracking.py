# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Host regression tests for the local tracker and benchmark preview."""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from samples.vision.fasterrcnn.runtime.python.detect import DetectionResult, letterbox_geometry
from samples.vision.fasterrcnn.runtime.python.tracking import PersonTrackerTask, TrackingConfig

SAMPLE = Path(__file__).resolve().parents[1]


class TrackingTests(unittest.TestCase):
    def setUp(self):
        if not all(importlib.util.find_spec(name) for name in ("lap", "cython_bbox", "scipy")):
            self.skipTest("Optional video tracking dependencies are missing")
        self.task = PersonTrackerTask(Mock(), config=TrackingConfig(track_buffer=1))
        self.context = letterbox_geometry(320, 640)

    def frame(self, score=None):
        # Only the first row can be a valid COCO person.
        result = DetectionResult([[10, 10, 40, 80], [100, 10, 150, 80], [3, 4, 3, 5]],
                                 [score or 0.0, 0.95, 0.98], [1, 2, 1])
        self.task.detector.postprocess.return_value = result
        return self.task.postprocess(None, self.context)

    def test_weak_match_empty_frame_recovery_and_reset(self):
        first, = self.frame(0.9)
        weak, = self.frame(0.2)
        self.assertEqual(weak.track_id, first.track_id)
        self.assertEqual(self.frame(), ())
        recovered, = self.frame(0.9)
        self.assertEqual(recovered.track_id, first.track_id)
        self.assertEqual(recovered.frame_id, 4)
        self.task.reset()
        self.assertEqual(self.task.frame_index, 0)
        fresh, = self.frame(0.9)
        self.assertGreater(fresh.track_id, first.track_id)

    def test_expired_id_can_recover_once_then_leaves_the_pool(self):
        first, = self.frame(0.9)
        self.assertEqual(self.frame(), ())
        self.assertEqual(self.frame(), ())
        recovered, = self.frame(0.9)
        self.assertEqual(recovered.track_id, first.track_id)
        self.assertEqual(self.frame(), ())
        # The original expired ID cannot be recovered a second time.
        self.assertEqual(self.frame(0.9), ())
        new, = self.frame(0.9)
        self.assertGreater(new.track_id, first.track_id)


class BenchmarkTests(unittest.TestCase):
    def test_empty_clip_does_not_report_zero_latency(self):
        from samples.vision.fasterrcnn.runtime.python.cli import track_video

        with patch("cv2.VideoCapture") as capture:
            capture.return_value.read.return_value = (False, None)
            with self.assertRaisesRegex(ValueError, "no readable frames"):
                track_video(Mock(), Path("empty.mp4"), Path("unused.mp4"), encode=False)
            capture.return_value.release.assert_called_once()

    def test_preview_uses_runtime_timing_flags_without_board_or_video(self):
        script = SAMPLE / "evaluator/benchmark.py"
        for runtime in ("python", "cpp"):
            with self.subTest(runtime=runtime):
                output = subprocess.check_output([
                    sys.executable, str(script), "--dry-run", "--runtime", runtime,
                    "--target", "s100p", "--video", "people clip.mp4",
                ], text=True)
                command, = json.loads(output)
                self.assertEqual(command[-7:], ["--target", "s100p", "--video",
                                                "people clip.mp4", "--threads", "1", "--no-encode"])
                self.assertIn(str(SAMPLE / "runtime" / runtime), command[-8])
