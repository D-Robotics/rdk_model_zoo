# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression cases for ID handling, streaming metrics and output safety."""

import tempfile, hashlib
from unittest import TestCase, mock
from pathlib import Path
import cv2
import numpy as np
from samples.vision.yolo26_semseg.evaluator import eval_ade20k as ev


class Metrics(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.png"

    def test_masks(self):
        for data in (
            np.zeros((2, 2, 3), np.uint8),
            np.zeros((2, 2), np.uint16),
            np.full((2, 2), 151, np.uint8),
        ):
            cv2.imwrite(str(self.path), data)
            with self.assertRaises(ValueError):
                ev.read_mask(self.path)

    def test_metrics(self):
        m = np.zeros((150, 150), np.int64)
        ev.accumulate(m, np.array([0, 0, 1, 255]), np.array([0, 1, 1, 0]))
        report = ev.summarize(m)
        self.assertEqual(report["miou"], 0.5)
        self.assertEqual(report["pixel_accuracy"], 2 / 3)

    def test_sha(self):
        data = b"a" * 3000001
        self.path.write_bytes(data)
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError):
            self.assertEqual(
                ev.model_sha256(self.path), hashlib.sha256(data).hexdigest()
            )

    def test_fail_fast(self):
        self.path.touch()
        for out in (self.path, self.path.parent / "missing" / "out"):
            with (
                mock.patch.object(ev, "model_sha256", side_effect=AssertionError),
                self.assertRaises(OSError),
            ):
                ev.main(
                    [
                        "eval",
                        "--backend",
                        "x5",
                        "--root",
                        ".",
                        "--model",
                        "fake",
                        "--output",
                        str(out),
                    ]
                )

    def test_parity(self):
        cv2.imwrite(str(self.path), np.zeros((640, 640), np.uint8))
        report = ev.parity(
            [self.path], lambda x: np.ones((640, 640), np.uint8), self.path.parent
        )
        self.assertEqual(report["different_pixels"], 640**2)

    def test_stream_ignores_void_and_padding(self):
        root = self.path.parent
        (root / "annotations/validation").mkdir(parents=True)
        cv2.imwrite(str(self.path), np.zeros((1, 2, 3), np.uint8))
        cv2.imwrite(
            str(root / "annotations/validation" / self.path.name),
            np.array([[0, 150]], np.uint8),
        )
        report = ev.evaluate(
            root, [self.path], lambda canvas: np.full((640, 640), 149, np.uint8)
        )
        self.assertEqual(report["valid_pixels"], 320**2)
        self.assertEqual(report["confusion_matrix"][149][149], 320**2)
        self.assertEqual(report["miou"], 1)
