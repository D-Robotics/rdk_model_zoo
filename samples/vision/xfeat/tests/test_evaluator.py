# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Ground truth geometry and tamper rejection without an SDK."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from samples.vision.xfeat.evaluator import evaluate as ev


class Evaluation(unittest.TestCase):
    def test_metrics(self):
        p = np.array([[10, 10], [10, 20], [20, 10], [20, 20]], np.float32)
        a = dict(keypoints=p, descriptors=np.eye(4, dtype=np.float32))
        b = dict(a, keypoints=p + 5)
        H = np.array([[1, 0, 5], [0, 1, 5], [0, 0, 1]])
        sizes = [(50, 50)] * 2
        np.testing.assert_array_equal(ev.metrics(a, b, sizes, H, 0.82, 3), [1] * 5)
        b["descriptors"] *= 0
        np.testing.assert_array_equal(
            ev.metrics(a, b, sizes, H, 0.82, 3), [0, 0, 0, 1, 0]
        )

    def test_capture(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            seq = root / "v_test"
            seq.mkdir()
            for i in range(1, 7):
                cv2.imwrite(str(seq / f"{i}.ppm"), np.zeros((16, 16, 3), np.uint8))
                if i > 1:
                    np.savetxt(seq / f"H_1_{i}", np.eye(3))
            a = SimpleNamespace(
                dataset=root,
                model_path=root / "m.bin",
                onnx=root / "m.onnx",
                target="x5",
                max_kpts=4,
                min_cossim=0.82,
                ransac_thresh=3,
                capture=root / "data.npz",
            )
            a.model_path.touch()
            a.onnx.touch()
            with patch.object(ev, "XFeat") as fake:
                fake.return_value.predict.return_value = dict(
                    keypoints=np.empty((0, 2)), descriptors=np.empty((0, 64))
                )
                a.sha256 = ev.capture(a)
                fake.return_value.close.assert_called_once()
            a.model_path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "provenance"):
                ev.score(a)
            a.capture.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ev.score(a)
