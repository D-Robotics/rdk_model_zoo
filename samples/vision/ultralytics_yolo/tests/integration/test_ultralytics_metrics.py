# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify
from samples.vision.ultralytics_yolo.evaluator import eval_rotated_split as rotated


class ExportAndMetricsTest(unittest.TestCase):
    def test_distance_decode_and_threshold_crossing(self):
        heads, expected = [], []
        for stride in (16, 32):
            side = 640 // stride
            heads.extend([np.full((1, side, side, 1), -20, np.float32),
                          np.ones((1, side, side, 4), np.float32)])
            y, x = np.indices((side, side), dtype=np.float32)
            expected.append(np.stack(((x + .5) * stride, (y + .5) * stride,
                                      np.full_like(x, 2 * stride), np.full_like(y, 2 * stride),
                                      np.zeros_like(x))).reshape(5, -1))
        ref = torch.from_numpy(np.concatenate(expected, axis=1)[None])
        verify(heads, ref, (16, 32), classes=1, strict=True)
        ref[0, 0, 0] += .2
        verify(heads, ref, (16, 32), classes=1)
        with self.assertRaises(AssertionError):
            verify(heads, ref, (16, 32), classes=1, strict=True)
        heads[0][0, 0, 0, 0] = np.log(.00101 / .99899)
        ref[0, 4, 0] = .00099
        with self.assertRaises(AssertionError):
            verify(heads, ref, (16, 32), classes=1)

    def test_perfect_and_modified_capture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            rotated.SPLITS, fixture=(640, 1, (("images", "labels", 1),))
        ):
            root = Path(tmp)
            path = root / "records.jsonl"
            box = [40, 50, 10, 20, 0.5]
            row = dict(image="images/a.jpg", truth=[[0, *box]], predictions=[[0, 0.98, *box]])
            path.write_text(json.dumps(row) + "\n")
            meta = dict(images=1, dataset="fixture", size=640, records_sha256=rotated.file_digest(path))
            (root / "capture.json").write_text(json.dumps(meta))
            with contextlib.redirect_stdout(io.StringIO()):
                rotated.score(root)
            metrics = json.loads((root / "metrics.json").read_text())
            self.assertGreater(metrics["map_50_95"], 0.99)
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                rotated.score(root)
