# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import ultralytics  # noqa: F401 - required by the full ProbIoU scoring path
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.ultralytics_yolo.evaluator import eval_rotated_split as rotated


class RotatedReferenceTest(unittest.TestCase):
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
