# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.ultralytics_yolo.evaluator import eval_rotated_split as rotated
from samples.vision.ultralytics_yolo.runtime.python import obb


class ClasswiseTests(unittest.TestCase):
    def test_overlap_and_stable_ties(self):
        boxes = [(40., 40., 20., 10., 0.)] * 4
        scores = [0.8, 0.9, 0.9, 0.4]
        ids = [1, 2, 1, 3]
        self.assertEqual(obb._opencv_classwise_nms(boxes, scores, ids, 0.5, 0.7), [1, 2])
        self.assertEqual(obb._rotated_nms(boxes, scores, ids, 0.5, 0.7, "s"), [1])
        self.assertEqual(obb._opencv_classwise_nms([], [], [], 0.5, 0.7), [])

    def test_board_config(self):
        for target in ("s100", "s100p", "s600"):
            for enabled in (False, True):
                with patch.object(rotated, "YOLO26OBB") as detector:
                    rotated.predictor(Path("unused"), "dota", target, "board", classwise_nms=enabled)
                    self.assertEqual(detector.call_args.args[0].classwise_nms, enabled)
        self.assertFalse(obb.YOLO26OBBConfig("unused").classwise_nms)

    def test_diagnostic_scope(self):
        for target, dataset in (("x5", "dota"), ("s100", "scene-text")):
            with self.assertRaisesRegex(ValueError, "S-series DOTA"):
                rotated.predictor(Path("unused"), dataset, target, "onnx", classwise_nms=True)

    def test_reference_policy_mismatch(self):
        meta = dict(backend="board", dataset="dota", dataset_sha256="abc", images=458,
                    size=1024, target="s600", conf=0.01, nms=0.7, max_det=300)
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp)
            (ref / "capture.json").write_text(json.dumps(dict(meta, backend="onnx", classwise_nms=True)))
            with self.assertRaisesRegex(ValueError, "classwise_nms"):
                list(rotated.scoring_rows(ref / "unused", meta, ref))
