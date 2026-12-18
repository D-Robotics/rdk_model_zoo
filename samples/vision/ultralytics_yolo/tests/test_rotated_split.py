# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from samples.vision.ultralytics_yolo.evaluator import eval_rotated_split as rotated


class RotatedSplitTest(unittest.TestCase):
    def test_polygon_units(self):
        row, = rotated.ground_truth(b"0 0.1 0.1 0.6 0.1 0.6 0.3 0.1 0.3", 200, 100, 1)
        self.assertEqual(row[0], 0)
        self.assertAlmostEqual(row[1], 70, places=4)
        self.assertAlmostEqual(row[2], 20, places=4)
        self.assertAlmostEqual(row[3] * row[4], 2000, places=3)
        for data in [b"1 0 0 1 0 1 1", b"0 0 0 nan 1 0 1", b"0 0 0 1 0 1"]:
            with self.assertRaises(ValueError):
                rotated.ground_truth(data, 200, 100, 1)

    def test_dota_edge_polygons(self):
        data = b"1 1.00264 0.5 1.00264 0.7 0.8 0.7 0.8 0.5"
        row, = rotated.ground_truth(data, 1000, 1000, 15, dota=True)
        self.assertAlmostEqual(row[1], 901.32, places=3)
        with self.assertRaises(ValueError):
            rotated.ground_truth(data, 1000, 1000, 15)
        with self.assertRaises(ValueError):
            rotated.ground_truth(data.replace(b"1.00264", b"1.02"), 1000, 1000, 15, dota=True)

    def test_incomplete_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("dota", "scene-text"):
                with self.assertRaises(ValueError):
                    rotated.pairs(Path(tmp), key)

    def test_identical_score_and_angle_names_rejected(self):
        roles = {key: key for key in rotated.LTRBOBBContract(classes=1).required_roles}
        roles["angle_8"] = roles["cls_8"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            rotated.predictor(Path("unused"), "scene-text", "x5", "onnx", roles)
