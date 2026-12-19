# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.evaluator import prepare_scene_text as scene


class SceneTextTest(unittest.TestCase):
    def test_validation(self):
        self.assertTrue(scene.coco_validation({"id": 36, "set": "val"}))
        self.assertFalse(scene.coco_validation({"id": 36, "set": "train"}))
        self.assertFalse(scene.coco_validation({"id": 2, "set": "val"}))

    def test_polygon(self):
        self.assertIsNone(scene.polygon_line([0, 1, 2, 3], 10, 10))
        self.assertEqual(scene.polygon_line([0, -1, 12, 0, 10, 5], 10, 10),
                         "0 0.0000000 0.0000000 0.9000000 0.0000000 0.9000000 0.5000000")
        with self.assertRaises(ValueError):
            scene.polygon_line([0, 0, 10, 0, np.nan, 10], 10, 10)

    def test_no_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cv2.imwrite(str(root / "a.jpg"), np.zeros((10, 10, 3), np.uint8))
            item = ("hiertext", root, "a.jpg", [])
            for rows, message in [([item], "Incomplete"), ([item, item], "Duplicate")]:
                with patch.object(scene, "samples", return_value=rows):
                    with self.assertRaisesRegex(ValueError, message):
                        scene.prepare(root, root / "result")
                self.assertFalse((root / "result").exists())
