# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv9 direct-distance stages and classwise ordering."""
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.tests.test_yolo26_segmentation_binding import fixture
from utils.py_utils.postprocess import NMS


class SegmentationStages(unittest.TestCase):
    def test_stages_and_predict_agree_for_two_classes(self):
        for target in ('x5', 's100', 's100p', 's600'):
            model, raw, _, _ = fixture(target, classes=80)
            raw['cls_8'][0, 4, 4, 3] = 7
            image = np.zeros((64, 64, 3), np.uint8)
            prepared = model.preprocess(image)
            outputs = model.infer(prepared.tensors)
            staged = model.postprocess(outputs, transform=prepared.transform)
            direct = model.predict(image)
            np.testing.assert_array_equal(staged[2], [3, 0])
            for actual, expected in zip(staged, direct):
                np.testing.assert_array_equal(actual, expected)

    def test_stable_mode_keeps_threshold_equality_like_opencv(self):
        boxes = np.array([[0, 0, 2, 1], [0, 0, 1, 1]], np.float32)
        scores = np.array([.9, .9], np.float32)
        self.assertEqual(NMS(boxes, scores, np.zeros(2), .5, stable=True), [0, 1])
