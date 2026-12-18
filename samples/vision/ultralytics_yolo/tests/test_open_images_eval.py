# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.evaluator.eval_open_images import detections


class OpenImagesPredictions(unittest.TestCase):
    def test_last_label_and_clip(self):
        boxes = [[-2, 0, 7, 8], [0, 4, 1, 9]]
        self.assertEqual(detections((boxes, [.3, .8], [600, 0]), (4, 6)),
                         [[[0, 0, 6, 4]], [.3], [600]])

    def test_invalid_label(self):
        for label in (-1, .1, 601):
            with self.assertRaises(ValueError):
                detections(([[0, 0, 1, 1]], [.5], [label]), (4, 6))

    def test_empty(self):
        self.assertEqual(detections((np.empty((0, 4)), [], np.empty(0, int)), (2, 2)),
                         [[], [], []])

    def test_cap_by_confidence(self):
        _, scores, labels = detections(([[0, 0, 1, 1]] * 301, np.arange(301) / 300,
                                        np.arange(301)), (4, 6))
        self.assertEqual(labels, list(range(300, 0, -1)))
        self.assertEqual(len(scores), 300)
