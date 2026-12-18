# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np

from samples.vision.yolov5.runtime.python.segmentation import decode, letterbox


class PackedSegmentation(unittest.TestCase):
    def setUp(self):
        self.outputs = {g: np.full((1, g, g, 351), -80, np.float32) for g in (20, 40, 80)}
        self.outputs["proto"] = np.ones((1, 160, 160, 32), np.float32)
        self.geometry = (0, 0, 640, 640, 640, 640)

    def test_packed_second_anchor_and_signed_mask(self):
        row = self.outputs[80][0, 10, 12, 117:234]
        row[:5] = 0
        row[12] = 0
        row[85:] = 1
        boxes, scores, labels, masks = decode(self.outputs, self.geometry)
        np.testing.assert_allclose(boxes, [[92, 69, 108, 99]])
        np.testing.assert_allclose(scores, [.25])
        self.assertEqual(labels.tolist(), [7])
        self.assertEqual(masks[0].shape, (30, 16))
        self.assertTrue(masks[0].all())
        row[85:] = -1
        self.assertFalse(decode(self.outputs, self.geometry)[3][0].any())

    def test_empty_and_invalid_heads(self):
        self.assertEqual(decode(self.outputs, self.geometry)[0].shape, (0, 4))
        self.outputs[20][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(self.outputs, self.geometry)
        self.outputs[20] = self.outputs[40]
        with self.assertRaises(ValueError):
            decode(self.outputs, self.geometry)

    def test_odd_padding(self):
        image, geo = letterbox(np.zeros((319, 640, 3), np.uint8))
        self.assertEqual(geo, (0, 160, 640, 319, 640, 319))
        self.assertTrue((image[:160] == 114).all())
        self.assertTrue((image[479:] == 114).all())
