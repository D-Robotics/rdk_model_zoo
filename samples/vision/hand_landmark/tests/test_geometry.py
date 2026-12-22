"""Offline geometry checks."""

import unittest
import numpy as np
from samples.vision.hand_landmark.runtime.python import pipeline as p


class Geometry(unittest.TestCase):
    def test_anchors(self):
        self.assertEqual(p.ANCHORS.shape, (2016, 2))
        np.testing.assert_equal(
            p.ANCHORS[[0, 1, 1152, -1]], [[4, 4], [4, 4], [8, 8], [184, 184]]
        )

    def test_affine(self):
        roi = p.ROI(12, 70, 100, 0.67)
        m = roi.matrix()
        np.testing.assert_allclose(m @ [112, 112, 1], [12, 70], atol=1e-8)

    def test_multi_and_zero(self):
        raw = dict(
            regressors=np.zeros((1, 2016, 18)),
            classificators=np.full((1, 2016, 1), -10.0),
        )
        ctx = p.letterbox(np.zeros((200, 400, 3), np.uint8))[1]
        self.assertEqual(p.decode(raw, ctx, 0.5, 0.3, 2), [])
        for i in (0, 1, 1152):
            raw["classificators"][0, i] = 4
            raw["regressors"][0, i, :10] = [
                100 if i == 1152 else 30,
                80,
                20,
                20,
                0,
                0,
                0,
                0,
                0,
                -1,
            ]
        rois = p.decode(raw, ctx, 0.5, 0.3, 2)
        self.assertEqual(len(rois), 2)
        self.assertEqual(len(p.decode(raw, ctx, 0.5, 0.3, 1)), 1)
        np.testing.assert_allclose(
            [rois[0].cx, rois[0].cy, rois[0].size, rois[0].rotation],
            [34 / 0.48, 26 / 0.48, 52 / 0.48, 0],
        )

    def test_roundtrip(self):
        import cv2

        roi = p.ROI(17, 25, 65, -1.7)
        raw = dict(
            landmarks=np.arange(63), hand_flag=np.array(0.8), handedness=np.array(0.5)
        )
        self.assertIsNone(p.restore(raw, roi, 0.9))
        hand = p.restore(raw, roi, 0.5)
        self.assertEqual(hand["label"], "Right")
        actual = np.asarray(hand["landmarks"])
        xy = (
            np.c_[actual[:, :2], np.ones(21)]
            @ cv2.invertAffineTransform(roi.matrix()).T
        )
        np.testing.assert_allclose(xy, np.arange(63).reshape(21, 3)[:, :2], atol=1e-10)
        self.assertAlmostEqual(actual[0, 2], 2 * 65 / 224)
        raw["handedness"] = np.array(0.49)
        self.assertEqual(p.restore(raw, roi, 0.5)["label"], "Left")
        with self.assertRaises(ValueError):
            p.crop(np.zeros((3, 4)))
