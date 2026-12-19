# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import float_predictor


class FloatDetectionTest(unittest.TestCase):
    def test_reordered_outputs_and_inverse_letterbox(self):
        heads = {}
        for step in (32, 8, 16):
            side = 640 // step
            heads[f"b{step}"] = np.ones((1, side, side, 4), np.float32)
            heads[f"c{step}"] = np.full((1, side, side, 80), -20., np.float32)
        heads["c8"][0, 30, 40, 3] = 10.

        def infer(names, feeds):
            self.assertEqual(feeds["input"].shape, (1, 3, 640, 640))
            self.assertAlmostEqual(float(feeds["input"][0, 0, 0, 0]), 127 / 255)
            return [heads[name] for name in names]

        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="input")],
            get_outputs=lambda: [SimpleNamespace(name=k, shape=list(v.shape)) for k, v in heads.items()],
            run=infer,
        )
        ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=lambda *a, **k: session)
        with patch.dict(sys.modules, onnxruntime=ort):
            boxes, scores, labels = float_predictor("fixture")(np.zeros((320, 640, 3), np.uint8))
            np.testing.assert_allclose(boxes, [[316, 76, 332, 92]])
            self.assertEqual(labels.tolist(), [3])
            self.assertGreater(scores[0], 0.99)
            del heads["b8"]
            with self.assertRaises(ValueError):
                float_predictor("fixture")
