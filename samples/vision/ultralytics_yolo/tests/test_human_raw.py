# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import numpy as np

from samples.vision.ultralytics_yolo.evaluator.human_raw import SHAPES, canonical, infer


class HumanRawTests(unittest.TestCase):
    def setUp(self):
        self.raw = {k: np.full(s, i, dtype=np.float32) for i, (k, s) in enumerate(SHAPES.items())}

    def test_named_permutation_and_layout(self):
        mapped = {key: "output_" + str(i) for i, key in enumerate(self.raw)}
        outputs = {mapped[k]: v.transpose(0, 2, 3, 1) for k, v in reversed(list(self.raw.items()))}
        restored = canonical(outputs, mapped)
        self.assertEqual(len(restored), 21)
        for key, value in self.raw.items():
            np.testing.assert_array_equal(restored[key], value)

    def test_refuse_shape_only_assignment(self):
        self.raw["unknown"] = self.raw.pop("s8_cv4")
        with self.assertRaises(ValueError):
            canonical(self.raw)
        roles = {k: k for k in SHAPES}
        roles["s8_cv4"] = "s8_cv5"
        with self.assertRaises(ValueError):
            canonical(self.raw, roles)

    def test_channel_scales_applied_before_transposing(self):
        name = "s32_cv7"
        self.raw[name] = np.full((1, 20, 20, 2), 4, dtype=np.int8)
        with self.assertRaises(ValueError):
            canonical(self.raw)
        info = SimpleNamespace(quant_type="SCALE", axis=3, scale=[0.25, 0.5], zero_point=[0, 1])
        values = canonical(self.raw, quantization={name: info})[name]
        np.testing.assert_array_equal(values[0, :, 0, 0], [1.0, 1.5])

    def test_invalid_values_and_geometry(self):
        for x in (np.zeros((1, 64, 79, 80)), np.full((1, 64, 80, 80), np.inf)):
            self.raw["s8_cv2"] = x
            with self.assertRaises(ValueError):
                canonical(self.raw)
        with self.assertRaises(ValueError):
            infer(None, "x5", np.zeros((640, 639, 3), np.uint8), None)
