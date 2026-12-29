# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Input color, shape and quantization checks."""

import unittest
import cv2
import numpy as np
from test_dstereo import graph, cli, depth


class Inputs(unittest.TestCase):
    """Check physical tensors without a board."""

    def test_nv12(self):
        a = np.full((8, 14, 3), [4, 50, 220], np.uint8)
        for row in cli.MODELS:
            split = row["target"] != "x5"
            prefix = "img" if row["variant"] == "v3.1" else "infra"
            e = depth.DStereoEstimator.__new__(depth.DStereoEstimator)
            e.spec = row
            e.meta = depth.RuntimeMetadata.from_runtime(graph(row, split))
            e.bindings = depth._bind(row, e.meta)
            tensors, size = e.preprocess(a, a)
            self.assertEqual(size, (14, 8))
            y, uv = depth.bgr_to_nv12_planes(cv2.resize(a, tuple(row["input_size"])))
            if split:
                np.testing.assert_array_equal(tensors[prefix + "1_y"], y)
                np.testing.assert_array_equal(tensors[prefix + "2_uv"], uv)
            else:
                np.testing.assert_array_equal(
                    tensors["infra1"], np.r_[y.ravel(), uv.ravel()]
                )
            with self.assertRaises(ValueError):
                e.preprocess(a, a[:2])

    def test_reject_rgb(self):
        row = dict(cli.MODELS[0], input_format="rgb_nchw")
        with self.assertRaisesRegex(ValueError, "NV12"):
            depth._bind(row, depth.RuntimeMetadata.from_runtime(graph(row)))
