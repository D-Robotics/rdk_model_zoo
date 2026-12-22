# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Disparity fusion, dequantization and depth regression tests."""

import unittest
from types import SimpleNamespace
import numpy as np
from samples.vision.dstereo.runtime.python import depth, cli


class Outputs(unittest.TestCase):
    """Catch normalization, upsampling and unit errors."""

    def test_blocks(self):
        d = np.arange(36, dtype=np.float32).reshape(1, 9, 2, 2)
        p = np.zeros((1, 9, 8, 8), np.float32)
        for i in range(9):
            p.fill(0)
            p[:, i] = 1
            np.testing.assert_array_equal(
                depth.fuse(d, p), np.kron(d[0, i], np.ones((4, 4)))
            )
        p.fill(2)
        np.testing.assert_array_equal(depth.fuse(np.ones_like(d), p), 18)

    def test_quant(self):
        e = depth.DStereoEstimator.__new__(depth.DStereoEstimator)
        q = SimpleNamespace(
            scale=np.arange(1, 10), axis=1, zero_point=[1], quant_type="SCALE"
        )
        e.meta = SimpleNamespace(
            output_names=["spx", "disp"],
            output_shapes={"disp": (1, 9, 1, 1), "spx": (1, 9, 4, 4)},
            output_dtypes={"disp": "int16", "spx": "int32"},
            output_quants={
                "disp": q,
                "spx": dict(scale=[0.5], zero_point=[1], quant_type=1),
            },
        )
        outputs = {
            "spx": np.full((1, 9, 4, 4), 3, np.int32),
            "disp": np.full((1, 9, 1, 1), 2, np.int16),
        }
        np.testing.assert_array_equal(e.postprocess(outputs, (4, 4))[0], 45)
        q.axis = 2
        with self.assertRaises(ValueError):
            e.postprocess(outputs, (4, 4))

    def test_x5_compiled_scales(self):
        model = depth.DStereoEstimator.__new__(depth.DStereoEstimator)
        model.meta = SimpleNamespace(
            output_names=["disp", "spx"],
            output_shapes={"disp": (1, 9, 88, 160), "spx": (1, 9, 352, 640)},
            output_dtypes={"disp": "int32", "spx": "int16"},
            output_quants={
                "disp": dict(quant_type="SCALE", axis=1, scale=[5.895099457e-5] * 9),
                "spx": dict(quant_type="SCALE", scale=[3.051850945e-5]),
            },
        )
        raw = {
            "disp": np.full((1, 9, 88, 160), 100000, np.int32),
            "spx": np.zeros((1, 9, 352, 640), np.int16),
        }
        raw["spx"][:, 3] = 32767
        d, _ = model.postprocess(raw, (640, 352))
        np.testing.assert_allclose(d, 5.895099457, rtol=1e-6)

    def test_geometry(self):
        d, z = depth.restore(np.full((320, 576), 9, np.float32), (1280, 720), 500, 0.1)
        np.testing.assert_allclose(d, 20)
        np.testing.assert_allclose(z, 2.5)
        d, z = depth.restore(np.array([[-2, 0, 4]]), (3, 1), 100, 0.1)
        np.testing.assert_array_equal(z, [[0, 0, 2.5]])
        self.assertFalse(cli.colorize(d)[:, :2].any())
        self.assertFalse(cli.colorize(np.zeros_like(d)).any())
        with self.assertRaises(ValueError):
            depth.restore(np.array([[np.nan]]), (1, 1))

    def test_bad_calibration(self):
        for pair in [(1, None), (None, 1), (0, 1), (1, -1), (np.inf, 1), (1, np.nan)]:
            with self.assertRaises(ValueError):
                depth.validate_calibration(*pair)
