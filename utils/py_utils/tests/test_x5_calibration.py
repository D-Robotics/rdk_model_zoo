# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.py_utils.x5_calibration import convert


class X5CalibrationTest(unittest.TestCase):
    def test_payload_preserves_logical_nchw_order(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            data = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(1, 3, 2, 4))
            np.save(src / "a.npy", data)
            result = convert(src, src / "out", data.shape, 1)
            self.assertEqual((src / "out/a.bin").read_bytes(), data.tobytes())
            self.assertEqual(result["count"], 1)
            with self.assertRaises(FileExistsError):
                convert(src, src / "out", data.shape, 1)

    def test_invalid_calibration(self):
        for value in (np.ones((1, 3, 2, 4)), np.zeros((1, 2), np.float32),
                      np.full((1, 3, 2, 4), np.nan, np.float32)):
            with tempfile.TemporaryDirectory() as folder:
                src = Path(folder)
                np.save(src / "a.npy", value)
                for count in (2, 1):
                    with self.assertRaises(ValueError):
                        convert(src, src / "out", (1, 3, 2, 4), count)
