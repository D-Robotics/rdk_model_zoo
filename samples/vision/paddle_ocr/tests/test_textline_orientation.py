# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from samples.vision.paddle_ocr.evaluator.textline_orientation import pairs, prepare


class OrientationTest(unittest.TestCase):
    def test_rgb_normalization_and_layout(self):
        crop = np.full((24, 72, 3), [0, 127, 255], np.uint8)
        x = prepare(crop)
        self.assertEqual(x.shape, (1, 3, 80, 160))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags.c_contiguous)
        np.testing.assert_allclose(x[0, :, 0, 0], [(1-.485)/.229, (127/255-.456)/.224, -.406/.225],
                                   atol=1e-6)

    def test_refuse_partial_test(self):
        with TemporaryDirectory() as folder:
            Path(folder, "test.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "manifest"):
                next(pairs(Path(folder), "test"))
