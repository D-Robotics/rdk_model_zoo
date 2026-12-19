# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mapper_stereo import pair_list, paired_config, prepare_pair
from workflow import OnnxInput, make_conversion_plan, s_toolchain, x5_toolchain
from types import SimpleNamespace


class StereoCalibrationTest(unittest.TestCase):
    def test_matching_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for view in ("left", "right"):
                side = root / "images/train" / view
                side.mkdir(parents=True)
                (side / "001.jpg").touch()
            left, right = pair_list(root, 1)[0]
            self.assertEqual(left.name, right.name)
            right.unlink()
            with self.assertRaises(ValueError):
                pair_list(root, 1)

    def test_order_rgb_and_normalization(self):
        left = np.zeros((8, 10, 3), np.uint8)
        right = left.copy()
        left[:, :, 0] = 255
        right[:, :, 2] = 255
        a, b = prepare_pair(left, right, False)
        self.assertEqual(a.shape, (1, 3, 384, 1248))
        np.testing.assert_array_equal(a[0, :, 192, 624], [0, 0, 255])
        np.testing.assert_array_equal(b[0, :, 192, 624], [255, 0, 0])
        np.testing.assert_array_equal(b[0, :, 0, 0], [114] * 3)
        c, d = prepare_pair(left, right, True)
        np.testing.assert_allclose(c, a / 255)
        np.testing.assert_allclose(d, b / 255)
        with self.assertRaises(ValueError):
            prepare_pair(left, right[1:], True)

    def test_target_config(self):
        options = SimpleNamespace(onnx="stereo.onnx", ws="work", cal_images="train")
        for profile in (x5_toolchain(), s_toolchain("nash-e"), s_toolchain("nash-m"), s_toolchain("nash-p")):
            plan = make_conversion_plan(options, profile, OnnxInput("left_img", "tensor(float)", 384, 1248))
            config = yaml.safe_load(paired_config(plan))
            self.assertEqual(config["input_parameters"]["input_name"], "left_img;right_img")
            self.assertEqual(config["input_parameters"]["input_type_rt"], "nv12;nv12")
            dirs = config["calibration_parameters"]["cal_data_dir"].split(";")
            self.assertEqual([Path(p).name for p in dirs], ["left", "right"])
