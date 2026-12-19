# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path

import yaml


class DataCompRecipes(unittest.TestCase):
    def test_input_contract(self):
        base = Path(__file__).resolve().parents[1] / "conversion/recipes"
        for board, march in zip(("x5", "s100", "s100p", "s600"), ("bayes-e", "nash-e", "nash-m", "nash-p")):
            recipe = yaml.safe_load((base / f"datacomp_b32_{board}.yaml").read_text())
            model = recipe["model_parameters"]
            self.assertEqual(model["march"], march)
            self.assertEqual(model["onnx_model"], "./export/image.onnx")
            self.assertEqual(recipe["input_parameters"]["input_name"], "image")
            self.assertEqual(recipe["input_parameters"]["input_shape"], "1x3x224x224")
            self.assertEqual(recipe["calibration_parameters"]["cal_data_dir"], "./calibration/image")
