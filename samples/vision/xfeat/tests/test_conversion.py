# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Exercise target and precision choices without installing an OE."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from samples.vision.xfeat.conversion.compile import recipe
from samples.vision.xfeat.runtime.python.cli import MARCH


class Recipe(unittest.TestCase):
    def test_precision(self):
        onnx = Mock()
        onnx.load.return_value.graph.node = [
            SimpleNamespace(name=name, op_type="Conv", output=[name])
            for name in ("other", "feats", "keypoints")
        ]
        with patch.dict(sys.modules, {"onnx": onnx}):
            for target, march in MARCH.items():
                cfg = recipe("test.onnx", target, Path("out"), True)
                self.assertEqual(cfg["model_parameters"]["march"], march)
                self.assertEqual(cfg["input_parameters"]["input_type_rt"], "nv12")
                if target == "x5":
                    self.assertEqual(
                        cfg["model_parameters"]["node_info"],
                        {"feats": {"InputType0": "int16"}},
                    )
                else:
                    self.assertEqual(
                        cfg["calibration_parameters"]["quant_config"],
                        {"node_config": {"feats": {"input0": "int16"}}},
                    )
            onnx.load.return_value.graph.node = []
            with self.assertRaises(ValueError):
                recipe("test.onnx", "x5", Path("out"), True)

    def test_sensitive_profile(self):
        onnx = Mock()
        names = ["/block3/a", "/block_fusion/b", "/keypoint_head/c", "/heatmap_head/d"]
        onnx.load.return_value.graph.node = [
            SimpleNamespace(
                name=name,
                op_type="Conv",
                output=["feats" if name == names[1] else "other"],
            )
            for name in [*names, "/block1/a"]
        ]
        with patch.dict(sys.modules, {"onnx": onnx}):
            for target in MARCH:
                cfg = recipe(
                    "m", target, Path("out"), sensitive_int16=True, percentile=0.9999
                )
                cal = cfg["calibration_parameters"]
                self.assertEqual(cal["max_percentile"], 0.9999)
                nodes = (
                    cfg["model_parameters"]["node_info"]
                    if target == "x5"
                    else cal["quant_config"]["node_config"]
                )
                self.assertEqual(set(nodes), set(names))
            onnx.load.return_value.graph.node.pop(0)
            with self.assertRaises(ValueError):
                recipe("m", "s600", Path("out"), sensitive_int16=True)
        for q in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                recipe("m", "x5", Path("out"), percentile=q)
        with self.assertRaises(ValueError):
            recipe("m", "s100", Path("out"), True, sensitive_int16=True)

    def test_exposure(self):
        import cv2
        import numpy as np
        import tempfile
        from samples.vision.xfeat.conversion.calibration import prepare

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "cal"
            for i in range(5):
                cv2.imwrite(str(source / f"{i}.png"), np.full((2, 2, 3), 128, np.uint8))
            prepare(source, dest)
            self.assertEqual(len(list(dest.iterdir())), 7)
            self.assertLess(cv2.imread(str(dest / "0_gamma.png")).mean(), 128)
            self.assertGreater(cv2.imread(str(dest / "4_gamma.png")).mean(), 128)
            with self.assertRaises(FileExistsError):
                prepare(source, dest)
