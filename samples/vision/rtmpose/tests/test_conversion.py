# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check compiler settings without requiring a toolchain."""

from pathlib import Path
import unittest
from unittest.mock import patch
import onnx
from samples.vision.rtmpose.conversion.compile import recipe
from samples.vision.rtmpose.runtime.python.cli import MARCH, PROFILES


class Recipes(unittest.TestCase):
    def test_precision_scope(self):
        nodes = [
            onnx.helper.make_node("MatMul", ["x", "w"], ["y"], name=n)
            for n in ("/backbone/MatMul", "/head/gau/uv/MatMul", "/head/cls_x/MatMul")
        ]
        model = onnx.helper.make_model(onnx.helper.make_graph(nodes, "fixture", [], []))
        with patch("onnx.load", return_value=model):
            for target, march in MARCH.items():
                for variant, (w, h, _) in PROFILES.items():
                    with self.subTest(target=target, variant=variant):
                        args = (Path("model.onnx"), target, variant, Path("out"))
                        base = recipe(*args, False)
                        self.assertEqual(base["model_parameters"]["march"], march)
                        self.assertEqual(
                            base["input_parameters"]["input_shape"], f"1x3x{h}x{w}"
                        )
                        self.assertNotIn("int16", str(base))
                        mixed = recipe(*args, True)
                        overrides = (
                            mixed["model_parameters"]["node_info"]
                            if target == "x5"
                            else mixed["calibration_parameters"]["quant_config"][
                                "node_config"
                            ]
                        )
                        self.assertEqual(set(overrides), {n.name for n in nodes[1:]})
                        self.assertTrue(
                            all(
                                list(v.values()) == ["int16"]
                                for v in overrides.values()
                            )
                        )

    def test_activation_int16(self):
        nodes = [
            onnx.helper.make_node(op, [x, weight], [name], name=name)
            for name, op, x, weight in [
                ("entry", "Conv", "image", "w"),
                ("stem", "Conv", "entry", "w"),
                ("proj", "MatMul", "stem", "w"),
                ("dynamic", "MatMul", "stem", "proj"),
            ]
        ]
        w = onnx.helper.make_tensor("w", onnx.TensorProto.FLOAT, [1], [1.0])
        model = onnx.helper.make_model(
            onnx.helper.make_graph(nodes, "fixture", [], [], [w])
        )
        with patch("onnx.load", return_value=model):
            for target in MARCH:
                with self.subTest(target=target):
                    args = (Path("model.onnx"), target, "body-17", Path("out"))
                    with self.assertRaises(ValueError):
                        recipe(*args, True, True)
                    config = recipe(*args, False, True)
                    cal = config["calibration_parameters"]
                    self.assertEqual(cal["max_percentile"], 1.0)
                    if target == "x5":
                        whole = recipe(
                            args[0], target, "wholebody-133", args[3], False, True
                        )
                        self.assertEqual(
                            whole["calibration_parameters"]["max_percentile"], 0.99999
                        )
                        self.assertEqual(
                            config["model_parameters"]["node_info"],
                            {n: {"InputType0": "int16"} for n in ("stem", "proj")},
                        )
                    else:
                        self.assertEqual(
                            cal["quant_config"],
                            {"model_config": {"all_node_type": "int16"}},
                        )
