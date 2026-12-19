# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Semantic regression tests for X5 conversion, including a non-final softmax axis."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class X5LoweringTest(unittest.TestCase):
    def test_split_and_nonfinal_softmax(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from prepare_x5_onnx import convert

        def tensor(name, channels):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, channels, 3, 4])

        graph = helper.make_graph([
            helper.make_node("Softmax", ["x"], ["scores"], axis=1),
            helper.make_node("Split", ["scores", "sizes"], ["a", "b"], axis=1),
        ], "probe", [tensor("x", 4)], [tensor("a", 1), tensor("b", 3)],
            [numpy_helper.from_array(np.array([1, 3], np.int64), "sizes")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src.onnx", Path(tmp) / "dst.onnx"
            onnx.save(model, src)
            convert(src, dst)
            self.assertEqual(onnx.load(dst).opset_import[0].version, 11)
            self.assertEqual(onnx.load(src).opset_import[0].version, 17)
            with self.assertRaises(FileExistsError):
                convert(src, dst)
