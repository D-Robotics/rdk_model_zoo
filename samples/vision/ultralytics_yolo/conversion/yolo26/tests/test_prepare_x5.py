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
        from prepare_x5_onnx import convert, lower

        def tensor(name, channels):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, channels, 3, 4])

        graph = helper.make_graph([
            helper.make_node("Softmax", ["x"], ["scores"], axis=1),
            helper.make_node("Split", ["scores", "sizes"], ["a", "b"], axis=1),
        ], "probe", [tensor("x", 4)], [tensor("a", 1), tensor("b", 3)],
            [numpy_helper.from_array(np.array([1, 3], np.int64), "sizes")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        import importlib.util
        if importlib.util.find_spec("onnxruntime") is None:
            self.assertEqual([n.op_type for n in lower(model).graph.node],
                             ["Transpose", "Softmax", "Transpose", "Split"])
            return
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src.onnx", Path(tmp) / "dst.onnx"
            onnx.save(model, src)
            convert(src, dst)
            self.assertEqual(onnx.load(dst).opset_import[0].version, 11)
            self.assertEqual(onnx.load(src).opset_import[0].version, 17)
            with self.assertRaises(FileExistsError):
                convert(src, dst)

    def test_reductions_resize_and_pad(self):
        from onnx import helper as h, numpy_helper as nh
        from samples.vision.ultralytics_yolo.conversion.prepare_x5_onnx import lower
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        def probe(version, op, params, shape, **attrs):
            constants = [nh.from_array(np.asarray(p), f"p{i}")
                         for i, p in enumerate(params) if p is not None]
            names = [f"p{i}" if p is not None else "" for i, p in enumerate(params)]
            node = h.make_node(op, ["x", *names], ["y"], **attrs)
            graph = h.make_graph([node], op, [h.make_tensor_value_info("x", 1, [1, 1, 2, 2])],
                                 [h.make_tensor_value_info("y", 1, shape)], constants)
            model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=8)
            original = model.SerializeToString()
            lower(model)
            self.assertEqual(model.opset_import[0].version, 11)
            if ort:
                def run(data):
                    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
                    return session.run(None, {"x": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)})[0]
                np.testing.assert_allclose(run(original), run(model.SerializeToString()), atol=1e-6)
            return model.graph

        for version in (17, 20):
            for roi in (None, np.array([], np.float32), np.array([0]*4+[1]*4, np.float32)):
                for args in ([roi, None, [1, 1, 4, 4]], [roi, np.array([1, 1, 2, 2], np.float32)]):
                    g = probe(version, "Resize", args, [1, 1, 4, 4])
                    self.assertTrue(all(g.node[0].input))
                    self.assertEqual(g.node[0].input[1] == "p0", roi is not None)
            for noop in (0, 1):
                for params in ([], [np.array([], np.int64)]):
                    n = probe(version, "ReduceSum", params, [1, 1, 2, 2] if noop else [1]*4,
                              noop_with_empty_axes=noop).node[0]
                    self.assertEqual(n.op_type, "Identity" if noop else "ReduceSum")
                    self.assertFalse(n.attribute)
            for op in ("ReduceSum", "ReduceMean", "ReduceL2"):
                if version == 17 and op != "ReduceSum":
                    continue
                n = probe(version, op, [[-1]], [1, 1, 2, 1], noop_with_empty_axes=1).node[0]
                self.assertEqual(list(n.input), ["x"])
                self.assertEqual(h.get_attribute_value(n.attribute[0]), [-1])
        g = probe(20, "Pad", [[1, 2, 3, 4], None, [-1, 2]], [1, 1, 8, 6])
        np.testing.assert_array_equal(nh.to_array(g.initializer[0]), [0, 0, 2, 1, 0, 0, 4, 3])
        with self.assertRaises(ValueError):
            probe(18, "Identity", [], [1, 1, 2, 2])
        with self.assertRaises(ValueError):
            probe(20, "Resize", [None, None, [4, 4]], [1, 1, 4, 4], axes=[2, 3])
