# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    onnx = None


@unittest.skipIf(onnx is None, "ONNX export dependencies required")
class LowerNormTest(unittest.TestCase):
    def test_layer_norm_and_squeeze(self):
        from onnx import helper as h, numpy_helper as nh
        from samples.vision.ultralytics_yolo.conversion.prepare_x5_onnx import lower
        rng = np.random.default_rng(15)
        for axis in (2, -2):
            dims = [1, 3, 8]
            weights = dims[axis:]
            graph = h.make_graph([
                h.make_node("LayerNormalization", ["x", "s", "b"], ["norm"], axis=axis, epsilon=1e-6),
                h.make_node("Squeeze", ["norm", "axes"], ["out"]),
            ], "norm", [h.make_tensor_value_info("x", 1, dims)],
                [h.make_tensor_value_info("out", 1, dims[1:])],
                [nh.from_array(rng.random(weights, dtype=np.float32), name) for name in ("s", "b")]
                + [nh.from_array(np.array([0], np.int64), "axes")])
            model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
            x = rng.random(dims, dtype=np.float32)

            def run():
                session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                return session.run(None, {"x": x})[0]

            expected = run()
            lower(model)
            self.assertEqual(model.opset_import[0].version, 11)
            np.testing.assert_allclose(run(), expected, atol=1e-5)
