# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check the semantic conversion boundary without downloading checkpoints."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_yolo26_sem_bpu as semantic


class SemanticExportTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.src = Path(work.name) / "source.onnx"
        self.dst = Path(work.name) / "out.onnx"

    def build(self, classes=19, mode="linear"):
        image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 64, 64])
        mask = helper.make_tensor_value_info("mask", TensorProto.UINT8, [1, 64, 64])
        weights = helper.make_tensor("w", TensorProto.FLOAT, [classes, 3, 1, 1], [1.] * (classes * 3))
        scales = helper.make_tensor("scale", TensorProto.FLOAT, [4], [1, 1, 8, 8])
        nodes = [
            helper.make_node("Conv", ["image", "w"], ["scores"], strides=[8, 8]),
            helper.make_node("Resize", ["scores", "", "scale"], ["full"], mode=mode),
            helper.make_node("ArgMax", ["full"], ["ids"], axis=1, keepdims=0),
            helper.make_node("Cast", ["ids"], ["mask"], to=TensorProto.UINT8),
        ]
        graph = helper.make_graph(nodes, "test", [image], [mask], [weights, scales])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), self.src)

    def test_classifier_output(self):
        for classes in (19, 150):
            self.build(classes)
            with patch.object(semantic, "adapt_calibration_batch8") as adapt:
                semantic.extract_logits(self.src, self.dst)
                adapt.assert_called_once()
            graph = onnx.load(self.dst).graph
            self.assertEqual([n.op_type for n in graph.node], ["Conv"])
            self.assertEqual([d.dim_value for d in graph.output[0].type.tensor_type.shape.dim],
                             [1, classes, 8, 8])

    def test_reject_unexpected_graph(self):
        for classes, mode in [(80, "linear"), (19, "nearest")]:
            self.build(classes, mode)
            with self.assertRaises(ValueError):
                semantic.extract_logits(self.src, self.dst)
            self.assertFalse(self.dst.exists())

    def test_failed_adaptation_preserves_existing_output(self):
        self.build()
        self.dst.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "Reshape"):
            semantic.extract_logits(self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), b"previous")
