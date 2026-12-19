# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from samples.vision.clip.evaluator import text_parity as text


@patch.object(text, "COUNT", 2)
class TextParityTests(unittest.TestCase):
    def test_order_and_mismatch_count(self):
        tokens = np.zeros((2, 77), dtype=np.int32)
        tokens[1, 0] = 1
        vectors = np.eye(2, 512, dtype=np.float32)
        rows = text.encode(lambda x: vectors[x[:, 0]], tokens)
        result = text.compare(vectors, rows)
        self.assertEqual(result["mismatches"], 0)
        self.assertEqual(result["min_cosine"], 1)
        self.assertEqual(text.compare(vectors, rows[::-1])["mismatches"], 2)

    def test_invalid_inputs(self):
        x = np.zeros((2, 77), dtype=np.int32)
        for tokens in (x[:1], x[:, :76], x.astype(np.float32), x - 1, x + 49408):
            with self.assertRaises(ValueError):
                text.encode(lambda _: self.fail("invalid token array reached model"), tokens)
        vectors = np.eye(2, 512, dtype=np.float32)
        for rows in (vectors[:1], vectors[:, :1], vectors * 0, vectors * np.nan, vectors * 2):
            with self.assertRaises(ValueError):
                text.compare(vectors, rows)

    def test_tolerance_and_non_unit_output(self):
        ref = np.eye(2, 512, dtype=np.float32)
        changed = ref.copy()
        changed[:, 2] = [9e-5, 1.1e-4]
        self.assertEqual(text.compare(ref, changed)["mismatches"], 1)
        with self.assertRaises(ValueError):
            text.encode(lambda _: ref, np.zeros((2, 77), dtype=np.int32))


class ExternalTextTests(unittest.TestCase):
    def test_external_constant_and_corrupt_weights(self):
        import tempfile
        from pathlib import Path

        try:
            import onnx
            __import__("onnxruntime")
        except ImportError:
            self.skipTest("Requires ONNX and ONNX Runtime")
        from onnx import TensorProto, helper, numpy_helper

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "test.onnx"
            packed = Path(tmp) / "packed"
            data = np.arange(2048, dtype=np.float32).reshape(4, 512)
            nodes = [
                helper.make_node("Constant", [], ["weights"], value=numpy_helper.from_array(data)),
                helper.make_node("Gather", ["weights", "index"], ["embedding"]),
            ]
            graph = helper.make_graph(nodes, "fixture", [
                helper.make_tensor_value_info("index", TensorProto.INT32, [1])
            ], [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 512])])
            onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), model)
            text.pack(model, packed)
            predict, hashes = text.low_memory(model, packed)
            self.assertEqual(hashes["model"], text.digest(model))
            np.testing.assert_array_equal(predict(np.array([2], dtype=np.int32)), data[2:3])
            del predict
            with self.assertRaises(FileExistsError):
                text.pack(model, packed)
            (packed / "weights.bin").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                text.low_memory(model, packed)

    @patch.object(text, "COUNT", 2)
    def test_packed_check_records_hashes_and_preserves_vectors(self):
        import json
        import tempfile
        from pathlib import Path

        try:
            __import__("onnxruntime")
        except ImportError:
            self.skipTest("Requires ONNX Runtime")
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp)
            model = ref / "model.onnx"
            model.write_bytes(b"fixture")
            tokens = np.zeros((2, 77), dtype=np.int32)
            tokens[1, 0] = 1
            vectors = np.eye(2, 512, dtype=np.float32)
            np.save(ref / "tokens.npy", tokens)
            np.save(ref / "expected.npy", vectors)
            meta = dict(source=text.SOURCE, annotation=text.ANNOTATIONS,
                        tokens=text.digest(ref / "tokens.npy"), expected=text.digest(ref / "expected.npy"))
            (ref / "reference.json").write_text(json.dumps(meta))
            hashes = {"model": text.digest(model)}
            output = ref / "result"
            with patch.object(text, "low_memory", return_value=(lambda x: vectors[x[:, 0]], hashes)):
                text.check(model, ref, output, external=ref)
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["external"], hashes)
            self.assertEqual(metrics["mismatches"], 0)
            np.testing.assert_array_equal(np.load(output / "actual.npy"), vectors)
