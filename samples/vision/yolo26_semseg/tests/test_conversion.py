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

from samples.vision.yolo26_semseg.conversion import export as semantic


class SemanticExportTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.src = Path(work.name) / "source.onnx"
        self.dst = Path(work.name) / "out.onnx"

    def build(self, classes=150, mode="linear"):
        image = helper.make_tensor_value_info(
            "image", TensorProto.FLOAT, [1, 3, 640, 640]
        )
        mask = helper.make_tensor_value_info("mask", TensorProto.UINT8, [1, 640, 640])
        weights = helper.make_tensor(
            "w", TensorProto.FLOAT, [classes, 3, 1, 1], [1.0] * (classes * 3)
        )
        scales = helper.make_tensor("scale", TensorProto.FLOAT, [4], [1, 1, 8, 8])
        nodes = [
            helper.make_node("Conv", ["image", "w"], ["scores"], strides=[8, 8]),
            helper.make_node("Resize", ["scores", "", "scale"], ["full"], mode=mode),
            helper.make_node("ArgMax", ["full"], ["ids"], axis=1, keepdims=0),
            helper.make_node("Cast", ["ids"], ["mask"], to=TensorProto.UINT8),
        ]
        graph = helper.make_graph(nodes, "test", [image], [mask], [weights, scales])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        helper.set_model_props(model, {"names": "labels", "version": "1"})
        onnx.save(model, self.src)

    def test_classifier_output(self):
        self.build()
        model = onnx.load(self.src)
        model.graph.initializer.append(
            helper.make_tensor("shape", TensorProto.INT64, [4], [1, 3, 640, 640])
        )
        model.graph.node[0].input[0] = "reshaped"
        model.graph.node.insert(
            0,
            helper.make_node(
                "Reshape", ["image", "shape"], ["reshaped"], name="/model/attn/Reshape"
            ),
        )
        onnx.save(model, self.src)
        dst = self.dst.parent / "nested" / self.dst.name
        semantic.extract_logits(self.src, dst)
        result = onnx.load(dst)
        self.assertEqual(
            {p.key: p.value for p in result.metadata_props},
            {"names": "labels", "version": "1"},
        )
        graph = result.graph
        self.assertEqual([n.op_type for n in graph.node], ["Reshape", "Conv"])
        shape = next(x for x in graph.initializer if x.name == "shape")
        self.assertEqual(onnx.numpy_helper.to_array(shape).tolist(), [-1, 3, 640, 640])
        self.assertEqual(
            [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim],
            [1, 150, 80, 80],
        )

    def test_missing_shape(self):
        self.build()
        with (
            patch.object(
                onnx.shape_inference, "infer_shapes", side_effect=lambda model: model
            ),
            self.assertRaisesRegex(ValueError, "Missing classifier"),
        ):
            semantic.extract_logits(self.src, self.dst)

    def test_checksum_before_import(self):
        import subprocess

        self.src.write_bytes(b"fixture")
        process = subprocess.run(
            [
                sys.executable,
                semantic.__file__,
                "--weights",
                str(self.src),
                "--output",
                str(self.dst),
                "--sha256",
                "0" * 64,
                "--opset",
                "11",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 2)
        self.assertIn("SHA-256 mismatch", process.stderr)
        self.assertFalse(self.dst.exists())

    def test_destination_before_checkpoint(self):
        self.dst.touch()
        for output in (self.dst, self.dst / "bad.onnx"):
            with (
                patch.object(sys, "argv", ["export", "--weights", str(self.src),
                             "--output", str(output), "--sha256", "0"*64, "--opset", "11"]),
                patch.object(semantic.shutil, "copyfile") as copy,
                self.assertRaises(SystemExit),
            ):
                semantic.main()
            copy.assert_not_called()

    def test_reject_unexpected_graph(self):
        for classes, mode in [(80, "linear"), (150, "nearest")]:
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


class Recipes(unittest.TestCase):
    def test_all_profiles(self):
        import yaml
        from samples.vision.yolo26_semseg.runtime.python.cli import MARCH, model_path

        folder = Path(__file__).resolve().parents[1] / "conversion/ptq_yamls"
        files = list(folder.glob("*/*.yaml"))
        self.assertEqual(len(files), 20)
        expected = {model_path(t, v).stem for t in MARCH for v in "nsmlx"}
        for file in files:
            cfg = yaml.safe_load(file.read_text())
            params = cfg["model_parameters"]
            prefix = params["output_model_file_prefix"]
            expected.remove(prefix)
            self.assertIn(params["march"].replace("-", ""), prefix)
            x5 = file.parent.name == "x5"
            calibration = cfg["calibration_parameters"]
            self.assertEqual(calibration["calibration_type"], "default")
            self.assertNotIn("max_percentile", calibration)
            self.assertEqual(calibration.get("optimization"),
                             "set_Softmax_input_int8,set_Softmax_output_int8" if x5 else None)
            self.assertEqual(cfg["compiler_parameters"]["optimize_level"], "O3" if x5 else "O2")
            self.assertEqual(cfg["input_parameters"]["input_type_rt"], "nv12")
            self.assertEqual(params["march"] == "bayes-e", x5)
            self.assertTrue(
                params["onnx_model"].endswith(
                    "_op11.onnx" if file.parent.name == "x5" else "_op17.onnx"
                )
            )
        self.assertFalse(expected)

    def test_overlap(self):
        from samples.vision.yolo26_semseg.conversion.prepare_calibration import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.jpg").write_bytes(b"fixture")
            with patch.object(Path, "open", side_effect=AssertionError):
                with self.assertRaises(FileExistsError):
                    prepare(root, root, root, 1)
                with self.assertRaises(ValueError):
                    prepare(root, root, root / "out", 1)
            with (
                patch.object(Path, "glob", return_value=[root / "sample.jpg"] * 2000),
                patch.object(Path, "read_bytes", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "overlap"),
            ):
                prepare(root, root, root / "out", 1)
