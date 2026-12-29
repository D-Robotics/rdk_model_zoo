"""Verify the offline conversion and retrieval contracts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import yaml
from samples.vision.yolo26_reid.runtime.python import cli
from samples.vision.yolo26_reid.conversion import export, prepare_calibration
from samples.vision.yolo26_reid.evaluator import eval_yolo_reid as evaluation


class Conversion(TestCase):
    def test_all_profiles(self):
        recipes = list((cli.ROOT / "conversion/ptq_yamls").glob("*/*.yaml"))
        self.assertEqual(len(recipes), 40)
        expected = {cli.model_path(t, v).stem for t in cli.MARCH for v in cli.VARIANTS}
        for recipe in recipes:
            data = yaml.safe_load(recipe.read_text())
            model = data["model_parameters"]
            expected.remove(model["output_model_file_prefix"])
            if recipe.name == "yolo26m_reid_market_bayese_448x448_nv12.yaml":
                calibration = data["calibration_parameters"]
                self.assertEqual(calibration["calibration_type"], "max")
                self.assertEqual(calibration["max_percentile"], 0.9999)
            op = 11 if recipe.parent.name == "x5" else 17
            self.assertTrue(model["onnx_model"].endswith(f"_op{op}.onnx"))
        self.assertFalse(expected)

    def test_export(self):
        subprocess.check_output([sys.executable, "-S", export.__file__, "--help"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested/out.onnx"
            source = Path(tmp) / "source.onnx"
            source.write_bytes(b"fixture")
            args = [
                "--weights",
                str(source),
                "--output",
                str(path),
                "--opset",
                "11",
                "--sha256",
            ]
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                export.main(args + ["bad"])
            with mock.patch.object(
                export, "_export", side_effect=lambda s, d, op: d.write_bytes(b"test")
            ):
                export.main(args + [evaluation.file_digest(source).hex()])
            data = json.loads((path.parent / "manifest.json").read_text())
            self.assertEqual(
                data[path.name]["sha256"], hashlib.sha256(b"test").hexdigest()
            )

    def test_lower_rejects_malformed_constant(self):
        import onnx
        from onnx import TensorProto, helper

        for attributes in ({}, {"value_float": 1.0}):
            node = helper.make_node("Constant", [], ["c"], **attributes)
            graph = helper.make_graph(
                [node, helper.make_node("Identity", ["c"], ["y"])],
                "graph",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 17)]
            )
            with self.assertRaisesRegex(ValueError, "Constant"):
                export._lower(model)

    def test_market_manifest_failure_is_retryable(self):
        def market(src, reference, stage, opset):
            reference.write_bytes(b"reference")
            stage.write_bytes(b"compiler")

        with TemporaryDirectory() as tmp, mock.patch.object(
            export, "_market", side_effect=market
        ) as convert:
            root = Path(tmp)
            source = root / "source.pt"
            source.write_bytes(b"fixture")
            output = root / "out.onnx"
            manifest = root / "manifest.json"
            args = [
                "--weights", str(source), "--output", str(output),
                "--opset", "11", "--sha256", export._sha(source),
            ]
            for invalid in ("{", "[]"):
                manifest.write_text(invalid)
                with self.assertRaises(ValueError):
                    export.main(args)
                convert.assert_not_called()
                self.assertEqual(manifest.read_text(), invalid)
                self.assertEqual(set(root.iterdir()), {source, manifest})

            manifest.write_text('{"old.onnx": {}}')
            replace = Path.replace

            def fail_commit(path, target):
                if target == manifest:
                    raise OSError("manifest commit failed")
                return replace(path, target)

            with mock.patch.object(Path, "replace", fail_commit):
                with self.assertRaisesRegex(OSError, "manifest commit"):
                    export.main(args)
            self.assertEqual(set(root.iterdir()), {source, manifest})
            self.assertEqual(manifest.read_text(), '{"old.onnx": {}}')
            export.main(args)
            self.assertEqual(output.read_bytes(), b"compiler")
            self.assertEqual((root / "out.normalized.onnx").read_bytes(), b"reference")
            self.assertEqual(set(json.loads(manifest.read_text())), {"old.onnx", output.name})

    def test_calibration_rejects_incomplete_split(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            prepare_calibration.prepare(Path(tmp), Path(tmp), Path(tmp) / "new", 32)

    def test_evaluator(self):
        tensor = evaluation.crop_tensor(np.full((8, 7, 3), 255, np.uint8))
        self.assertEqual(tensor.shape, (1, 3, 448, 448))
        self.assertTrue(np.all(tensor == 1))
        with self.assertRaises(ValueError):
            evaluation._unit(np.ones((512, 1)))
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "fake.onnx"
            model.write_bytes(b"fixture")
            args = [
                "evaluate",
                "--model",
                str(model),
                "--dataset",
                tmp,
                "--output-dir",
                tmp,
                "--backend",
                "s100",
            ]
            with self.assertRaises(ValueError):
                evaluation.main(args)
            from samples.vision.yolo26_reid.runtime.python import reid

            with (
                mock.patch.object(
                    evaluation, "records", side_effect=[[None] * 3368, [None] * 15913]
                ),
                mock.patch.object(reid, "Yolo26ReID"),
                self.assertRaises(FileExistsError),
            ):
                evaluation.main(args)

    def test_evaluator_failure_leaves_no_directory(self):
        from samples.vision.yolo26_reid.runtime.python import reid

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = cli.ROOT / "test_data/person.jpg"
            model = root / "model.hbm"
            model.write_bytes(b"fixture")
            (root / "query").mkdir()
            for index in range(100):
                (root / "query" / f"{index:04d}_c1.jpg").symlink_to(image)

            def args(output, model_path=model):
                return [
                    "parity",
                    "--model",
                    str(model_path),
                    "--cpp",
                    str(image),
                    "--dataset",
                    tmp,
                    "--output-dir",
                    str(output),
                    "--backend",
                    "s100",
                ]

            missing = root / "missing-out"
            with (
                self.assertRaises(FileNotFoundError),
                mock.patch("builtins.print"),
            ):
                evaluation.main(args(missing, root / "absent.hbm"))
            self.assertFalse(missing.exists())

            init = root / "init-out"
            with (
                mock.patch.object(
                    reid, "Yolo26ReID", side_effect=RuntimeError("load failed")
                ),
                self.assertRaisesRegex(RuntimeError, "load failed"),
            ):
                evaluation.main(args(init))
            self.assertFalse(init.exists())

            partial = root / "partial-out"
            with (
                mock.patch.object(reid, "Yolo26ReID") as model_class,
                self.assertRaisesRegex(RuntimeError, "predict failed"),
            ):
                model_class.return_value.predict.side_effect = RuntimeError(
                    "predict failed"
                )
                evaluation.main(args(partial))
            model_class.return_value.close.assert_called_once()
            self.assertFalse(partial.exists())

    def test_identical_sparse_embeddings(self):
        for count in (2, 5, 6):
            with self.subTest(count=count):
                vector = np.zeros(512)
                vector[:count] = 1 / np.sqrt(count)
                self.assertEqual(evaluation._cosine(vector, vector.copy()), 1.0)
                self.assertLessEqual(
                    evaluation._cosine(vector.astype(np.float32), vector), 1.0
                )

    def test_paired_stream(self):
        from samples.vision.yolo26_reid.runtime.python import reid

        def run_parity(offset, extra):
            image = cli.ROOT / "test_data/person.jpg"
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "query").mkdir()
                for index in range(100):
                    (root / "query" / f"{index:04d}_c1.jpg").symlink_to(image)
                args = [
                    "parity",
                    "--model",
                    str(image),
                    "--cpp",
                    str(image),
                    "--dataset",
                    tmp,
                    "--output-dir",
                    str(root / "out"),
                    "--backend",
                    "s100",
                    "--batch-size",
                    "7",
                    *extra,
                ]
                vector = np.zeros((1, 512))
                vector[0, :2] = (3, 4)
                native_vector = vector.copy()
                native_vector[0, 0] += offset
                with (
                    mock.patch.object(reid, "Yolo26ReID") as model,
                    mock.patch(
                        "subprocess.check_output",
                        return_value=json.dumps(native_vector[0].tolist()),
                    ) as native,
                    mock.patch("builtins.print"),
                ):
                    model.return_value.predict.return_value = vector
                    status = evaluation.main(args)
                    model.return_value.close.assert_called_once()
                    self.assertEqual(native.call_count, 100)
                    self.assertIn("--no-save", native.call_args.args[0])
                cpp = np.load(root / "out/cpp.npy")
                self.assertEqual(cpp.dtype, np.float64)
                self.assertEqual(np.load(root / "out/features.npy").dtype, np.float64)
                self.assertEqual(cpp.shape, (100, 512))
                np.testing.assert_allclose(
                    np.load(root / "out/features.npy"),
                    np.tile(vector / np.linalg.norm(vector), (100, 1)),
                )
                return status, json.loads((root / "out/metrics.json").read_text())

        status, metrics = run_parity(0, [])
        self.assertEqual(metrics["min_cosine"], 1.0)
        self.assertEqual(metrics["mean_cosine"], 1.0)
        self.assertEqual(status, 0)
        self.assertEqual(metrics["min_cosine_threshold"], 0.999999)
        self.assertEqual(metrics["status"], "passed")

        status, metrics = run_parity(1, [])
        self.assertEqual(status, 1)
        self.assertEqual(metrics["min_cosine_threshold"], 0.999999)
        self.assertEqual(metrics["status"], "failed")
        self.assertLess(metrics["min_cosine"], metrics["min_cosine_threshold"])
