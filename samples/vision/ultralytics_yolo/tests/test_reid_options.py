# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import unittest

from samples.vision.ultralytics_yolo.evaluator.eval_yolo_reid import parse_args


class ReIDOptionsTest(unittest.TestCase):
    base = ["--dataset", "data", "--model", "model", "--output-dir", "results"]

    def test_cpu_threads(self):
        self.assertEqual(parse_args(self.base + ["--ort-threads", "1"]).ort_threads, 1)
        self.assertIsNone(parse_args(self.base + ["--backend", "x5"]).ort_threads)

    def test_invalid_thread_options(self):
        for backend, threads in (("onnx", "0"), ("onnx", "-1"), ("x5", "1"), ("s600", "2")):
            with self.subTest(backend=backend, threads=threads), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_args(self.base + ["--backend", backend, "--ort-threads", threads])
                self.assertEqual(error.exception.code, 2)

    def test_incomplete_split_reports_actual_counts_before_inference(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch

        from samples.vision.ultralytics_yolo.evaluator import eval_yolo_reid

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("query", "bounding_box_test"):
                (root / split).mkdir()
                (root / split / "0001_c1_01.jpg").touch()
            (root / "bounding_box_test" / "-1_c2_02.jpg").touch()
            output = root / "results"
            options = parse_args(["--dataset", tmp, "--model", "unused", "--output-dir", str(output)])
            with patch.object(eval_yolo_reid, "parse_args", return_value=options):
                with self.assertRaisesRegex(ValueError, "3368 query and 15913 valid gallery images, got 1 and 1"):
                    eval_yolo_reid.main()
            self.assertFalse(output.exists())

    def test_rejects_wrong_embedding_width_before_capture(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from samples.vision.ultralytics_yolo.evaluator import eval_yolo_reid

        runtime = Mock()
        session = runtime.InferenceSession.return_value
        session.get_inputs.return_value = [SimpleNamespace(name="input")]
        session.get_outputs.return_value = [SimpleNamespace(shape=[1, 256])]
        with patch.dict("sys.modules", {"onnxruntime": runtime}), \
                patch.object(eval_yolo_reid, "parse_args", return_value=parse_args(self.base)), \
                patch.object(eval_yolo_reid, "records", side_effect=[range(3368), range(15913)]):
            with self.assertRaisesRegex(ValueError, "512-dimensional"):
                eval_yolo_reid.main()
        session.run.assert_not_called()
