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
