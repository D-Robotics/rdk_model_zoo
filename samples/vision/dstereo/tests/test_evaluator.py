# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline host unit tests for the DStereo evaluator benchmark script."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from samples.vision.dstereo.evaluator import benchmark


class _FakeEstimator:
    """Minimal DStereoEstimator double returning deterministic disparity maps."""

    def __init__(self, _model_path, target, variant):
        self.target = target
        self.variant = variant
        self.calls = 0
        self.closed = False

    def predict(self, left, _right, _fx=None, _baseline=None):
        self.calls += 1
        disparity = np.full(left.shape[:2], 12.5, dtype=np.float32)
        return disparity, None

    def close(self):
        self.closed = True


class EvaluatorTests(unittest.TestCase):
    """Verify dry-run, latency aggregation, parity diff, and JSON report IO."""

    def test_latency_and_parity_helpers(self):
        stats = benchmark.compute_latency_stats([10.0, 20.0, 30.0])
        self.assertEqual(stats["runs"], 3)
        self.assertEqual(stats["median_ms"], 20.0)
        self.assertEqual(stats["median_fps"], 50.0)

        actual = np.array([[10.0, 12.0]], dtype=np.float32)
        ref = np.array([[10.0, 11.5]], dtype=np.float32)
        parity = benchmark.compute_disparity_parity(actual, ref)
        self.assertAlmostEqual(parity["max_abs_diff"], 0.5)
        self.assertAlmostEqual(parity["mean_abs_diff"], 0.25)

        with self.assertRaises(ValueError):
            benchmark.compute_latency_stats([])
        with self.assertRaises(ValueError):
            benchmark.compute_disparity_parity(actual, ref.T)

    @patch("utils.py_utils.platforms.detect_target", return_value=None)
    def test_dry_run_resolves_without_sdk(self, _mock_detect):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = benchmark.main(["--target", "s100", "--variant", "v3.1", "--dry-run"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["target"], "s100")
        self.assertEqual(payload["variant"], "v3.1")
        self.assertTrue(payload["model"].endswith("S100_DStereoV3.1.0_320x576_mix.hbm"))

    @patch("utils.py_utils.platforms.detect_target", return_value="x5")
    def test_benchmark_run_with_parity_and_json_output(self, _mock_detect):
        fake_holder: list[_FakeEstimator] = []

        def _factory(model_path, target, variant):
            inst = _FakeEstimator(model_path, target, variant)
            fake_holder.append(inst)
            return inst

        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / "ref_disp.npy"
            out_json = Path(tmp) / "bench.json"
            np.save(ref_path, np.full((720, 1280), 12.0, dtype=np.float32))

            with patch(
                "samples.vision.dstereo.runtime.python.depth.DStereoEstimator",
                side_effect=_factory,
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = benchmark.main(
                        [
                            "--target",
                            "x5",
                            "--variant",
                            "v2.7",
                            "--warmup",
                            "2",
                            "--runs",
                            "4",
                            "--compare-npy",
                            str(ref_path),
                            "--output-json",
                            str(out_json),
                        ]
                    )

            self.assertEqual(code, 0)
            self.assertEqual(fake_holder[0].calls, 6)
            self.assertTrue(fake_holder[0].closed)

            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["latency"]["runs"], 4)
            self.assertEqual(saved["input_resolution"], [1280, 720])
            self.assertAlmostEqual(saved["parity"]["max_abs_diff"], 0.5)


if __name__ == "__main__":
    unittest.main()
