# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""SDK-free CLI and result delivery tests."""

import unittest
import tempfile
import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from samples.vision.dstereo.runtime.python import cli


class CLI(unittest.TestCase):
    """Verify supported selections and numeric files."""

    @patch("utils.py_utils.platforms.detect_target", return_value=None)
    def test_matrix(self, _):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.parse_args(["--list-models"])
            self.assertEqual(len(json.loads(out.getvalue())), 5)
            for row in cli.MODELS:
                self.assertIsNone(
                    cli.parse_args(
                        [
                            "--dry-run",
                            "--target",
                            row["target"],
                            "--variant",
                            row["variant"],
                        ]
                    )
                )
        for target, version in [
            ("auto", "v2.7"),
            ("s100p", "v2.7"),
            ("x5", "v3.1"),
            ("x5", "v2.4"),
            ("s100", "v2.7"),
            ("s600", "v2.7"),
            ("s100", "v3.2"),
            ("xyz", "v2.7"),
        ]:
            with self.assertRaises(ValueError):
                cli.select_model(target, version)
        with self.assertRaises(ValueError):
            cli.select_model("x5", "v2.7", "a.hbm")
        with self.assertRaises(ValueError):
            cli.parse_args(["--fx", "3", "--target", "x5"])

    @patch("utils.py_utils.platforms.detect_target", return_value="s600")
    def test_mismatch(self, _):
        with self.assertRaises(ValueError):
            cli.select_model("s100", "v2.7")

    @patch("utils.py_utils.platforms.detect_target", return_value="x5")
    def test_save(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            a = cli.parse_args(
                [
                    "--output-dir",
                    tmp,
                    "--model",
                    str(path / "m.bin"),
                    "--fx",
                    "1",
                    "--baseline",
                    "1",
                ]
            )
            a.model.write_bytes(b"dstereo-model")
            d = np.array([[0, 1, 100]], np.float32)
            with patch.object(Path, "read_bytes", side_effect=AssertionError("must stream hash")):
                cli.save_results(a, d, d)
            np.testing.assert_array_equal(np.load(path / "depth_m.npy"), d)
            np.testing.assert_array_equal(
                cv2.imread(str(path / "depth_mm.png"), -1), [[0, 1000, 65535]]
            )
            saved_report = json.loads((path / "report.json").read_text())
            self.assertEqual(saved_report["target"], "x5")
            self.assertEqual(saved_report["sha256"], cli.sha256_file(a.model))
            a.fx = a.baseline = None
            cli.save_results(a, d, None)
            for name in ("depth_m.npy", "depth_mm.png"):
                self.assertFalse((path / name).exists())
            report = json.loads((path / "report.json").read_text())
            for key in ("fx", "baseline"):
                self.assertIsNone(report[key])

    def test_parser_export(self):
        from samples.vision.dstereo.runtime.python import main

        self.assertIs(main.build_parser, cli.build_parser)
