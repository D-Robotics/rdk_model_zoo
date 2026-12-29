# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""SDK-free entrypoint checks for arbitrary working directories."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


_MAIN = (
    Path(__file__).resolve().parents[1]
    / "runtime"
    / "python"
    / "main.py"
)


class MainTests(unittest.TestCase):
    def _run(self, *arguments: str):
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as current_directory:
            return subprocess.run(
                [sys.executable, str(_MAIN), *arguments],
                cwd=current_directory,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_help_is_available_without_runtime_modules(self):
        result = self._run("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--det-asset-id", result.stdout)
        self.assertIn("--prepare", result.stdout)

    def test_list_and_dry_run_are_sdk_free(self):
        listed = self._run("--list-models", "--target", "auto")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertIn("x5:paddleocr:", listed.stdout)
        self.assertIn("s:paddle_ocr:", listed.stdout)

        dry = self._run("--dry-run", "--target", "x5")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("No model is downloaded", dry.stdout)
        self.assertIn("en_PP-OCRv3_det_infer-deploy_640x640_nv12", dry.stdout)

    def test_new_s_target_default_is_the_audited_v3_pair(self):
        for target in ("s100p", "s600"):
            result = self._run("--dry-run", "--target", target)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ppocrv3_en_det_640x640_", result.stdout)
            self.assertIn("ppocrv3_en_rec_48x320_", result.stdout)

    def test_execution_auto_resolves_detected_target_before_default_pair(self):
        from unittest.mock import patch

        from samples.vision.paddle_ocr.runtime.python import cli

        args = cli.build_parser().parse_args(["--target", "auto"])
        with patch(
            "utils.py_utils.platforms.resolve_target", return_value="x5"
        ) as resolve_target:
            pair = cli.resolve_pair_from_args(args, for_execution=True)
        self.assertEqual(pair.target, "x5")
        resolve_target.assert_called_once_with("auto")

    def test_download_script_reuses_local_pair_from_another_directory(self):
        from samples.vision.paddle_ocr.runtime.python.cli import resolve_pair

        script = _MAIN.parents[2] / "model" / "download.sh"
        pair = resolve_pair("x5")
        with tempfile.TemporaryDirectory() as directory:
            # Existing files exercise the shared downloader without network access.
            paths = [Path(directory) / reference.split(":")[-1] for reference in pair.asset_ids]
            for path in paths:
                path.write_bytes(b"local model fixture")
            result = subprocess.run(
                [
                    str(script), "--target", "x5",
                    "--det-asset-id", pair.detector_asset,
                    "--rec-asset-id", pair.recognizer_asset,
                    "--model-dir", directory,
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            prepared = json.loads(result.stdout)["prepared"]
            self.assertEqual([item["path"] for item in prepared], list(map(str, paths)))
            self.assertEqual([item["asset_id"] for item in prepared], list(pair.asset_ids))

    def test_prepare_rejects_destination_collision_after_model_dir_rewrite(self):
        from samples.vision.paddle_ocr.runtime.python import cli
        from samples.vision.paddle_ocr.runtime.python.cli import BindingError

        args = cli.build_parser().parse_args(
            [
                "--prepare",
                "--target",
                "x5",
                "--det-asset-id",
                "x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin",
                "--rec-asset-id",
                "x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin",
                "--det-model-path",
                "det.bin",
                "--rec-model-path",
                "det.bin",
                "--model-dir",
                "collision-test",
            ]
        )
        with self.assertRaises(BindingError):
            cli.run_prepare(args)


if __name__ == "__main__":
    unittest.main()
