# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class SegmentationEntrypoints(unittest.TestCase):
    def test_host_commands_outside_repository(self):
        script = Path(__file__).resolve().parents[1] / "runtime/python/run.sh"
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "sdk-loaded"
            (Path(tmp) / "hbm_runtime.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")

            def run(*args):
                return subprocess.check_output(
                    ["bash", str(script), "--task", "segment", *args],
                    cwd=tmp, env=dict(os.environ, PYTHONPATH=tmp), text=True)

            self.assertIn("--task", run("--help"))
            models = run("--list-models").splitlines()
            self.assertEqual(len(set(models)), 20)
            for target in ("x5", "s100", "s100p", "s600"):
                result = json.loads(run("--target", target, "--variant", "x-v7.0", "--dry-run"))
                ext = ".bin" if target == "x5" else ".hbm"
                self.assertEqual(Path(result["model_path"]).parts[-2:], (target, "yolov5x-seg" + ext))
                self.assertEqual(result["artifact_status"], "download")
                custom = Path(tmp) / ("custom" + ext)
                plan = json.loads(run("--target", target, "--model-path", str(custom), "--dry-run"))
                self.assertEqual(plan["model_path"], str(custom))
                self.assertEqual(plan["artifact_status"], "manual")
            self.assertFalse(marker.exists())
