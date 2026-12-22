"""CLI discovery runs without board SDKs."""

from unittest import TestCase
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Entry(TestCase):
    def test_scripts(self):
        for script in (
            "model/download.sh",
            "model/download_model.sh",
            "runtime/python/run.sh",
            "runtime/cpp/run.sh",
        ):
            for args in (
                ["--help"],
                ["--list-models"],
                ["--dry-run", "--target", "s100p"],
            ):
                out = subprocess.check_output(["bash", ROOT / script, *args], text=True)
                if args[0] == "--list-models":
                    self.assertEqual(out.count("manual"), 20)
                elif args[0] == "--dry-run":
                    self.assertIn("yolo26n-sem-ade20k.bpu_nashm_640x640_nv12.hbm", out)

    def test_bad_target(self):
        self.assertNotEqual(
            subprocess.call(
                ["bash", ROOT / "runtime/python/run.sh", "--target", "bad"],
                stderr=subprocess.DEVNULL,
            ),
            0,
        )

    def test_no_implicit_native_overrides(self):
        for args in (
            ["--pipeline-streams", "3"],
            ["--runs", "0"],
            ["--warmup", "1", "--warmup", "2"],
            ["--output", "out.png"],
        ):
            process = subprocess.run(
                [
                    "bash",
                    ROOT / "runtime/cpp/run.sh",
                    "--dry-run",
                    "--target",
                    "x5",
                    "--benchmark",
                    *args,
                ],
                capture_output=True,
            )
            self.assertEqual(process.returncode, 2)
