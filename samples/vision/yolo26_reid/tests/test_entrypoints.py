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
                    self.assertEqual(out.count("https://model-zoo-web."), 40)
                    self.assertEqual(out.count("sha256="), 40)
                    self.assertEqual(out.count("size_bytes="), 40)
                elif args[0] == "--dry-run":
                    self.assertRegex(out, r"rdk_s100p/yolo26_reid/\S+ sha256=[a-f0-9]{64} size_bytes=\d+")
                    self.assertIn("yolo26n-reid.bpu_nashm_448x448_nv12.hbm", out)

    def test_python_existing_output_reports_error_without_traceback(self):
        result = subprocess.run(
            ["bash", ROOT / "runtime/python/run.sh", "--target", "x5", "--output", ROOT],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Output directory already exists", result.stderr)
        self.assertIn(str(ROOT), result.stderr)
        self.assertNotIn("Traceback", result.stderr)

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
            ["--resize-type", "1"],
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

    def test_launcher_conflict_messages(self):
        benchmark = subprocess.run(
            [
                "bash",
                ROOT / "runtime/cpp/run.sh",
                "--dry-run",
                "--target",
                "x5",
                "--benchmark",
                "--output",
                "out.json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(benchmark.returncode, 2)
        self.assertIn("--json", benchmark.stderr)
        self.assertNotIn("single-image", benchmark.stderr)
        single = subprocess.run(
            [
                "bash",
                ROOT / "runtime/cpp/run.sh",
                "--dry-run",
                "--target",
                "x5",
                "--output",
                "out.png",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(single.returncode, 2)
        self.assertIn(".json suffix", single.stderr)
        self.assertIn("single-image", single.stderr)

    def test_benchmark_required_uses_cli_spelling(self):
        result = subprocess.run(
            [
                "bash", ROOT / "runtime/cpp/run.sh", "--dry-run",
                "--target", "x5", "--pipeline-streams", "2",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--pipeline-streams requires --benchmark", result.stderr)
