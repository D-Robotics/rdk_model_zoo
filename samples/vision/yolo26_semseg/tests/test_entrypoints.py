# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI discovery runs without board SDKs."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
import subprocess
import tempfile
from pathlib import Path

from samples.vision.yolo26_semseg.model import artifacts, download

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
                if args[0] == "--help" and script == "runtime/cpp/run.sh":
                    self.assertNotIn("--runtime-source-sha256", out)
                    self.assertNotIn("--executable-sha256", out)
                elif args[0] == "--list-models":
                    self.assertEqual(out.count("https://model-zoo-web."), 20)
                    self.assertEqual(out.count("sha256="), 20)
                    self.assertEqual(out.count("size_bytes="), 20)
                elif args[0] == "--dry-run":
                    self.assertIn("yolo26n-sem-ade20k.bpu_nashm_640x640_nv12.hbm", out)
                    if script.startswith("model/"):
                        self.assertRegex(
                            out,
                            r"rdk_s100p/yolo26_semseg/\S+ sha256=[a-f0-9]{64} size_bytes=\d+",
                        )

        # An existing directory fails before attempting to open a board session.
        process = subprocess.run(
            ["bash", ROOT / "runtime/python/run.sh", "--target", "x5", "--output", ROOT],
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 1)
        self.assertIn("Output already exists", process.stderr)
        self.assertNotIn("Traceback", process.stderr)

    def test_rejects_incomplete_manifest(self):
        path = Path("x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin")
        record = artifacts.published_asset(path)
        for change in (dict(size_bytes=None), dict(size_bytes=0), dict(sha256=""), dict(url="")):
            with self.subTest(change=change), patch.object(
                artifacts, "resolve_asset", return_value=replace(record, **change)
            ):
                with self.assertRaisesRegex(ValueError, "Incomplete release manifest"):
                    artifacts.published_asset(path)

    def test_install_checks_size_and_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = (
                Path(directory)
                / "x5"
                / "yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin"
            )
            record = artifacts.published_asset(dest)
            url, digest, size = record.url, record.sha256, record.size_bytes

            def fake_fetch(asset, path):
                self.assertEqual(asset.url, url)
                self.assertEqual(asset.sha256, digest)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x" * size)
                return digest

            with patch.object(download, "download_asset", side_effect=fake_fetch):
                download.install(dest)
            self.assertEqual(dest.stat().st_size, size)

            def short_fetch(asset, path):
                path.write_bytes(b"short")
                return digest

            with patch.object(download, "download_asset", side_effect=short_fetch):
                with self.assertRaises(ValueError):
                    download.install(dest)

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
