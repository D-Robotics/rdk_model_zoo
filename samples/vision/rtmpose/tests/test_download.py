# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify S-series artifact selection without network access."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.rtmpose.model import download
from samples.vision.rtmpose.runtime.python.cli import PROFILES
from utils.py_utils.assets import list_assets


class Download(unittest.TestCase):
    def test_matrix(self):
        assets = list_assets("s", "rtmpose")
        self.assertEqual(len(assets), 9)
        for target in ("s100", "s100p", "s600"):
            for variant in PROFILES:
                filename = f"rtmpose_{variant.replace('-', '_')}_{target}.hbm"
                with self.subTest(target=target, variant=variant), patch.object(
                    download, "download_asset"
                ) as fetch, contextlib.redirect_stdout(io.StringIO()):
                    download.main(
                        [
                            "--target",
                            target,
                            "--variant",
                            variant,
                            "--output-dir",
                            "out",
                        ]
                    )
                    asset, dest = fetch.call_args.args
                    self.assertEqual(dest, Path("out") / filename)
                    self.assertEqual(asset.filename, filename)
                    self.assertRegex(asset.sha256, "^[a-f0-9]{64}$")
                    self.assertTrue(
                        asset.url.endswith(f"/rdk_{target}/rtmpose/{filename}")
                    )

    def test_conflicting_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "rtmpose_body_17_s100.hbm"
            file.write_bytes(b"wrong content")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download.main(
                    ["--target", "s100", "--variant", "body-17", "--output-dir", tmp]
                )
            self.assertEqual(file.read_bytes(), b"wrong content")
