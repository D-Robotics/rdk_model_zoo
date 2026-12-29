# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check the four public model identities without opening a network connection."""

import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.xfeat.model import download


class DownloadTests(unittest.TestCase):
    def test_manifest_and_optional_images(self):
        for target in ("x5", "s100", "s100p", "s600"):
            with self.subTest(target=target), patch.object(download, "download_asset") as fetch:
                args = ["--target", target, "--output-dir", "out"]
                download.main(args)
                fetch.assert_called_once()
                model, path = fetch.call_args.args
                suffix = "bin" if target == "x5" else "hbm"
                self.assertEqual(path, Path("out") / f"xfeat_{target}.{suffix}")
                self.assertIn(f"/rdk_{target}/xfeat/{path.name}", model.url)
                self.assertRegex(model.sha256, r"^[0-9a-f]{64}$")
                fetch.reset_mock()
                download.main(args + ["--with-images"])
                self.assertEqual(fetch.call_count, 3)
                for call in fetch.call_args_list[1:]:
                    image, destination = call.args
                    self.assertEqual(image.sha256, download.IMAGES[destination.name])
                    self.assertTrue(image.url.endswith(f"/{path.stem}/v1/{destination.name}"))
