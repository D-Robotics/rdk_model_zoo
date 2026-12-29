"""Check the published pair without accessing OSS."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.hand_landmark.model.download import EXAMPLE, main, pair
from utils.py_utils.assets import download_asset


class Download(unittest.TestCase):
    def test_pairs(self):
        hashes = set()
        for target in ("x5", "s100", "s100p", "s600"):
            assets = pair(target)
            self.assertEqual({p.parent.name for p in assets}, {"palm", "landmark"})
            for path, asset in assets.items():
                self.assertEqual(path.parts[0], target)
                self.assertEqual(path.suffix, ".bin" if target == "x5" else ".hbm")
                self.assertIn(f"/rdk_{target}/hand_landmark/", asset.url)
                self.assertTrue(
                    asset.url.endswith(f"/mediapipe_{path.stem}_{target}{path.suffix}")
                )
                self.assertRegex(asset.sha256, r"^[0-9a-f]{64}$")
                hashes.add(asset.sha256)
        self.assertEqual(len(hashes), 8)

    def test_example_is_optional(self):
        for flag in ([], ["--with-image"]):
            argv = ["download.py", "--target", "x5", "--output-dir", "out", *flag]
            with patch("sys.argv", argv), patch(
                "samples.vision.hand_landmark.model.download.download_asset"
            ) as download, patch("builtins.print"):
                main()
                self.assertEqual(download.call_count, 2 + len(flag))
                if flag:
                    download.assert_called_with(EXAMPLE, Path("out/hand.jpg"))

    def test_preserves_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "urllib.request.urlopen"
        ) as get:
            dest = Path(tmp) / "palm.bin"
            dest.write_bytes(b"local")
            with self.assertRaises(ValueError):
                download_asset(next(iter(pair("x5").values())), dest)
            get.assert_not_called()
            self.assertEqual(dest.read_bytes(), b"local")
