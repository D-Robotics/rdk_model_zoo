"""Check the published pair without accessing OSS."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.hand_landmark.model.download import pair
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
                    asset.url.endswith(f"_{target}_v2_{asset.sha256[:12]}{path.suffix}")
                )
                hashes.add(asset.sha256)
        self.assertEqual(len(hashes), 8)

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
