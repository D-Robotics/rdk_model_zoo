"""Exercise the published release matrix without downloading models."""

import hashlib
import io
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import yaml

from samples.vision.yolo26_reid.model import download
from samples.vision.yolo26_reid.model.artifacts import ASSETS, describe


class PublishedModels(TestCase):
    def test_manifest_matches_every_selection(self):
        root = Path(__file__).resolve().parents[4]
        releases = {}
        for group, count in (("x5", 10), ("s", 30)):
            data = yaml.safe_load((root / "docs/release" / group / "models.yaml").read_text())
            sample = next(m for m in data["models"] if m["id"] == "yolo26_reid")
            self.assertEqual(sample["availability"], "download")
            self.assertEqual(sample["publication_status"], "assets-uploaded")
            self.assertEqual(len(sample["assets"]), count)
            for row in sample["assets"]:
                self.assertEqual(row["publication_status"], "assets-uploaded")
                releases[row["filename"]] = row
        self.assertEqual(set(releases), set(ASSETS))
        for board in download.MARCH:
            for variant in download.VARIANTS:
                path = download.model_path(board, variant)
                row = releases[f"{board}/{path.name}"]
                self.assertEqual(row["target"], board)
                self.assertEqual(row["format"], path.suffix[1:])
                self.assertEqual(describe(path), (row["url"], row["sha256"], row["size_bytes"]))
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(row["size_bytes"], 0)

    def test_verified_install_and_existing_file(self):
        data = b"fixture"
        facts = ("https://example.invalid/test", hashlib.sha256(data).hexdigest(), len(data))
        with tempfile.TemporaryDirectory() as directory, patch.object(
            download, "describe", return_value=facts
        ), patch("urllib.request.urlopen") as fetch:
            path = Path(directory) / "x5" / "fixture"
            fetch.return_value = io.BytesIO(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download.install(path)
            self.assertEqual(list(path.parent.iterdir()), [])
            fetch.return_value = io.BytesIO(data)
            download.install(path)
            download.install(path)
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download.install(path)
            self.assertEqual(path.read_bytes(), b"existing")
            self.assertEqual(fetch.call_count, 2)
