"""Offline checks for the local hand review and its evidence boundaries."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "hand_landmark_preview.py"
SPEC = importlib.util.spec_from_file_location("hand_review", SCRIPT)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


class HandReviewTest(unittest.TestCase):
    def test_rejects_bad_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "evidence"
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                review.checked(file, "0" * 64)

    def test_protects_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dist-pending-review"
            folder.mkdir()
            data = folder / "data.js"
            payload = (
                "window.MODEL_DATA = "
                + json.dumps({"catalog": {"status": "published"}})
                + ";"
            )
            data.write_text(payload)
            with self.assertRaisesRegex(ValueError, "isolated"):
                review.attach(folder, {}, {}, "", "")
            self.assertEqual(data.read_text(), payload)

    def test_cover_projects_both_hands(self):
        hands = [
            dict(label=side, landmarks=[[i, 2 * i, 0] for i in range(21)])
            for side in ("Left", "Right")
        ]
        svg = review.cover("", hands)
        self.assertEqual(svg.count("<circle "), 42)
        self.assertEqual(svg.count("<polyline "), 12)
        self.assertIn('cx="20.00" cy="40.00"', svg)
