"""Verify both stages, the shared X5 cover and the public performance-only catalog."""

import hashlib
import json
from pathlib import Path
import unittest

import yaml

WEB = Path(__file__).resolve().parents[2]
RELEASE = WEB / "release"
MODEL = "hand_landmark/mediapipe_hands/hand-landmark"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HandCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry = yaml.safe_load(
            (WEB / "data/vision" / (MODEL + ".yaml")).read_text()
        )
        cls.inputs = json.loads((RELEASE / "inputs.json").read_bytes())
        cls.models = {
            variant["variant_key"]: {p["platform"]: p for p in variant["platforms"]}
            for variant in cls.entry["variants"]
        }

    def test_x5_cover(self):
        path = RELEASE / self.inputs["models"][MODEL]["cover"]
        receipt = json.loads(path.with_name("receipt.json").read_bytes())
        for name, expected in receipt["sha256"].items():
            self.assertEqual(sha(path.with_name(name)), expected)
        self.assertEqual(path.read_bytes()[8:12], b"WEBP")
        self.assertEqual(receipt["dimensions"], [1672, 941])
        self.assertEqual(receipt["platform"], "x5")
        for stage in ("palm", "landmark"):
            self.assertEqual(
                receipt["models"][stage], self.models[stage]["x5"]["artifact"]["sha256"]
            )
        hands = json.loads(path.with_name("hands.json").read_bytes())
        self.assertEqual(sorted(h["label"] for h in hands), ["Left", "Right"])
        self.assertTrue(all(len(h["landmarks"]) == 21 for h in hands))

    def test_matched_performance_and_reports(self):
        targets = {"x5", "s100", "s100p", "s600"}
        self.assertEqual(self.entry["license"]["scope"], "model")
        self.assertEqual(set(self.models), {"palm", "landmark"})
        for stage, boards in self.models.items():
            self.assertEqual(set(boards), targets)
            for target, profile in boards.items():
                with self.subTest(stage=stage, target=target):
                    self.assertEqual(profile["status"], "converted")
                    self.assertNotIn("accuracy", profile)
                    self.assertIn(f"--target {target} ", profile["download_command"])
                    ext = "bin" if target == "x5" else "hbm"
                    filename = f"mediapipe_{stage}_{target}.{ext}"
                    self.assertEqual(profile["artifact"]["name"], filename)
                    self.assertTrue(profile["artifact"]["url"].endswith("/" + filename))
                    self.assertIn("--with-image", profile["download_command"])
                    self.assertNotIn("sha256sum", profile["download_command"])
                    for flag in ("--palm-model", "--landmark-model"):
                        self.assertIn(flag, profile["runtime_command"])
                    record = self.inputs["releases"][
                        f"{MODEL}/stage{1 if stage == 'palm' else 2}-{stage}/{target}"
                    ]
                    path = RELEASE / record["oe_data"]
                    self.assertEqual(sha(path), record["oe_data_sha256"])
                    self.assertEqual(
                        json.loads(path.read_bytes())["provenance"]["artifact_sha256"],
                        profile["artifact"]["sha256"],
                    )
                    perf = profile["performance"]
                    self.assertEqual(
                        [r["threads"] for r in perf["measurements"]], [1, 2]
                    )
                    self.assertEqual(
                        [r["timed_frames"] for r in perf["end_to_end"]], [100, 200]
                    )
                    palm = self.models["palm"][target]
                    self.assertEqual(
                        perf["end_to_end"], palm["performance"]["end_to_end"]
                    )
                    for member in self.models.values():
                        digest = member[target]["artifact"]["sha256"]
                        self.assertIn(digest[:12], perf["review"]["equivalence_url"])
