"""XFeat release identities and paired HPatches acceptance."""

import copy
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import yaml

WEB = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("xfeat_catalog", WEB / "scripts/build_catalog.py")
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)


class XFeatCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        record = yaml.safe_load((WEB / "data/vision/xfeat/xfeat/feature-matching.yaml").read_text())
        cls.rows = {row["platform"]: row for row in record["variants"][0]["platforms"]}

    def test_platforms_and_reports(self):
        self.assertEqual(set(self.rows), {"x5", "s100", "s100p", "s600"})
        for target, row in self.rows.items():
            artifact = row["artifact"]
            suffix = "bin" if target == "x5" else "hbm"
            self.assertTrue(artifact["url"].endswith(f"/rdk_{target}/xfeat/xfeat_{target}.{suffix}"))
            self.assertEqual(row["conversion"]["opset"], 11 if target == "x5" else 17)
            report = json.loads((WEB / f"release/reports/xfeat_{target}-oe-data.json").read_text())
            self.assertEqual(report["provenance"]["artifact_sha256"], artifact["sha256"])
            self.assertEqual(report["target"]["platform"], target)
            self.assertEqual([m["threads"] for m in row["performance"]["measurements"]], [1, 2])
            self.assertEqual([m["pipeline_streams"] for m in row["performance"]["end_to_end"]], [1, 2])
            catalog.validate_accuracy(row["accuracy"], "feature-matching", target)

    def test_require_all_metrics_and_full_dataset(self):
        accuracy = self.rows["x5"]["accuracy"]
        self.assertEqual(len(accuracy["float_onnx"]), 5)
        for key, reference in accuracy["float_onnx"].items():
            bad = copy.deepcopy(accuracy)
            bad["runtime"][key] = reference - 0.021
            with self.assertRaisesRegex(catalog.CatalogError, "disagrees"):
                catalog.validate_accuracy(bad, "feature-matching", key)
            del bad["runtime"][key]
            with self.assertRaisesRegex(catalog.CatalogError, key):
                catalog.validate_accuracy(bad, "feature-matching", key)
        with self.assertRaisesRegex(catalog.CatalogError, "696"):
            catalog.validate_accuracy(dict(accuracy, images=6), "feature-matching", "subset")

    def test_cover_identity(self):
        assets = WEB / "release/assets"
        receipt = json.loads((assets / "xfeat.json").read_text())
        self.assertEqual(receipt["cover_sha256"], hashlib.sha256((assets / "xfeat.webp").read_bytes()).hexdigest())
        self.assertEqual(receipt["model_sha256"], self.rows["s100"]["artifact"]["sha256"])
        self.assertGreaterEqual(receipt["displayed"], 4)
        self.assertLessEqual(receipt["displayed"], len(receipt["inliers"]))
