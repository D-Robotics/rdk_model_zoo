"""RTMPose catalog, release identity and per-hand acceptance checks."""
import copy
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import yaml

WEB = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("rtmpose_catalog", WEB / "scripts/build_catalog.py")
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)


class RTMPoseCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = yaml.safe_load((WEB / "data/vision/rtmpose/rtmpose/pose.yaml").read_text())
        cls.variants = {v["size"]: v for v in cls.record["variants"]}

    def test_model_report_bindings(self):
        inputs = json.loads((WEB / "release/inputs.json").read_text())
        self.assertEqual(set(self.variants), {"body-17", "hand-21", "wholebody-133"})
        for variant, spec in self.variants.items():
            self.assertEqual(len(spec["platforms"]), 3)
            self.assertEqual({x["platform"] for x in spec["platforms"]}, {"s100", "s100p", "s600"})
            for row in spec["platforms"]:
                target = row["platform"]
                release_id = f"{self.record['id']}/{variant}/{target}"
                report = WEB / "release" / inputs["releases"][release_id]["oe_data"]
                data = json.loads(report.read_text())
                self.assertEqual(data["provenance"]["artifact_sha256"], row["artifact"]["sha256"])
                self.assertEqual(data["target"]["platform"], target)
                filename = f"rtmpose_{variant.replace('-', '_')}_{target}.hbm"
                self.assertEqual(row["artifact"]["url"],
                                 f"https://model-zoo-web.oss-cn-beijing.aliyuncs.com/rdk_{target}/rtmpose/{filename}")
                self.assertIn(f"--variant {variant}", row["runtime_command"])
                self.assertIn(f"--target {target}", row["runtime_command"])
                self.assertEqual(row["accuracy"]["evaluation_scope"], "coco_wholebody_gt_" + variant.split("-")[0])
                catalog.validate_accuracy(row["accuracy"], "pose", release_id)

    def test_each_hand_must_pass(self):
        for side in ("left", "right"):
            acc = copy.deepcopy(self.variants["hand-21"]["platforms"][0]["accuracy"])
            field = f"keypoints_{side}hand_ap"
            acc["runtime"][field] = acc["float_onnx"][field] - 0.011
            with self.assertRaisesRegex(catalog.CatalogError, "disagrees"):
                catalog.validate_accuracy(acc, "pose", "hand")
            del acc["runtime"][field]
            with self.assertRaisesRegex(catalog.CatalogError, field):
                catalog.validate_accuracy(acc, "pose", "hand")

    def test_cover(self):
        assets = WEB / "release/assets"
        receipt = json.loads((assets / "rtmpose.json").read_text())
        self.assertEqual(receipt["cover_sha256"], hashlib.sha256((assets / "rtmpose.webp").read_bytes()).hexdigest())
        self.assertEqual(receipt["source_sha256"], hashlib.sha256((WEB / receipt["source"]).read_bytes()).hexdigest())
        self.assertEqual(len(receipt["points"]), 133)
        self.assertEqual(receipt["model_sha256"], self.variants["wholebody-133"]["platforms"][0]["provenance"]["onnx_sha256"])
