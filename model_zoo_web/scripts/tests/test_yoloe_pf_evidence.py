"""Check the per-artifact evidence links and measured conditions without a board."""
import json
from pathlib import Path
import unittest

import yaml


WEB = Path(__file__).resolve().parents[2]


class YoloeEvidenceTest(unittest.TestCase):
    def test_board_evidence(self):
        inputs = json.loads((WEB / "release/inputs.json").read_text())
        receipts = set()
        for family in ("yoloe11", "yoloev8"):
            record = yaml.safe_load((WEB / f"data/vision/yoloe/{family}/seg.yaml").read_text())
            for variant in record["variants"]:
                for row in variant["platforms"]:
                    key = f"{record['id']}/{variant['size']}/{row['platform']}"
                    with self.subTest(key=key):
                        report = WEB / "release" / inputs["releases"][key]["oe_data"]
                        data = json.loads(report.read_text())
                        self.assertEqual(data["target"]["platform"], row["platform"])
                        self.assertEqual(data["generated_from_run"], row["provenance"]["build_id"])
                        perf = row["performance"]
                        review = perf["review"]
                        url = review["board_evidence_url"]
                        base = row["artifact"]["release_manifest_url"].rsplit("/", 1)[0]
                        self.assertEqual(url.rsplit("/", 1)[0], base)
                        self.assertRegex(review["board_evidence_sha256"], r"^[0-9a-f]{64}$")
                        self.assertNotIn(url, receipts)
                        receipts.add(url)
                        if review.get("equivalence_status") == "passed":
                            self.assertEqual(review["equivalence_url"], url)
                        for stage, field, count in (("runtime", "measurements", "threads"),
                                                    ("cpp", "end_to_end", "pipeline_streams")):
                            streams = [run[count] for run in perf[field]]
                            self.assertIn(1, streams)
                            if review.get(stage + "_2") == "failed":
                                self.assertNotIn(2, streams)
                            else:
                                self.assertIn(2, streams)
        self.assertEqual(len(receipts), 24)
