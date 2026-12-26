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
                        self.assertEqual(review["equivalence_status"], "passed")
                        self.assertEqual(review["equivalence_url"], url)
                        self.assertEqual(row["accuracy"]["images"], 5000)
                        for field, count in (("measurements", "threads"),
                                             ("end_to_end", "pipeline_streams")):
                            self.assertCountEqual([run[count] for run in perf[field]], [1, 2])
                        if row["platform"] == "x5":
                            name = f"yoloe_{family[5:]}{variant['size']}_seg_pf_bayese_640x640_nv12_cls_int16.bin"
                            self.assertEqual(row["artifact"]["filename"], name)
                            self.assertEqual(data["provenance"]["artifact_sha256"], row["artifact"]["sha256"])
                            self.assertIn(data["provenance"]["oe_html_sha256"],
                                          row["provenance"]["oe_reports"].values())
                            for run in perf["end_to_end"]:
                                self.assertEqual(run["timed_frames"], 600 * run["pipeline_streams"])
        self.assertEqual(len(receipts), 24)
