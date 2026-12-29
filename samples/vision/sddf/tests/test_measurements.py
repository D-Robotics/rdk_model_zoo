"""Consistency checks for all three mixed-precision SDDF release artifacts."""
import json
from pathlib import Path
import unittest

import yaml

SAMPLE = Path(__file__).resolve().parents[1]


class TestMeasurements(unittest.TestCase):
    def test_artifact_and_condition_coverage(self):
        variants = json.loads((SAMPLE / "model/variants.json").read_text())
        data = json.loads((SAMPLE / "evaluator/measurements.json").read_text())
        published = yaml.safe_load((SAMPLE / "evaluator/results.yaml").read_text())["benchmarks"]
        self.assertEqual(len(data), 3)
        self.assertEqual(len(published), 3)
        by_hash = {row["sha256"]: row for row in data}
        for model in variants:
            record = by_hash[model["sha256"]]
            for key in ("size", "precision", "bin", "bytes"):
                self.assertEqual(record[key], model[key])
            self.assertEqual(record["images"], 4354)
            self.assertEqual(record["precision"], "mixed")
            self.assertEqual(record["subgraphs"], 1)
            brief, = [item for item in published if item["sha256"] == model["sha256"]]
            self.assertEqual(brief["predictions_sha256"], record["predictions_sha256"])
            for threads in (1, 2):
                for kind, metric in (("cpp", "cpp-throughput"), ("runtime", "throughput")):
                    perf = record["performance"][kind + str(threads)]
                    self.assertEqual(perf["frames"], 200)
                    fps, = [m["value"] for m in brief["metrics"] if m.get("concurrency") == threads
                            and m["metric"] == metric]
                    self.assertAlmostEqual(perf["fps"], fps, places=5)
                    if kind == "cpp":
                        self.assertEqual(perf["pipeline_streams"], threads)
                        self.assertEqual(perf["runtime_submission_threads"], threads)
                        self.assertAlmostEqual(perf["fps"], 1000 * perf["frames"] / perf["wall_ms"])
                        for stage in ("preprocess", "runtime", "postprocess", "end_to_end"):
                            stats = perf[stage + "_ms"]
                            seq = [stats[k] for k in ("min", "p50", "p95", "max")]
                            self.assertEqual(seq, sorted(seq))
                    else:
                        self.assertEqual(perf["threads"], threads)
                        self.assertEqual(perf["end_to_end"], "not_measured")
            counts = record["equivalence"]
            self.assertGreater(counts["matched"], 0)
            self.assertEqual(counts["matched"], counts["cpp"])
            self.assertEqual(counts["matched"], counts["python"])
