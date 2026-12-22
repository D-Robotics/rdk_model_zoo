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
                review.render([], folder, folder)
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

    def test_stage_runtime_and_pair_metrics_keep_their_scopes(self):
        graph = {"runs": [dict(threads=2, latency_ms=1.25, fps=1100)]}
        scores = {"metrics": {"PCK@0.2": 1, "AUC": 0.9, "EPE_px": 3.2}}
        receipt = {
            "platform": "s600",
            "cpp": [
                dict(
                    streams=2,
                    fps=240,
                    **{
                        k: {"mean": v}
                        for k, v in zip(("pre", "infer", "post", "total"), (2, 4, 1, 7))
                    }
                )
            ],
            "metrics": {"onnx": scores, "s600": scores},
        }
        result = review.benchmark(graph, receipt)
        self.assertEqual(result["performance"][0]["value"], 1.25)
        pair = result["endToEnd"][0]
        self.assertEqual(pair["metrics"]["endToEnd"]["value"], 7)
        self.assertEqual(pair["throughputFps"], 240)
        self.assertEqual(result["accuracy"][-1]["unit"], "px")
        self.assertEqual(result["accuracy"][-1]["value"], 3.2)

    def test_requires_matched_pair_and_complete_measurements(self):
        graphs = {
            stage: dict(sha256=stage, runs=[dict(threads=n, frames=500) for n in (1, 2)])
            for stage in ("palm", "landmark")
        }
        models = ["palm", "landmark"]
        data = dict(
            platform="x5",
            graphs=graphs,
            metrics={"x5": {"models": models}},
            cpp=[dict(streams=n, frames=n * 100) for n in (1, 2)],
        )
        review.check_pair(data)
        models.reverse()
        with self.assertRaisesRegex(ValueError, "regression pair"):
            review.check_pair(data)
        models.reverse()
        data["cpp"][1]["frames"] = 100
        with self.assertRaisesRegex(ValueError, "pipeline"):
            review.check_pair(data)
        graphs["palm"]["runs"].pop()
        with self.assertRaisesRegex(ValueError, "runtime"):
            review.check_pair(data)
