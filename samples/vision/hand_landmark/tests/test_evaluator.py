"""Check projection, ordering, hashes, missing hands and metric denominators."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from samples.vision.hand_landmark.evaluator import evaluate as e, freihand


class Evaluation(unittest.TestCase):
    def test_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training/rgb").mkdir(parents=True)
            image = root / "training/rgb/00000000.jpg"
            image.write_bytes(b"fixture")
            xyz = np.c_[np.arange(21), np.zeros(21), np.ones(21) * 2]
            (root / "training_xyz.json").write_text(json.dumps([xyz.tolist()]))
            (root / "training_K.json").write_text(json.dumps([np.eye(3).tolist()]))
            args = SimpleNamespace(
                dataset=root / "labels.json",
                fp32=root / "f.json",
                board=root / "b.json",
            )
            args.dataset.write_text(json.dumps(freihand.project(root, 0, 1)))
            rows = e.dataset(args.dataset, root)
            self.assertEqual(rows[0]["xy"][-1], [10, 0])
            for target, path, pred in [
                ("onnx", args.fp32, (xyz / 2 + [1, 0, 0]).tolist()),
                ("x5", args.board, None),
            ]:
                path.write_text(
                    json.dumps(
                        dict(
                            dataset=e.sha256_file(args.dataset),
                            models=["a"],
                            target=target,
                            predictions=[pred],
                        )
                    )
                )
            args.fp32_sha256 = e.sha256_file(args.fp32)
            args.board_sha256 = e.sha256_file(args.board)
            result = e.compare(args, rows)
            self.assertEqual(
                result["onnx"]["metrics"],
                {"AUC": 0.5, "PCK@0.2": 1.0, "EPE_px": 1.0, "detected": 1, "total": 1},
            )
            self.assertIsNone(result["x5"]["metrics"]["EPE_px"])
            self.assertEqual(result["x5"]["metrics"]["AUC"], 0)
            args.board.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Prediction hash"):
                e.compare(args, rows)
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image hash"):
                e.dataset(args.dataset, root)
