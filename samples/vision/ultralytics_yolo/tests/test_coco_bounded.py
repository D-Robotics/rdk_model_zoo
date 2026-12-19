# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from samples.vision.ultralytics_yolo.evaluator.coco_bounded import score_ordered


class BoundedCOCOTest(unittest.TestCase):
    def setUp(self):
        self.truth = COCO()
        self.truth.dataset = {
            "info": {},
            "images": [{"id": 1}, {"id": 2}, {"id": 3}],
            "categories": [{"id": 1}, {"id": 3}, {"id": 8}],
            "annotations": [
                dict(id=i, image_id=i, category_id=c, area=400, bbox=[0, 0, 20, 20], iscrowd=0)
                for i, c in enumerate([1, 3, 8], 1)
            ],
        }
        self.truth.createIndex()

    def test_matches_all_coco_arrays_with_ties_empty_classes_and_more_than_100_boxes(self):
        miss = dict(image_id=1, category_id=1, score=.5, bbox=[80, 80, 20, 20])
        hit = dict(miss, bbox=[0, 0, 20, 20])
        rows = [dict(miss) for _ in range(99)] + [hit, dict(miss), dict(hit, score=.9)]
        rows += [dict(hit, category_id=3), dict(hit, image_id=2, category_id=3)]
        expected = COCOeval(self.truth, self.truth.loadRes(copy.deepcopy(rows)), "bbox")
        expected.evaluate()
        expected.accumulate()
        expected.summarize()
        actual = score_ordered(self.truth, iter(rows))
        for key in ("precision", "recall", "scores"):
            np.testing.assert_array_equal(actual.eval[key], expected.eval[key])
        np.testing.assert_array_equal(actual.stats, expected.stats)

    def test_invalid_capture(self):
        row = dict(image_id=1, category_id=1, score=.5, bbox=[0, 0, 1, 1])
        for rows in ([], [dict(row, category_id=2)], [dict(row, image_id=9)],
                     [dict(row, score=float("nan"))], [row, dict(row, image_id=2), row]):
            with self.assertRaises(ValueError):
                score_ordered(self.truth, rows)

    def test_capture_round_trip_and_integrity(self):
        import gzip
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        import cv2
        from samples.vision.ultralytics_yolo.evaluator import coco_bounded as bounded
        from samples.vision.ultralytics_yolo.evaluator import eval_yolo26_coco as detector

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            frame = root / "val2017/sample.jpg"
            cv2.imwrite(str(frame), np.zeros((24, 24, 3), np.uint8))
            model = root / "model.onnx"
            model.write_bytes(b"test")
            dataset = self.truth.dataset
            dataset["images"] = [dict(id=i, file_name=frame.name) for i in range(1, 5001)]
            dataset["categories"] = [dict(id=i) for i in range(1, 81)]
            annotation = root / "annotations/instances_val2017.json"
            annotation.write_text(json.dumps(dataset))
            capture, direct = root / "capture", root / "direct"

            def predictor():
                yield [[0, 0, 20, 20]], [.8], [0]
                for _ in range(4999):
                    yield [], [], []

            def fake_model(_):
                predictions = predictor()
                return lambda frame: next(predictions)

            with patch.object(detector, "float_predictor", fake_model):
                bounded.evaluate(model, root, "onnx", direct)
                bounded.evaluate(model, root, "onnx", capture, capture_only=True)
            metrics = capture / "metrics.json"
            self.assertFalse(metrics.exists())

            def replay():
                bounded.evaluate(model, root, "onnx", capture, score_capture=True)

            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "metadata"):
                replay()
            model.write_bytes(b"test")
            archive = capture / "predictions.jsonl.gz"
            original = archive.read_bytes()
            archive.write_bytes(original[:-4])
            with self.assertRaises(EOFError):
                replay()
            archive.write_bytes(gzip.compress(gzip.decompress(original) + b" "))
            with self.assertRaises(ValueError):
                replay()
            archive.write_bytes(gzip.compress(gzip.decompress(original).replace(b"0.8", b"0.7")))
            with self.assertRaisesRegex(ValueError, "digest"):
                replay()
            self.assertFalse(metrics.exists())
            archive.write_bytes(original)
            replay()
            self.assertEqual(json.loads(metrics.read_text()), json.loads((direct / "metrics.json").read_text()))
