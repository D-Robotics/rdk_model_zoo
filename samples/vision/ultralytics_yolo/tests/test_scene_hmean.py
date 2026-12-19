# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from samples.vision.ultralytics_yolo.evaluator import scene_hmean as metric


class WordBoxTests(unittest.TestCase):
    box = [0, 50, 50, 40, 10, 0.0]
    pred = [0, 0.5, 50, 50, 40, 10, 0.0]

    def test_paired_annotations(self):
        split = (640, 1, (("words", "labels", 1),))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(metric.SPLITS, {"scene-text": split}):
            def capture(backend, centers, name="words/1.jpg", digest="a", count=4, target="x5"):
                root = Path(tmp) / backend
                root.mkdir(exist_ok=True)
                records = root / "records.jsonl"
                # Board labels deliberately differ. Both predictions use the ONNX geometry.
                offset = 1000 if backend == "board" else 0
                truth = [[0, offset + 100 * i, 50, 40, 10, 0] for i in range(count)]
                predictions = [[0, 0.5, x, 50, 40, 10, 0] for x in centers]
                records.write_text(json.dumps(dict(image=name, truth=truth, predictions=predictions)) + "\n")
                meta = dict(dataset="scene-text", images=1, size=640, conf=0.01, nms=0.7,
                            max_det=300, records_sha256=metric.file_digest(records), target=target, model_sha256="test",
                            dataset_sha256=digest, backend=backend)
                (root / "capture.json").write_text(json.dumps(meta))
                return root

            board = capture("board", [0, 100, 100])
            ref = capture("onnx", [100, 200])
            result = metric.evaluate(board, reference=ref)
            self.assertEqual(result["paired_annotations"]["combined"],
                             dict(neither=1, board_only=1, onnx_only=1, both=1))
            self.assertEqual(result["combined"]["matched"], 2)
            self.assertEqual(metric.evaluate(board)["combined"]["matched"], 0)
            self.assertEqual(metric.evaluate(board, 0.6, ref)["paired_annotations"]["combined"]["neither"], 4)
            for change in (dict(name="words/2.jpg"), dict(digest="b"), dict(count=3), dict(target="s100")):
                with self.assertRaises(ValueError):
                    metric.evaluate(board, reference=capture("onnx", [], **change))
            ref = capture("onnx", [100, 200], target="s100")
            for target in ("s100", "s100p", "s600"):
                board = capture("board", [0, 100, 100], target=target)
                result = metric.evaluate(board, reference=ref)
                self.assertEqual(result["target"], target)
                self.assertEqual(result["paired_annotations"]["reference_target"], "s100")
                self.assertEqual(result["paired_annotations"]["combined"]["both"], 1)

    def test_angle_and_equivalent_box(self):
        rotated = [0, 0.8, 50, 50, 10, 40, math.pi / 2]
        self.assertEqual(metric.counts([self.box], [rotated]), (1, 1, 1))
        self.assertEqual(metric.counts([self.box], [self.pred[:-1] + [math.pi / 2]]), (0, 1, 1))

    def test_duplicate_and_low_score(self):
        weak = [0, 0.499, *self.box[1:]]
        result = metric.counts([self.box], [weak, self.pred, self.pred])
        self.assertEqual(result, (1, 2, 1))
        self.assertAlmostEqual(metric.summary(*result)["hmean"], 2 / 3)

    def test_diagnostic_cutoff(self):
        weak = [0, 0.25, *self.box[1:]]
        self.assertEqual(metric.counts([self.box], [weak], 0.25), (1, 1, 1))
        self.assertEqual(metric.counts([self.box], [weak]), (0, 0, 1))
        for value in (0.009, math.nan, 1.01):
            with self.assertRaisesRegex(ValueError, "Confidence"):
                metric.counts([], [], value)

    def test_half_overlap_and_empty(self):
        self.assertEqual(metric.counts([self.box], [[0, 0.7, 50, 50, 20, 10, 0]]), (1, 1, 1))
        self.assertEqual(metric.counts([], [self.pred]), (0, 1, 0))
        self.assertEqual(metric.counts([self.box], []), (0, 0, 1))
        self.assertEqual(metric.summary(0, 0, 0)["hmean"], 0)

    def test_invalid_inputs(self):
        for row in ([1, *self.pred[1:]], [0, math.nan, *self.box[1:]], [0, 1, 0, 0, 0, 10, 0]):
            with self.assertRaises(ValueError):
                metric.counts([self.box], [row])

    def test_complete_split_and_integrity(self):
        split = (640, 1, (("words", "labels", 1), ("empty", "labels", 1)))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(metric.SPLITS, {"scene-text": split}):
            root = Path(tmp)
            records = root / "records.jsonl"
            first = dict(image="words/1.jpg", truth=[self.box], predictions=[self.pred])
            second = dict(image="empty/1.jpg", truth=[], predictions=[self.pred])
            for items in ([first, second], [first, first], [first]):
                records.write_text("".join(json.dumps(row) + "\n" for row in items))
                meta = dict(dataset="scene-text", images=2, size=640, conf=0.01, nms=0.7,
                            max_det=300, records_sha256=metric.file_digest(records))
                (root / "capture.json").write_text(json.dumps(meta))
                if second in items:
                    self.assertAlmostEqual(metric.evaluate(root)["combined"]["hmean"], 2 / 3)
                    result = metric.evaluate(root, confidence=0.51)
                    self.assertEqual(result["combined"]["predictions"], 0)
                    self.assertEqual(result["confidence_threshold"], 0.51)
                    self.assertEqual(result["polygon_iou_threshold"], 0.5)
                else:
                    with self.assertRaises(ValueError):
                        metric.evaluate(root)
            records.write_text("")
            with self.assertRaisesRegex(ValueError, "digest"):
                metric.evaluate(root)
