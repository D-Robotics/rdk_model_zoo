# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from samples.vision.ultralytics_yolo.evaluator import eval_fastsam as fast


class ProposalTest(unittest.TestCase):
    def test_top_100_class_agnostic(self):
        frame = np.zeros((5, 7, 3), np.uint8)
        boxes = np.tile([1, 1, 5, 4], (101, 1))
        scores = np.linspace(0.3, 0.9, len(boxes))
        ids = np.zeros(len(boxes), np.int64)
        masks = np.ones((101, 3, 4), bool)
        with patch.object(fast, "encode_instance_mask", return_value={}) as encode:
            rows = list(fast.proposals(42, frame, (boxes, scores, ids, masks)))
            self.assertEqual(len(rows), 100)
            self.assertEqual(encode.call_count, 100)
            self.assertEqual(encode.call_args.args[2:], (7, 5))
            self.assertEqual(rows[0]["image_id"], 42)
            self.assertEqual([r["score"] for r in rows], scores[::-1][:100].tolist())
            ids[0] = 1
            with self.assertRaises(ValueError):
                list(fast.proposals(42, frame, (boxes, scores, ids, masks)))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "masks.jsonl"
        self.images = {42: dict(height=480, width=640)}
        self.row = dict(image_id=42, category_id=1, score=0.8, segmentation=dict(size=[480, 640]))

    def read(self, count=1, **changes):
        self.path.write_text((json.dumps(dict(self.row, **changes)) + "\n") * count)
        return list(fast.read_masks(self.path, [42], self.images))

    def test_per_image_limit(self):
        self.assertEqual(self.read(100), [self.row] * 100)
        with self.assertRaises(ValueError):
            self.read(101)

    def test_reject_mismatched_masks(self):
        for changes in [dict(image_id=43), dict(category_id=2), dict(score=float("nan")),
                        dict(score=1.2), dict(segmentation=dict(size=[640, 480]))]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.read(**changes)

    def test_prediction_digest(self):
        self.read()
        digest = fast.file_digest(self.path)
        self.read(score=0.9)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            fast.score_masks(None, [42], self.path, {"records_sha256": digest})
