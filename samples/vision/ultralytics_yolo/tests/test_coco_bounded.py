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
