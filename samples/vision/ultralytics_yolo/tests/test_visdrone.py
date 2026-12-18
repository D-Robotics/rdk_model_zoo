# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

from samples.vision.ultralytics_yolo.evaluator.eval_visdrone import annotations


class VisDroneTest(unittest.TestCase):
    def test_filter_ignored_rows_and_keep_one_based_categories(self):
        rows = ("1,2,3,4,0,0,0,0\n1,2,3,4,0,11,0,0\n"
                "1,2,3,4,1,1,0,0\n5,6,7,8,1,10,0,0")
        self.assertEqual(list(annotations(rows)), [(1, [1, 2, 3, 4]), (10, [5, 6, 7, 8])])

    def test_reject_bad_label_or_area(self):
        for row in ("1,2,3,4,1,11,0,0", "1,2,0,4,1,1,0,0", "1,2,3,4,2,1,0,0"):
            with self.assertRaises(ValueError):
                list(annotations(row))
