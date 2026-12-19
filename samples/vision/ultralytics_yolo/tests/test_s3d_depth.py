# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import DepthErrors


class DepthErrorsTest(unittest.TestCase):
    def setUp(self):
        self.stats = DepthErrors({0: "Car", 1: "Pedestrian"})

    def test_class_score_order_iou_boundary_and_duplicate(self):
        self.stats.add([(0, 10, (0, 0, 2, 2))], [
            (1, .99, 30, (0, 0, 2, 2)),
            (0, .1, 10, (0, 0, 2, 2)),
            (0, .9, 12, (0, 0, 1, 2)),
        ])
        report = self.stats.report()
        self.assertEqual(report["overall"]["matched"], 1)
        self.assertEqual(report["overall"]["mae_m"], 2)
        self.assertAlmostEqual(report["classes"]["Car"]["abs_rel"], .2)
        self.assertIsNone(report["classes"]["Pedestrian"]["mae_m"])

    def test_best_overlap_then_remaining_and_no_cross_frame_matches(self):
        self.stats.add([(0, 20, (0, 0, 3, 2)), (0, 10, (1, 0, 4, 2))], [
            (0, .9, 10, (1, 0, 4, 2)), (0, .5, 20, (1, 0, 4, 2)),
        ])
        self.stats.add([(1, 3, (0, 0, 2, 2))], [(1, .7, 4, (0, 0, .9, 2))])
        self.stats.add([], [(1, .8, 3, (0, 0, 2, 2))])
        overall = self.stats.report()["overall"]
        self.assertEqual(overall["targets"], 3)
        self.assertEqual(overall["matched"], 2)
        self.assertEqual(overall["mae_m"], 0)

    def test_invalid_reference_distance(self):
        with self.assertRaises(ValueError):
            self.stats.add([(0, 0, (0, 0, 1, 1))], [])

    def test_legacy_validator_is_rejected_before_loading_model(self):
        from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import evaluate

        with self.assertRaisesRegex(ValueError, "84-channel"):
            evaluate(None, None, None, "test", siamese=True, depth_errors=True)
