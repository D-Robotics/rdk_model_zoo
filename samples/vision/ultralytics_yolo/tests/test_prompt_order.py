# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest


class PromptOrderTest(unittest.TestCase):
    def test_permutation_rejected(self):
        from types import SimpleNamespace
        from samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt import ordered_categories

        indices = list(range(1, 161, 2))
        truth = SimpleNamespace(getCatIds=lambda: indices[::-1], cats={i: {"name": str(i)} for i in indices})
        manifest = {"labels": list(map(str, indices))}
        self.assertEqual(ordered_categories(truth, manifest), indices)
        manifest["labels"].reverse()
        with self.assertRaises(ValueError):
            ordered_categories(truth, manifest)
