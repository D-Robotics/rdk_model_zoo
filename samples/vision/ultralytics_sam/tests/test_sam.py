# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from samples.vision.ultralytics_sam.conversion import recipe
from samples.vision.ultralytics_sam.evaluator.evaluate import overlap
from samples.vision.ultralytics_sam.runtime.python.pipeline import SHAPES, bind_features
from samples.vision.ultralytics_sam.runtime.python.prompts import normalized, prepare, prompt, restore, select


class TestSam(unittest.TestCase):
    def test_coordinates(self):
        image = np.full((10, 20, 3), [10, 20, 30], np.uint8)
        canvas = prepare(image)
        self.assertTrue((canvas[512:] == 114).all())
        tensor = normalized(canvas)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), (30 - 123.675) / 58.395, places=5)
        np.testing.assert_allclose(prompt([0, 0, 20, 10], image.shape), [[0, 0, 1024, 512]])
        mask = np.ones((256, 256), np.float32)
        mask[128:] = -1
        self.assertTrue(restore(mask, image.shape).all())

    def test_invalid_boxes(self):
        for box in ([0, 0, 0, 1], [0, 0, 2, 3], [0, 0, 1, np.nan], [1]):
            with self.assertRaises(ValueError):
                prompt(box, (2, 2))

    def test_dynamic_selection(self):
        masks = np.zeros((1, 4, 256, 256), np.float32)
        scores = np.array([[1, 0, 0.9, 0.1]])
        self.assertEqual(select(masks, scores, True)[2], 2)
        self.assertEqual(select(masks, scores, False)[2], 0)
        masks.fill(1)
        self.assertEqual(select(masks, scores, True)[2], 0)
        scores[0, 0] = np.nan
        with self.assertRaises(ValueError):
            select(masks, scores, True)

    def test_feature_binding(self):
        meta = SimpleNamespace(input_names=["x"], input_shapes={"x": (1, 3, 1024, 1024)},
                               input_dtypes={"x": "float32"}, output_names=list(reversed(SHAPES)),
                               output_shapes=dict(SHAPES), output_dtypes=dict.fromkeys(SHAPES, "float32"))
        self.assertEqual(bind_features(meta, list(SHAPES)), ("x", list(SHAPES)))
        meta.output_shapes["high_4"] = SHAPES["high_8"]
        with self.assertRaises(ValueError):
            bind_features(meta, list(SHAPES))

    def test_overlap(self):
        self.assertEqual(overlap(np.array([True, False]), np.array([True, True])), (1, 2))
        with self.assertRaises(ValueError):
            overlap(np.array([False]), np.array([False]))

    def test_recipes(self):
        pins = json.loads(Path(recipe.__file__).with_name("checkpoints.json").read_text())
        self.assertEqual(len(pins), 10)
        for name, digest in pins.items():
            for board, march in recipe.MARCH.items():
                meta = dict(variant=name[:-3], checkpoint_sha256=digest, opset=11 if board == "x5" else 17)
                self.assertIn("march: " + march, recipe.render(meta, board))
                with self.assertRaises(ValueError):
                    recipe.render(dict(meta, opset=12), board)
