# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Semantic validation split, label and metric checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from samples.vision.ultralytics_yolo.evaluator import eval_yolo_sem as sem


class SemanticMetricsTest(unittest.TestCase):
    def test_onnx_map_and_compiler_logits(self):
        labels = np.full((1, 640, 640), 8, dtype=np.int64)
        np.testing.assert_array_equal(sem.decode_onnx(labels, 19), labels[0])
        for classes in (19, 150):
            logits = np.zeros((1, classes, 80, 80), dtype=np.float32)
            logits[:, 8:10] = 1
            np.testing.assert_array_equal(sem.decode_onnx(logits, classes), labels[0])
            logits[0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                sem.decode_onnx(logits, classes)
        with self.assertRaises(ValueError):
            sem.decode_onnx(np.zeros((1, 19, 80, 80), np.float32), 150)
        with self.assertRaises(ValueError):
            sem.decode_onnx(labels.astype(np.float32), 19)

    def test_label_ids(self):
        self.assertEqual(sem.label_lut("ade20k")[[0, 1, 150, 255]].tolist(), [255, 0, 149, 255])
        self.assertEqual(sem.label_lut("cityscapes")[[7, 16, 33, 255]].tolist(), [0, 255, 18, 255])

    def test_center_padding(self):
        image = np.zeros((3, 4, 3), np.uint8)
        mask = np.ones((3, 4), np.uint8)
        rgb, target = sem.prepare(image, mask, sem.label_lut("ade20k"), 4)
        self.assertTrue((target[:3] == 0).all())
        self.assertTrue((target[-1] == 255).all())
        self.assertTrue((rgb[-1] == 114).all())

    def test_ignore_and_absent_class(self):
        hist = np.zeros((3, 3), np.int64)
        sem.accumulate(hist, np.array([0, 0, 1, 255]), np.array([0, 1, 2, 2]))
        metrics = sem.summarize(hist)
        self.assertEqual(metrics["valid_pixels"], 3)
        self.assertAlmostEqual(metrics["miou"], 0.25)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 1 / 3)

    def test_out_of_range_and_empty(self):
        hist = np.zeros((3, 3), np.int64)
        with self.assertRaises(ValueError):
            sem.accumulate(hist, np.array([0]), np.array([3]))
        with self.assertRaises(ValueError):
            sem.summarize(hist)

    def test_missing_split(self):
        with tempfile.TemporaryDirectory() as path:
            for dataset in sem.EXPECTED:
                with self.assertRaisesRegex(ValueError, "Expected"):
                    sem.validation_pairs(Path(path), dataset)

    def test_cityscapes_channel_order(self):
        ordered = dict(enumerate(sem.CITY_NAMES))
        sem.validate_names("cityscapes", repr(dict(reversed(list(ordered.items())))))
        sem.validate_names("cityscapes", repr({str(k): v for k, v in ordered.items()}))
        sem.validate_names("ade20k", repr(list(range(150))))
        ordered[0], ordered[1] = ordered[1], ordered[0]
        with self.assertRaisesRegex(ValueError, "train ID"):
            sem.validate_names("cityscapes", repr(ordered))
        ordered[19] = ordered.pop(0)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            sem.validate_names("cityscapes", repr(ordered))

    def test_cityscapes_mask_file_formats(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame_gtFine_labelIds.png"
            ids = np.array([[0, 7, 8, 33, 255]], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(path), ids))
            np.testing.assert_array_equal(sem.read_mask(path, "cityscapes"), ids)
            for invalid in (ids.astype(np.uint16), np.repeat(ids[:, :, None], 3, axis=2),
                            np.array([[34]], dtype=np.uint8)):
                self.assertTrue(cv2.imwrite(str(path), invalid))
                with self.assertRaises(ValueError):
                    sem.read_mask(path, "cityscapes")
