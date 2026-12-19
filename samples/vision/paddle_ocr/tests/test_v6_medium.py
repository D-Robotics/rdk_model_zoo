# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from samples.vision.paddle_ocr.conversion.freeze_v6_medium import check_labels, freeze


class MediumRecognitionTest(unittest.TestCase):
    dictionary = Path(__file__).resolve().parents[1] / "test_data/s100/ppocrv6_dict.txt"

    def test_character_order(self):
        text = self.dictionary.read_text(encoding="utf-8")
        check_labels(text, self.dictionary)
        labels = text.rstrip("\n").split("\n")
        labels[0], labels[1] = labels[1], labels[0]
        with self.assertRaisesRegex(ValueError, "order"):
            check_labels("\n".join(labels), self.dictionary)

    def test_wrong_source_rejected_before_export(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "rec"
            with self.assertRaisesRegex(ValueError, "pinned"):
                freeze(self.dictionary, self.dictionary, self.dictionary, target)
            self.assertFalse(target.exists())


class RecognitionShapeTest(unittest.TestCase):
    def test_bayes_unit_axis_only(self):
        import numpy as np
        from samples.vision.paddle_ocr.evaluator.eval_v6_rec import recognition_scores

        source = np.arange(40 * 18710, dtype=np.float32).reshape(1, 40, 18710)
        physical = source[..., None]
        np.testing.assert_array_equal(recognition_scores(physical, 18710, "x5"), source)
        for layout, backend in ((physical, "s100"), (physical, "onnx"),
                                (source[:, None], "x5"), (source.transpose(0, 2, 1), "x5")):
            with self.assertRaises(ValueError):
                recognition_scores(layout, 18710, backend)
