# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from samples.vision.yolov5.conversion.export_v7_cls import CHECKPOINTS, verify_source
from samples.vision.yolov5.evaluator.eval_v7_cls import center_crop, records


class ClassificationTests(unittest.TestCase):
    def test_manifest(self):
        rows = [{"path": f"{c}/{j}.jpeg", "label_id": c} for c in range(1000) for j in range(10)]
        data = dict(dataset="ImageNetV2 MatchedFrequency", split="test", images=rows)
        self.assertEqual(len(records(data)), 10000)
        rows[-1] = rows[-2]
        with self.assertRaises(ValueError):
            records(data)

    def test_odd_crop(self):
        for shape in ((224, 229, 3), (229, 224, 3)):
            a = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
            x, y = (shape[1]-224)//2, (shape[0]-224)//2
            np.testing.assert_array_equal(center_crop(a), a[y:y+224, x:x+224])

    def test_weights(self):
        self.assertEqual(set(CHECKPOINTS), {f"yolov5{s}-cls.pt" for s in "nsmlx"})
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "yolov5n-cls.pt"
            p.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verify_source(Path(tmp), p)
