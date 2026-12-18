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


class NativeParityTests(unittest.TestCase):
    def test_manifest_order(self):
        from samples.vision.yolov5.evaluator.compare_v7_cls import sample

        rows = [{"path": f"{i//10}/{i}.jpeg", "label_id": i//10} for i in range(10000)]
        selected = sample(dict(dataset="ImageNetV2 MatchedFrequency", split="test", images=rows))
        self.assertEqual([r["label_id"] for _, r in selected], list(range(0, 1000, 10)))

    def test_cli_output(self):
        from samples.vision.yolov5.evaluator.compare_v7_cls import parse_cli

        output = "\n".join(f"\033[1;32mTOP{i} -> id: {i+10}, score: 0.010, name: test"
                           for i in range(1, 6))
        self.assertEqual(parse_cli(output), [11, 12, 13, 14, 15])
        for invalid in (output + output, output.replace("id: 11", "id: 15"),
                        output.replace("TOP1", "TOP6"), output.replace("id: 12", "id: 1000")):
            with self.assertRaises(ValueError):
                parse_cli(invalid)

    def test_acceptance(self):
        from samples.vision.yolov5.evaluator.compare_v7_cls import summarize

        rows = [dict(index=i * 100, python=[1, 2, 3, 4, 5], cpp=[1, 3, 2, 4, 5])
                for i in range(100)]
        for i in range(2):
            rows[i]["cpp"][4] = 9
        self.assertTrue(summarize(rows)["passed"])
        rows[2]["cpp"][4] = 9
        self.assertFalse(summarize(rows)["passed"])
        rows[2]["cpp"] = [2, 1, 3, 4, 5]
        self.assertFalse(summarize(rows)["passed"])
        with self.assertRaises(ValueError):
            summarize(rows[1:])
