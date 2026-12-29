# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from samples.vision.yolov5.evaluator import eval_v7_seg


class EvaluatorTest(unittest.TestCase):
    def test_all_board_routes_use_model(self):
        with patch("samples.vision.yolov5.runtime.python.segmentation.YOLOv5Segmentation") as model:
            for target in ("x5", "s100", "s100p", "s600"):
                args = SimpleNamespace(backend=target, model=Path("model"))
                self.assertIs(eval_v7_seg.predictor(args), model.return_value.predict)
                model.assert_called_with(args.model, target=target, score_thres=.001,
                                         nms_thres=.6, max_det=300)

    def test_capture_failure_does_not_publish_partial_directory(self):
        with TemporaryDirectory() as parent:
            args = SimpleNamespace(output=Path(parent) / "nested" / "result")
            with patch.object(eval_v7_seg, "capture", side_effect=RuntimeError("failure")):
                with self.assertRaisesRegex(RuntimeError, "failure"):
                    eval_v7_seg.evaluate(args)
            self.assertFalse(args.output.exists())

    def test_empty_coco_records(self):
        from pycocotools.coco import COCO

        coco = COCO()
        coco.dataset = {
            "images": [{"id": 1, "width": 4, "height": 4}],
            "categories": [{"id": 1, "name": "object"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [0, 0, 4, 4], "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]],
                             "area": 16, "iscrowd": 0}],
        }
        coco.createIndex()
        with TemporaryDirectory() as tmp:
            records = Path(tmp) / "records.jsonl"
            records.touch()
            scores = {"records_sha256": eval_v7_seg.file_digest(records)}
            eval_v7_seg.score_records(coco, records, scores)
            result = json.loads((records.parent / "metrics.json").read_text())
            self.assertEqual(result["box_ap"], 0)
            self.assertEqual(result["mask_ap"], 0)
            self.assertEqual(result["records"], 0)
            from pycocotools import mask
            import numpy as np

            encoded = mask.encode(np.ones((4, 4), np.uint8, order="F"))
            encoded["counts"] = encoded["counts"].decode()
            records.write_text(json.dumps({"image_id": 1, "category_id": 1, "score": 1.0,
                                           "bbox": [0, 0, 4, 4],
                                           "segm": encoded}) + "\n")
            scores = {"records_sha256": eval_v7_seg.file_digest(records)}
            eval_v7_seg.score_records(coco, records, scores)
            result = json.loads((records.parent / "metrics.json").read_text())
            self.assertAlmostEqual(result["box_ap"], 1)
            self.assertAlmostEqual(result["mask_ap"], 1)
