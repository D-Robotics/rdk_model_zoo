# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.rtdetr import decode


class QueryDecodeTest(unittest.TestCase):
    def test_multiple_classes_same_query_and_stretch(self):
        queries = np.zeros((1, 300, 84), np.float32)
        queries[0, 2, :4] = [.5, .5, .25, .5]
        queries[0, 2, [4, 83]] = [.6, .9]
        queries[0, 3, 5] = .2
        boxes, scores, labels = decode(queries, (400, 800, 3), .25)
        np.testing.assert_array_equal(labels, [79, 0])
        np.testing.assert_allclose(scores, [.9, .6])
        np.testing.assert_array_equal(boxes, [[300, 100, 500, 300]] * 2)

    def test_topk_and_bad_output(self):
        queries = np.ones((1, 300, 84), np.float32)
        self.assertEqual(len(decode(queries, (10, 10), .25)[0]), 300)
        queries[0, 1, 5] = np.nan
        with self.assertRaises(ValueError):
            decode(queries, (10, 10), .25)

    def test_streamed_capture_and_digest(self):
        import json
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from samples.vision.ultralytics_yolo.evaluator import eval_yolo26_coco as coco

        truth = SimpleNamespace(getImgIds=lambda: range(5000), getCatIds=lambda: range(1, 81),
                                imgs={i: {"file_name": "test.jpg"} for i in range(5000)})
        api = SimpleNamespace(COCO=lambda path: truth)
        frame = np.zeros((2, 2, 3), np.uint8)
        result = ([[0., 0., 1., 1.]], [.75], [1])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"pycocotools.coco": api}), \
                patch.object(coco.cv2, "imdecode", return_value=frame), \
                patch.object(coco, "float_predictor", return_value=lambda image: result):
            root = Path(tmp)
            (root / "annotations").mkdir()
            (root / "annotations/instances_val2017.json").write_text("{}")
            (root / "val2017").mkdir()
            model = root / "val2017/test.jpg"
            model.write_bytes(b"data")
            out = root / "capture"
            coco.evaluate(model, root, "onnx", out, capture_only=True)
            path = out / "predictions.json"
            records = json.loads(path.read_text())
            self.assertEqual(len(records), 5000)
            self.assertEqual(records[-1]["image_id"], 4999)
            self.assertEqual(records[0]["category_id"], 2)
            with patch.object(coco, "score") as score:
                coco.score_capture(root, out)
                score.assert_called_once()
            with patch.object(coco, "score") as direct_score:
                coco.evaluate(model, root, "onnx", root / "direct")
                direct_score.assert_called_once()
                self.assertEqual(direct_score.call_args[0][2]["images"], 5000)
                self.assertEqual((root / "direct/predictions.json").read_bytes(), path.read_bytes())
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Prediction digest"):
                coco.score_capture(root, out)
