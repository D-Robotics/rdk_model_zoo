# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.evaluator import eval_yolo26_coco as coco
from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import coco_rows, float_predictor


class FloatDetectionTest(unittest.TestCase):
    def test_commands_and_early_output_validation(self):
        parser = coco.build_parser()
        for command in ("capture", "evaluate"):
            args = parser.parse_args([command, "--model", "x", "--root", ".",
                                      "--output-dir", "out"])
            self.assertEqual(args.command, command)
        self.assertEqual(parser.parse_args(["score", "out", "--root", "."]).capture, Path("out"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(coco, "_evaluate") as run:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                coco.evaluate(root / "unused", root, "onnx", root)
            run.assert_not_called()

    def test_board_empty_capture_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(coco, "YOLO26Detect") as model, \
                patch("pycocotools.coco.COCO") as dataset, patch.object(coco, "VAL_IMAGES", 1):
            root = Path(tmp)
            (root / "val2017").mkdir()
            self.assertTrue(cv2.imwrite(str(root / "val2017/a.jpg"), np.zeros((8, 8, 3), np.uint8)))
            dataset.return_value.getCatIds.return_value = list(range(80))
            dataset.return_value.getImgIds.return_value = [9]
            dataset.return_value.imgs = {9: dict(file_name="a.jpg")}
            model.return_value.return_value = ([], [], [])
            for target in ("x5", "s100", "s100p", "s600"):
                with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Empty prediction"):
                    coco.evaluate(root / "det", root, target, root / "out", capture_only=True)
                self.assertEqual(model.call_args.args[0].platform.key, target)
                self.assertFalse((root / "out").exists())

    def test_capture_rescore_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(coco, "VAL_IMAGES", 1), patch.object(coco, "VAL_CLASSES", 1):
            root = Path(tmp)
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            annotation = root / "annotations/instances_val2017.json"
            annotation.write_text(json.dumps(dict(
                info={}, images=[dict(id=9, file_name="a.jpg", height=8, width=8)],
                categories=[dict(id=3, name="fixture")],
                annotations=[dict(id=1, image_id=9, category_id=3, bbox=[1, 2, 3, 4],
                                  area=12, iscrowd=0)])))
            image = root / "val2017/a.jpg"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((8, 8, 3), np.uint8)))
            model, out = root / "fixture.onnx", root / "out"
            model.write_bytes(b"fixture")
            with patch.object(coco, "float_predictor") as factory:
                factory.return_value.return_value = ([[1, 2, 4, 6]], [.99], [0])
                coco.evaluate(model, root, "onnx", out, capture_only=True)
            coco.score_capture(root, out)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertGreater(metrics["box_ap"], .99)
            self.assertEqual(metrics["model_sha256"], coco.file_digest(model))
            for path in (annotation, image, out / "predictions.json"):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    coco.score_capture(root, out)
                path.write_bytes(original)

    def test_padding_and_category_mapping(self):
        outputs = ([[0, 0, 1, 0], [1, 2, 4, 6]], [.3, .5], [0, 1])
        self.assertEqual(list(coco_rows(9, [1, 3], outputs)), [
            dict(image_id=9, category_id=3, bbox=[1, 2, 3, 4], score=.5)])
        for invalid in (([[0, 0, 2, 2]], [], [0]), ([[0, 0, 2, 2]], [.5], [-1]),
                        ([[0, 0, 2, 2]], [np.nan], [0]), ([[2, 0, 1, 2]], [.5], [0])):
            with self.assertRaises(ValueError):
                list(coco_rows(9, [1, 3], invalid))

    def test_reordered_outputs_and_inverse_letterbox(self):
        heads = {}
        for step in (32, 8, 16):
            side = 640 // step
            heads[f"b{step}"] = np.ones((1, side, side, 4), np.float32)
            heads[f"c{step}"] = np.full((1, side, side, 80), -20., np.float32)
        heads["c8"][0, 30, 40, 3] = 10.

        def infer(names, feeds):
            self.assertEqual(feeds["input"].shape, (1, 3, 640, 640))
            self.assertAlmostEqual(float(feeds["input"][0, 0, 0, 0]), 127 / 255)
            return [heads[name] for name in names]

        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="input", shape=[1, 3, 640, 640])],
            get_outputs=lambda: [SimpleNamespace(name=k, shape=list(v.shape)) for k, v in heads.items()],
            run=infer,
        )
        ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=lambda *a, **k: session)
        with patch.dict(sys.modules, onnxruntime=ort):
            boxes, scores, labels = float_predictor("fixture")(np.zeros((320, 640, 3), np.uint8))
            np.testing.assert_allclose(boxes, [[316, 76, 332, 92]])
            self.assertEqual(labels.tolist(), [3])
            self.assertGreater(scores[0], 0.99)
            del heads["b8"]
            with self.assertRaises(ValueError):
                float_predictor("fixture")
