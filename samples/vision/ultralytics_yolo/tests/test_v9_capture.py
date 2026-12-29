# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check integrity of the files exchanged by the board and COCO scoring host."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.evaluator import eval_v9_seg as evaluator


class CaptureIntegrity(unittest.TestCase):
    def test_capture_only_keeps_empty_images_without_loading_ground_truth_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            frame = root / "val2017/frame.png"
            self.assertTrue(cv2.imwrite(str(frame), np.zeros((2, 2, 3), np.uint8)))
            images = [dict(id=i, file_name=frame.name) for i in range(5000)]
            cats = [dict(id=i, name=str(i)) for i in range(80)]
            ann = dict(images=images, categories=cats, annotations=[{"id": 1}])
            (root / "annotations/instances_val2017.json").write_text(json.dumps(ann))
            model = root / "mock.onnx"
            model.write_bytes(b"test")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(
                mode="closed-set", variant="yolov9c-seg", labels=[c["name"] for c in cats],
                checkpoint_sha256="a" * 64, onnx_sha256=evaluator.file_digest(model))))
            args = SimpleNamespace(root=root, output=root / "out", manifest=manifest,
                                   model=model, backend="onnx", capture_only=True)
            truth = SimpleNamespace(imgs={i["id"]: i for i in images}, cats={c["id"]: c for c in cats})
            truth.createIndex = lambda: None
            truth.getImgIds = lambda: list(truth.imgs)
            truth.getCatIds = lambda: list(truth.cats)
            coco = SimpleNamespace(COCO=lambda: truth)

            def empty_prediction(frame):
                return [], np.empty(0), [], []

            with patch.dict(sys.modules, {"pycocotools.coco": coco}), \
                    patch.object(evaluator, "predictor", return_value=empty_prediction), \
                    patch.object(evaluator, "score_records") as score, redirect_stdout(io.StringIO()):
                evaluator.evaluate(args)
                score.assert_not_called()
            self.assertNotIn("annotations", truth.dataset)
            self.assertFalse((args.output / "metrics.json").exists())
            meta = json.loads((args.output / "capture.json").read_text())
            self.assertEqual(meta["images"], 5000)
            self.assertEqual(meta["records_sha256"], hashlib.sha256(b"").hexdigest())
            self.assertEqual((args.output / "records.jsonl").read_bytes(), b"")

    def test_changed_predictions_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            records = Path(temp) / "records.jsonl"
            records.write_bytes(b"{}\n")
            meta = {"records_sha256": evaluator.file_digest(records)}
            records.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Prediction digest mismatch"):
                evaluator.score_records(None, records, meta)

    def test_host_checks_full_split_and_all_input_digests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            annotation = root / "annotations/instances_val2017.json"
            annotation.write_bytes(b"{}")
            frame = root / "val2017/frame.jpg"
            frame.write_bytes(b"image")
            images = {i: {"file_name": frame.name} for i in range(5000)}
            truth = SimpleNamespace(getImgIds=lambda: list(images), imgs=images)
            digest = hashlib.sha256(annotation.read_bytes())
            digest.update((frame.name.encode() + hashlib.sha256(frame.read_bytes()).digest()) * 5000)
            meta = dict(images=5000, dataset="COCO val2017", dataset_sha256=digest.hexdigest(),
                        score_threshold=.001, nms_threshold=.7, max_det=300, pad=127)
            (root / "capture.json").write_text(json.dumps(meta))
            coco = SimpleNamespace(COCO=lambda _: truth)
            with patch.dict(sys.modules, {"pycocotools.coco": coco}), \
                    patch.object(evaluator, "score_records") as score:
                evaluator.score_capture(root, root)
                score.assert_called_once_with(truth, root / "records.jsonl", meta)
                annotation.write_bytes(b"{ }")
                with self.assertRaisesRegex(ValueError, "annotations differ"):
                    evaluator.score_capture(root, root)
                annotation.write_bytes(b"{}")
                frame.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "images or annotations differ"):
                    evaluator.score_capture(root, root)
                images.pop(4999)
                with self.assertRaisesRegex(ValueError, "full COCO"):
                    evaluator.score_capture(root, root)
                self.assertEqual(score.call_count, 1)
