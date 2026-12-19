# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.evaluator.eval_open_images import detections


class OpenImagesPredictions(unittest.TestCase):
    def test_last_label_and_clip(self):
        boxes = [[-2, 0, 7, 8], [0, 4, 1, 9]]
        self.assertEqual(detections((boxes, [.3, .8], [600, 0]), (4, 6)),
                         [[[0, 0, 6, 4]], [.3], [600]])

    def test_invalid_label(self):
        for label in (-1, .1, 601):
            with self.assertRaises(ValueError):
                detections(([[0, 0, 1, 1]], [.5], [label]), (4, 6))

    def test_empty(self):
        self.assertEqual(detections((np.empty((0, 4)), [], np.empty(0, int)), (2, 2)),
                         [[], [], []])

    def test_cap_by_confidence(self):
        _, scores, labels = detections(([[0, 0, 1, 1]] * 301, np.arange(301) / 300,
                                        np.arange(301)), (4, 6))
        self.assertEqual(labels, list(range(300, 0, -1)))
        self.assertEqual(len(scores), 300)


class CompactOpenImagesMetricsTests(unittest.TestCase):
    def test_invalid_inputs(self):
        from samples.vision.ultralytics_yolo.evaluator.open_images_metrics import OpenImagesAPAccumulator

        acc = OpenImagesAPAccumulator(names={0: "one", 1: "two"}, capacity=2)
        valid = dict(tp=np.zeros((1, 10), dtype=bool), conf=np.array([.5], np.float32),
                     pred_cls=np.array([0], np.int64), target_cls=np.array([1], np.int64))
        for invalid in (
            dict(valid, tp=np.zeros((1, 9), dtype=bool)),
            dict(valid, tp=np.zeros((1, 10), dtype=np.int64)),
            dict(valid, conf=np.array([float("nan")], np.float32)),
            dict(valid, conf=np.array([1.1], np.float32)),
            dict(valid, conf=np.array([.5], np.float64)),
            dict(valid, pred_cls=np.array([2], np.int64)),
            dict(valid, pred_cls=np.array([0.5])),
            dict(valid, target_cls=np.array([-1], np.int64)),
            dict(valid, target_cls=np.array([[1]], np.int64)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                acc.update_stats(invalid)
        with self.assertRaises(ValueError):
            acc.update_stats({})
        # Invalid inputs must not partially update the accumulator.
        self.assertEqual(acc.size, 0)
        np.testing.assert_array_equal(acc.targets, [0, 0])
        acc.update_stats(valid)
        acc.update_stats(valid)
        with self.assertRaises(ValueError):
            acc.update_stats(valid)

    def test_matches_upstream_on_global_ties_and_absent_classes(self):
        try:
            from ultralytics.utils.metrics import DetMetrics
        except ImportError:
            self.skipTest("Ultralytics host scoring dependencies are unavailable")
        from samples.vision.ultralytics_yolo.evaluator.open_images_metrics import OpenImagesAPAccumulator

        names = dict(enumerate(["a", "b", "no predictions", "no labels"]))
        original = DetMetrics(names=names)
        compact = OpenImagesAPAccumulator(names=names, capacity=10000)
        random = np.random.default_rng(42)
        for image in range(80):
            count = int(random.integers(0, 100))
            labels = random.choice(np.array([0, 1, 3], np.int64), count)
            # Force empty and no-target images, and cross-class ties.
            conf = random.choice(np.array([.001, .1, .2, .5, .9], np.float32), count)
            truth = random.integers(0, 3, int(random.integers(0, 60)), dtype=np.int64)
            tp = (random.random((count, 10)) < .2) & (labels[:, None] != 3)
            stat = dict(tp=tp, conf=conf, pred_cls=labels, target_cls=truth,
                        target_img=np.unique(truth), im_name=str(image))
            original.update_stats(stat)
            compact.update_stats(stat)
        original.process()
        compact.process()
        np.testing.assert_array_equal(compact.box.ap_class_index, [0, 1, 2])
        np.testing.assert_array_equal(compact.box.ap_class_index, original.box.ap_class_index)
        np.testing.assert_array_equal(compact.box.all_ap, original.box.all_ap)
        np.testing.assert_array_equal(compact.box.all_ap[2], np.zeros(10))
        self.assertEqual((compact.box.map, compact.box.map50, compact.box.map75),
                         (original.box.map, original.box.map50, original.box.map75))

    def test_no_detections_retains_labeled_classes(self):
        try:
            from ultralytics.utils.metrics import DetMetrics
        except ImportError:
            self.skipTest("Ultralytics host scoring dependencies are unavailable")
        from samples.vision.ultralytics_yolo.evaluator.open_images_metrics import OpenImagesAPAccumulator

        names = {0: "one", 1: "two", 2: "absent"}
        original = DetMetrics(names=names)
        compact = OpenImagesAPAccumulator(names=names, capacity=300)
        stat = dict(tp=np.empty((0, 10), dtype=bool), conf=np.empty(0, np.float32),
                    pred_cls=np.empty(0, np.int64), target_cls=np.array([0, 1], np.int64),
                    target_img=np.array([0, 1], np.int64), im_name="empty")
        original.update_stats(stat)
        compact.update_stats(stat)
        original.process()
        compact.process()
        np.testing.assert_array_equal(compact.box.ap_class_index, [0, 1])
        np.testing.assert_array_equal(compact.box.all_ap, original.box.all_ap)
        self.assertEqual(compact.box.map, 0.)

    def test_score_capture_metrics_json_matches_default(self):
        try:
            from ultralytics.utils.metrics import DetMetrics
        except ImportError:
            self.skipTest("Ultralytics host scoring dependencies are unavailable")
        import gzip
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import cv2
        from samples.vision.ultralytics_yolo.evaluator import eval_open_images as e

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "validation").mkdir()
            keys = [f"{i:016x}" for i in range(6)]
            meta = dict(dataset="Open Images V7", labels=["a", "b", "c", "d"],
                        label_ids=["0", "1", "2", "3"], input_side=640, strides=[8, 16, 32],
                        onnx_sha256="a" * 64, variant="fixture")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(meta))
            (root / e.BOXES).write_text("ImageID,LabelName,XMin,YMin,XMax,YMax\n"
                f"{keys[0]},0,.1,.1,.5,.5\n{keys[1]},0,.1,.1,.5,.5\n"
                f"{keys[3]},2,.2,.2,.8,.8\n{keys[4]},3,.1,.1,.2,.2\n")
            capture = root / "capture"
            low_memory = root / "low_memory"
            capture.mkdir()
            low_memory.mkdir()
            archive = capture / "00000-00006.jsonl.gz"
            with gzip.open(archive, "wt") as stream:
                print(json.dumps(dict(model_sha256="a" * 64, manifest_sha256=e.digest(manifest),
                                      backend="onnx", score=e.SCORE, nms=e.NMS, max_det=300,
                                      start=0, count=6)), file=stream)
                for i, key in enumerate(keys):
                    frame = root / "validation" / (key + ".jpg")
                    cv2.imwrite(str(frame), np.zeros((100, 100, 3), np.uint8))
                    boxes, conf, labels = [[10., 10., 50., 50.], [50., 50., 90., 90.], [20., 20., 80., 80.]], [.5] * 3, [0, 1, 2]
                    if i == 2:
                        boxes, conf, labels = [], [], []
                    prediction = e.detections((np.asarray(boxes, np.float32).reshape(-1, 4),
                                               np.asarray(conf, np.float32), np.asarray(labels, np.int64)), (100, 100))
                    print(json.dumps([key, e.digest(frame), 100, 100, *prediction]), file=stream)
            (low_memory / archive.name).symlink_to(archive)
            with patch.object(e, "COUNT", len(keys)), patch.object(e, "PINS", {e.BOXES: e.digest(root / e.BOXES)}), \
                    patch.object(e, "contract", return_value=(meta, keys)):
                e.score(root, manifest, capture)
                e.score(root, manifest, low_memory, low_memory=True)
            self.assertEqual((capture / "metrics.json").read_bytes(), (low_memory / "metrics.json").read_bytes())
