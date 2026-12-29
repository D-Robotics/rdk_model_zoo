# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Capture integrity and metric fixtures without board or dataset downloads."""

import json
import numpy as np
import unittest
import tempfile
from pathlib import Path
from samples.vision.rtmpose.evaluator import evaluate as ev


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_pck_and_hand_order(self):
        truth = [1, 1, 2] * 21
        ann = dict(bbox=[0, 0, 10, 5], keypoints=truth, image_id=1)
        data = dict(images=[dict(id=1, file_name="a.jpg")], annotations=[ann])
        rows = ev.regions(data, "onehand10k", "hand-21")
        got = np.ones((1, 21, 3))
        got[0, 0, 0] = 3
        assert ev.pck(rows, got)["PCK@0.2"] == 20 / 21
        for side in ("lefthand", "righthand"):
            ann[side + "_valid"] = True
            ann[side + "_box"] = ann["bbox"]
            ann[side + "_kpts"] = truth
        assert [r[1] for r in ev.regions(data, "wholebody", "hand-21")] == [
            "lefthand",
            "righthand",
        ]
        with self.assertRaises(ValueError):
            ev.regions(data, "coco", "hand-21")

    def test_integrity(self):
        tmp_path = self.tmp
        source = {"variant": "body-17"}
        path = tmp_path / "capture.json"
        path.write_text(
            json.dumps(dict(source=source, points=np.zeros((1, 17, 3)).tolist()))
        )
        digest = ev.sha256_file(path)
        assert ev.verify(path, digest, source, 1).shape == (1, 17, 3)
        with self.assertRaises(ValueError):
            ev.verify(path, digest, {}, 1)
        with self.assertRaises(ValueError):
            ev.verify(path, digest, source, 2)
        path.write_text("{}")
        with self.assertRaises(ValueError):
            ev.verify(path, digest, source, 1)

    def test_capture_score_pair(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import cv2
        import onnx
        from onnx import helper, TensorProto

        # A static graph with centered peaks makes the inverse map observable.
        logits = np.zeros((1, 21, 512), np.float32)
        logits[:, :, 256] = 1
        nodes = [
            helper.make_node(
                "Constant", [], [name], value=onnx.numpy_helper.from_array(logits)
            )
            for name in ev.pose.NAMES
        ]
        graph = helper.make_graph(
            nodes,
            "pair",
            [
                helper.make_tensor_value_info(
                    "image", TensorProto.FLOAT, [1, 3, 256, 256]
                )
            ],
            [
                helper.make_tensor_value_info(n, TensorProto.FLOAT, list(logits.shape))
                for n in ev.pose.NAMES
            ],
        )
        a = SimpleNamespace(
            images=self.tmp,
            target="x5",
            variant="hand-21",
            dataset="onehand10k",
            model_path=self.tmp / "mock.bin",
            onnx=self.tmp / "test.onnx",
            capture=self.tmp / "capture.json",
            report=self.tmp / "report.json",
            annotations=self.tmp / "ann.json",
        )
        onnx.save(
            helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=8
            ),
            a.onnx,
        )
        a.model_path.touch()
        cv2.imwrite(str(self.tmp / "hand.png"), np.zeros((100, 100, 3), np.uint8))
        data = dict(
            images=[dict(id=1, file_name="hand.png")],
            annotations=[
                dict(image_id=1, bbox=[0, 0, 100, 100], keypoints=[50, 50, 2] * 21)
            ],
        )
        a.annotations.write_text(json.dumps(data))
        rows = ev.regions(data, a.dataset, a.variant)
        source = ev.identity(a, rows)
        with patch.object(ev.pose, "RTMPose") as model:
            model.return_value.predict.return_value = np.tile([50, 50, 1], (21, 1))
            ev.capture(a, rows, source)
            model.return_value.close.assert_called_once()
        a.sha256 = ev.sha256_file(a.capture)
        ev.score(a, rows, source)
        report = json.loads(a.report.read_text())
        self.assertEqual(report["board"], report["fp32"])
        self.assertEqual(report["fp32"]["PCK@0.2"], 1)
        a.model_path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ev.verify(a.capture, a.sha256, ev.identity(a, rows), 1)

    def test_wholebody_ignores_unlabelled_people(self):
        empty = dict(
            image_id=1,
            bbox=[0, 0, 10, 20],
            keypoints=[0] * 51,
            foot_kpts=[0] * 18,
            face_kpts=[0] * 204,
            lefthand_kpts=[0] * 63,
            righthand_kpts=[0] * 63,
        )
        labelled = dict(empty, face_kpts=[1, 2, 2] * 68)
        data = dict(
            images=[dict(id=1, file_name="a.jpg")], annotations=[empty, labelled]
        )
        rows = ev.regions(data, "wholebody", "wholebody-133")
        self.assertEqual([row[0] for row in rows], [labelled])
