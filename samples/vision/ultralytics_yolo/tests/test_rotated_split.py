# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samples.vision.ultralytics_yolo.evaluator import eval_rotated_split as rotated


class RotatedSplitTest(unittest.TestCase):
    def test_polygon_units(self):
        row, = rotated.ground_truth(b"0 0.1 0.1 0.6 0.1 0.6 0.3 0.1 0.3", 200, 100, 1)
        self.assertEqual(row[0], 0)
        self.assertAlmostEqual(row[1], 70, places=4)
        self.assertAlmostEqual(row[2], 20, places=4)
        self.assertAlmostEqual(row[3] * row[4], 2000, places=3)
        for data in [b"1 0 0 1 0 1 1", b"0 0 0 nan 1 0 1", b"0 0 0 1 0 1"]:
            with self.assertRaises(ValueError):
                rotated.ground_truth(data, 200, 100, 1)

    def test_dota_edge_polygons(self):
        data = b"1 1.00264 0.5 1.00264 0.7 0.8 0.7 0.8 0.5"
        row, = rotated.ground_truth(data, 1000, 1000, 15, dota=True)
        self.assertAlmostEqual(row[1], 901.32, places=3)
        with self.assertRaises(ValueError):
            rotated.ground_truth(data, 1000, 1000, 15)
        with self.assertRaises(ValueError):
            rotated.ground_truth(data.replace(b"1.00264", b"1.02"), 1000, 1000, 15, dota=True)

    def test_incomplete_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("dota", "scene-text"):
                with self.assertRaises(ValueError):
                    rotated.pairs(Path(tmp), key)

    def test_identical_score_and_angle_names_rejected(self):
        roles = {key: key for key in rotated.LTRBOBBContract(classes=1).required_roles}
        roles["angle_8"] = roles["cls_8"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            rotated.predictor(Path("unused"), "scene-text", "x5", "onnx", roles)
        with self.assertRaisesRegex(ValueError, "distinct"):
            rotated.predictor(Path("unused"), "scene-text", "x5", "board", roles)

    def test_board_predictor_uses_shape_binding_unless_roles_specified(self):
        captured = []

        class FakeOBB:
            def __init__(self, cfg):
                captured.append(cfg)

            def predict(self, frame):
                return []

        with mock.patch.object(rotated, "YOLO26OBB", FakeOBB):
            rotated.predictor(Path("model.hbm"), "dota", "s600", "board")
            explicit = {
                key: f"renamed_{key}"
                for key in rotated.LTRBOBBContract(classes=15).required_roles
            }
            rotated.predictor(Path("model.hbm"), "dota", "s600", "board", explicit)

        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0].contract.output_roles, {})
        self.assertEqual(captured[1].contract.output_roles, explicit)

    def test_modified_capture_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "records.jsonl").write_text("")
            meta = dict(dataset="dota", size=1024, records_sha256="stale")
            (root / "capture.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                rotated.score(root)

    def test_reference_keeps_board_detections_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            board, host = root / "board.jsonl", root / "records.jsonl"
            item = dict(image="a.jpg", predictions=[[0, .8, 2, 3, 1, 1, 0]], truth=[[0, 2, 3, 1, 1, 0]])
            expected = dict(item, predictions=[], truth=[[0, 2.1, 3, 1, 1, 0]])
            board.write_text(json.dumps(item))
            meta = dict(dataset="dota", dataset_sha256="data", images=1, size=1024, target="x5",
                        conf=.01, nms=.7, max_det=300, backend="board")

            def reference(rows, **changes):
                host.write_text("\n".join(map(json.dumps, rows)))
                ref = dict(meta, backend="onnx", records_sha256=rotated.file_digest(host), model_sha256="model")
                ref.update(changes)
                (root / "capture.json").write_text(json.dumps(ref))

            reference([expected])
            self.assertEqual(list(rotated.scoring_rows(board, meta)), [item])
            self.assertEqual(list(rotated.scoring_rows(board, meta, root)), [dict(item, truth=expected["truth"])])
            self.assertEqual(meta["reference_records_sha256"], rotated.file_digest(host))
            for rows in ([], [expected, expected], [dict(expected, image="b.jpg")], [dict(expected, truth=[[1]])]):
                reference(rows)
                with self.assertRaises(ValueError):
                    list(rotated.scoring_rows(board, meta, root))
            for key in ("dataset_sha256", "target", "backend", "conf", "records_sha256"):
                reference([expected], **{key: "incorrect"})
                with self.assertRaises(ValueError):
                    list(rotated.scoring_rows(board, meta, root))
