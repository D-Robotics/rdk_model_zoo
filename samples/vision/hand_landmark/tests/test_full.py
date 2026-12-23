"""Offline fixtures for full-split scoring and visibility-aware matching."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from samples.vision.hand_landmark.evaluator import full, multihand, pins, score
from utils.py_utils.assets import sha256_file


class FullEvaluation(unittest.TestCase):
    def setUp(self):
        self.xy = np.c_[np.arange(21) * 5, np.arange(21) * 3]
        self.xyz = np.c_[self.xy, np.arange(21)]
        self.record = dict(
            image="example.jpg", xy=self.xy.tolist(), xyz=self.xyz.tolist()
        )
        self.hand = dict(
            landmarks=self.xyz.tolist(), label="Left", handedness=0.1, hand_flag=0.9
        )

    def test_oracle(self):
        roi = full.oracle(self.xy)
        a = roi.matrix()
        aligned = np.linalg.solve(a[:, :2], (self.xy - a[:, 2]).T).T
        self.assertAlmostEqual(aligned[0, 0], aligned[9, 0])
        self.assertLess(aligned[9, 1], aligned[0, 1])
        self.assertTrue(np.all((aligned > 0) & (aligned < 224)))

    def test_score_misses_and_common_subset(self):
        outputs = [
            dict(pipeline=self.hand),
            dict(pipeline=None),
            dict(pipeline=dict(self.hand, hand_flag=0.49)),
        ]
        base = score.measure([self.record] * 3, outputs, "pipeline")
        for name in ("PCK@0.2", "PCK@0.1", "PCK@0.05", "AUC", "detection_rate"):
            self.assertAlmostEqual(base[0][name], 1 / 3)
        self.assertEqual(base[0]["EPE_px"], 0)
        self.assertEqual(base[0]["relative_z_mae"], 0)
        self.assertEqual(base[0]["palm_miss"], 1)
        self.assertEqual(base[0]["presence_miss"], 1)
        other = score.measure([self.record] * 3, [dict(pipeline=None)] * 3, "pipeline")
        result = score.compare(base, other)
        self.assertFalse(result["relative_pass"])
        self.assertEqual(result["shared"]["lost"], 1)
        self.assertIsNone(result["shared"]["board_epe"])

    def test_batch_identity_and_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "00000.json.gz"
            identity = dict(models=["one", "two"])
            path.write_bytes(
                gzip.compress(
                    json.dumps(dict(identity=identity, rows=[self.record])).encode()
                )
            )
            sums = root / "hashes"
            sums.write_text(f"{sha256_file(path)}  {path.name}\n")
            self.assertEqual(
                score.read_run(root, sums, identity, [self.record]), [self.record]
            )
            with self.assertRaisesRegex(ValueError, "identity"):
                score.read_run(root, sums, dict(models=["other", "two"]), [self.record])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                score.read_run(root, sums, identity, [self.record])

    def test_visibility_and_label_independent_matching(self):
        visible = [True] * 20 + [False]
        first = dict(self.record, label="Left", visible=visible)
        second = dict(first, label="Right", xy=(self.xy + 150).tolist())
        shifted = dict(self.hand, landmarks=(self.xyz + 150).tolist())
        result = multihand.summarize(
            [dict(hands=[first, second]), dict(hands=[])],
            [[shifted, self.hand], [self.hand]],
        )
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["pck_02"], 1)
        self.assertEqual(result["precision"], 2 / 3)
        self.assertEqual(result["side_accuracy"], 0.5)
        self.assertEqual(result["empty_false_positives"], 1)
        self.assertEqual(len(multihand.match([first, first], [self.hand])), 1)

    def test_wholebody_convention_and_visibility(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "image.jpg"
            image.write_bytes(b"fixture")
            row = dict(
                image_id=4,
                lefthand_valid=True,
                righthand_valid=False,
                lefthand_kpts=self.xyz.flatten().tolist(),
            )
            annotations = root / "annotations.json"
            annotations.write_text(
                json.dumps(
                    dict(
                        images=[
                            dict(id=4, file_name=image.name),
                            dict(id=9, file_name="ignored.jpg"),
                        ],
                        annotations=[row, dict(row, iscrowd=True)],
                    )
                )
            )
            records = list(multihand.wholebody(annotations, root))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["sha256"], sha256_file(image))
            (hand,) = records[0]["hands"]
            self.assertEqual(hand["label"], "Right")
            self.assertEqual(hand["visible"], [False] + [True] * 20)

    def test_relative_limits_and_labels(self):
        ref = score.measure([self.record], [dict(pipeline=self.hand)], "pipeline")
        metrics = dict(ref[0], EPE_px=10)
        board = dict(metrics, EPE_px=11.5)
        for key in ("PCK@0.2", "PCK@0.1", "AUC", "detection_rate"):
            with self.subTest(key=key):
                board[key] = 0.96
                self.assertTrue(
                    score.compare((metrics, ref[1]), (board, ref[1]))["relative_pass"]
                )
                board[key] = 0.9599
                self.assertFalse(
                    score.compare((metrics, ref[1]), (board, ref[1]))["relative_pass"]
                )
                board[key] = 1.0
        board["EPE_px"] = 11.501
        self.assertFalse(
            score.compare((metrics, ref[1]), (board, ref[1]))["relative_pass"]
        )
        with self.assertRaisesRegex(ValueError, "Invalid prediction"):
            score.measure(
                [self.record],
                [dict(pipeline=dict(self.hand, label="Right"))],
                "pipeline",
            )

    def test_local_artifact_pins(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / f"{name}.bin" for name in ("palm", "landmark")]
            manifest = {}
            for p in paths:
                p.write_bytes(p.name.encode())
                model = root / f"{p.stem}_11.onnx"
                model.write_bytes(model.name.encode())
                manifest[model.name] = {"sha256": sha256_file(model)}
            (root / "manifest.json").write_text(json.dumps(manifest))
            labels = root / "labels.json"
            labels.write_text("[]")
            self.assertEqual(
                pins.expected(labels, root, "x5", paths)["x5"],
                list(map(sha256_file, paths)),
            )
            with self.assertRaisesRegex(ValueError, "distinct"):
                pins.expected(labels, root, "x5", [paths[0]] * 2)
            paths[1].write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                pins.expected(labels, root, "x5", paths)
