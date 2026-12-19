# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from samples.vision.ultralytics_yolo.conversion.open_images import class_ids, resolve_ids


class OpenImagesIDs(unittest.TestCase):
    def setUp(self):
        self.labels = [f"class-{i}" for i in range(601)]
        self.rows = [(f"/m/{i}", label) for i, label in enumerate(self.labels)]

    def test_checkpoint_order(self):
        actual = resolve_ids(reversed(self.rows), self.labels)
        self.assertEqual(actual, [mid for mid, _ in self.rows])

    def test_alias_or_duplicate_is_rejected(self):
        for replacement in [("/m/600", "unknown"), ("/m/3", "class-600"),
                            ("/m/600", "class-5")]:
            with self.assertRaises(ValueError):
                resolve_ids(self.rows[:-1] + [replacement], self.labels)

    def test_unpinned_descriptions_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "descriptions.csv"
            path.write_text("LabelName,DisplayName\n")
            with self.assertRaises(ValueError):
                class_ids(path, self.labels)
