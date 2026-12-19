# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from samples.vision.ultralytics_yolo.conversion import export_human


class HumanExportTest(unittest.TestCase):
    def test_reject_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(export_human.torch, "load") as load:
            for name in ["unknown.pt", *export_human.PINS]:
                file = Path(directory) / name
                file.write_bytes(b"wrong checkpoint")
                with self.assertRaises(ValueError):
                    export_human.load(file)
            load.assert_not_called()

    def test_scale_major_order(self):
        head = SimpleNamespace()
        for j in range(2, 9):
            setattr(head, f"cv{j}", [lambda x, i=i, j=j: (i, j, x) for i in range(3)])
        values = export_human.branches(head, (8, 16, 32))
        self.assertEqual(values, tuple((i, j, 8 << i) for i in range(3) for j in range(2, 9)))

    def test_letterbox_rgb(self):
        np = export_human.np
        frame = np.full((16, 32, 3), [0, 127, 255], dtype=np.uint8)
        x = export_human.prepare(frame).numpy()
        self.assertEqual(x.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(x[0, :, 159, 0], 114 / 255)
        np.testing.assert_allclose(x[0, :, 160, 0], [1, 127 / 255, 0])
