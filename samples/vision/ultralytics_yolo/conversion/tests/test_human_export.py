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

    def test_calibration_matches_rounded_letterbox(self):
        from samples.vision.ultralytics_yolo.conversion.prepare_human_calibration import generate

        cv2, np = export_human.cv2, export_human.np
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            frame = np.full((9, 17, 3), [10, 32, 254], np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "a.png"), frame))
            generate(root, root / "cal")
            image = cv2.imread(str(root / "cal/images/00000.png"))
            np.testing.assert_array_equal(image[149, 0], [114] * 3)
            np.testing.assert_array_equal(image[150, 0], frame[0, 0])
            np.testing.assert_array_equal(image[488, 0], frame[0, 0])
            np.testing.assert_array_equal(image[489, 0], [114] * 3)
            with self.assertRaises(FileExistsError):
                generate(root, root / "cal")

    def test_calibration_rejects_partial_inputs(self):
        from samples.vision.ultralytics_yolo.conversion.prepare_human_calibration import generate

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in (None, "broken.jpg"):
                if name:
                    (root / name).write_bytes(b"invalid")
                with self.assertRaises(ValueError):
                    generate(root, root / "cal")
                self.assertFalse((root / "cal").exists())
