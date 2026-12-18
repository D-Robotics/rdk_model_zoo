# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv9 mask checks for the export environment."""
import os
import unittest


@unittest.skipUnless(os.getenv("YOLO_V9_EXPORT") == "1", "Requires the export environment")
class V9ExportTest(unittest.TestCase):
    def test_mask_order_and_prototypes(self):
        import torch
        from unittest.mock import patch
        from samples.vision.ultralytics_yolo.conversion import export_v9_seg as export_v9
        prediction = torch.zeros(1, 116, 8400)
        proto = torch.zeros(1, 32, 160, 160)
        raw = [None] * 10
        for i, side in zip((2, 5, 8), (80, 40, 20)):
            raw[i] = torch.zeros(1, side, side, 32).numpy()
        raw[-1] = torch.zeros(1, 160, 160, 32).numpy()
        with patch.object(export_v9, "verify"):
            export_v9.check(raw, prediction, proto, None)
            for i in (2, 5, 8, 9):
                raw[i][0, 0, 0, 1] = .01
                with self.assertRaises(AssertionError):
                    export_v9.check(raw, prediction, proto, None)
                raw[i][0, 0, 0, 1] = 0
