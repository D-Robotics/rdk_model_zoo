# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import unittest


@unittest.skipUnless(os.getenv("YOLO_WORLD_EXPORT") == "1", "Requires the export environment")
class GrayscaleExportTest(unittest.TestCase):
    def test_rgb_luminance_and_neutral_pixels(self):
        import torch
        from samples.vision.ultralytics_yolo.conversion.export_grayscale import luminance
        layer = luminance()
        colors = torch.eye(3).reshape(3, 3, 1, 1)
        torch.testing.assert_close(layer(colors).flatten(), torch.tensor([.299, .587, .114]))
        gray = torch.linspace(0, 1, 256).reshape(1, 1, 16, 16)
        torch.testing.assert_close(layer(gray.expand(-1, 3, -1, -1)), gray)
