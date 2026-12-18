# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the compact stereo volume with upstream fractional cost updates."""

import os
import sys
import unittest
from pathlib import Path


if os.getenv("YOLO26_S3D_SOURCE"):
    sys.path.insert(0, os.environ["YOLO26_S3D_SOURCE"])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ultralytics.nn.modules.block import StereoCostVolume


class StereoTest(unittest.TestCase):
    def test_fractional_disparities(self):
        from export_yolo26_s3d_bpu import cost_volume

        torch.manual_seed(42)
        volume = StereoCostVolume(16, num_levels=6, groups=4).eval()
        with torch.no_grad():
            for width in (16, 32):
                pair = (torch.randn(1, 16, 16, width), torch.randn(1, 16, 16, width))
                offsets = torch.tensor([0., 0.25, 1., 1.5, width - 0.5, width + 1.])
                volume.d_norm.copy_(offsets / width)
                torch.testing.assert_close(cost_volume(volume, pair), volume(pair))

    def test_stereo_auxiliary_order(self):
        from types import SimpleNamespace
        from export_yolo26_s3d_bpu import full_head

        packed = torch.arange(84).reshape(1, 84, 1)
        keys = ("det", "lr_distance", "dimensions", "orientation", "depth_bins", "lr_logvar", "proj_offset")
        parts = dict(zip(keys, torch.split(packed, (7, 1, 3, 6, 64, 1, 2), dim=1)))
        module = SimpleNamespace(one2many={}, forward_head=lambda x: parts, _inference=lambda pred: pred["det"])
        torch.testing.assert_close(full_head(module, None), packed)


class StereoDecodeTest(unittest.TestCase):
    def test_unpack(self):
        import numpy as np
        from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import unpack

        raw = np.zeros((1, 84, 9828), dtype=np.float32)
        grid = torch.linspace(1., 4., 64)
        raw[:, 81:] = np.array([1., 2., 3.])[:, None]
        pred = unpack(raw, grid)
        torch.testing.assert_close(pred["depth"], torch.full((1, 1, 9828), 2.5))
        self.assertEqual(pred["lr_logvar"][0, 0, 0].item(), 1.)
        self.assertEqual(pred["proj_offset"][0, :, 0].tolist(), [2., 3.])
        with self.assertRaises(ValueError):
            unpack(raw[:, :81], grid)
        with self.assertRaises(ValueError):
            unpack(raw, grid.flip(0))
