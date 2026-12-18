# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the compact stereo volume with upstream fractional cost updates."""

import os
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("YOLO26_S3D_SOURCE"), "Set YOLO26_S3D_SOURCE to the pinned S3D checkout")
class StereoTest(unittest.TestCase):
    def test_fractional_disparities(self):
        sys.path[:0] = [os.environ["YOLO26_S3D_SOURCE"], str(Path(__file__).resolve().parents[1])]
        import torch
        from export_yolo26_s3d_bpu import StereoCostVolume, cost_volume

        torch.manual_seed(42)
        volume = StereoCostVolume(16, num_levels=6, groups=4).eval()
        with torch.no_grad():
            for width in (16, 32):
                pair = (torch.randn(1, 16, 16, width), torch.randn(1, 16, 16, width))
                offsets = torch.tensor([0., 0.25, 1., 1.5, width - 0.5, width + 1.])
                volume.d_norm.copy_(offsets / width)
                torch.testing.assert_close(cost_volume(volume, pair), volume(pair))

    def test_stereo_auxiliary_order(self):
        sys.path[:0] = [os.environ["YOLO26_S3D_SOURCE"], str(Path(__file__).resolve().parents[1])]
        import torch
        from types import SimpleNamespace
        from export_yolo26_s3d_bpu import full_head

        packed = torch.arange(84).reshape(1, 84, 1)
        keys = ("det", "lr_distance", "dimensions", "orientation", "depth_bins", "lr_logvar", "proj_offset")
        parts = dict(zip(keys, torch.split(packed, (7, 1, 3, 6, 64, 1, 2), dim=1)))
        module = SimpleNamespace(one2many={}, forward_head=lambda x: parts, _inference=lambda pred: pred["det"])
        torch.testing.assert_close(full_head(module, None), packed)
