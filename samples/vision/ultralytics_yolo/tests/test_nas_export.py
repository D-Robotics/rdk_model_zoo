# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Small, weight-free checks of YOLO-NAS head conversion."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    import onnxruntime
    import ultralytics
except ImportError:
    raise unittest.SkipTest("Requires the ONNX export environment")

from samples.vision.ultralytics_yolo.conversion.export_nas import convert, raw_heads


class TestNASExport(unittest.TestCase):
    def test_inclusive_last_bin_and_side_order(self):
        def predict(x):
            reg = torch.full((1, 4, 4, *x.shape[2:]), -100.0)
            for side in range(4):
                reg[:, side, side] = 0
            return reg.flatten(1, 2), x

        head = SimpleNamespace(reg_max=3, proj_conv=torch.arange(4.).view(1, 4, 1, 1),
                               head1=predict, head2=predict, head3=predict)
        features = [torch.randn(1, 80, size, size) for size in (4, 2, 1)]
        outputs = raw_heads(head, features)
        self.assertEqual(len(outputs), 6)
        for i, feature in enumerate(features):
            torch.testing.assert_close(outputs[2*i], feature.permute(0, 2, 3, 1))
            boxes = outputs[2*i+1]
            torch.testing.assert_close(boxes, torch.arange(4.).expand_as(boxes))

    def test_bad_digest_before_load(self):
        with TemporaryDirectory() as directory, patch.object(torch, "load") as load:
            root = Path(directory)
            weights = root / "yolo_nas_s.pt"
            weights.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                convert(weights, root / "out.onnx", None, None, 11)
            load.assert_not_called()
