# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv5 v7 export environment regression coverage."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
# Framework-dependent suite, listed separately by host validation.
import torch
import numpy as np


from samples.vision.yolov5.conversion import export_v7_seg as exporter


class V7ExportTest(unittest.TestCase):
    def test_export_creates_nested_output(self):
        class FakeHead:
            nc, nm, na = 80, 32, 3
            stride = torch.tensor([8, 16, 32])
            anchors = torch.ones(3, 3, 2)

        model = MagicMock()
        model.float.return_value.eval.return_value = model
        model.model = [FakeHead()]
        proto = torch.zeros(1, 32, 16, 16)
        raw = [torch.zeros(1, 3, side, side, 117) for side in (8, 4, 2)]
        targets = [t.permute(0, 2, 3, 1, 4).flatten(3) for t in raw] + [proto.permute(0, 2, 3, 1)]
        model.side_effect = [(None, proto, raw)] * 2 + [targets] * 2
        modules = {"models.yolo": SimpleNamespace(Segment=FakeHead),
                   "utils.augmentations": SimpleNamespace(letterbox=lambda frame, *_, **__: (frame, None, None))}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((640, 640, 3), np.uint8)))
            output = root / "missing" / "nested" / "export"
            with patch.object(exporter, "verify_source", return_value="digest"), \
                    patch.dict(sys.modules, modules), patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()), \
                    patch.object(torch, "load", return_value={"model": model}), patch.object(torch, "set_num_threads"), \
                    patch.object(torch.onnx, "export",
                                 side_effect=lambda model, image, path, **kwargs: Path(path).write_bytes(b"graph")), \
                    patch("onnxruntime.InferenceSession") as session:
                session.return_value.run.return_value = [t.numpy() for t in targets]
                exporter.export(root, root / "weights.pt", image, output)
            self.assertTrue((output / "model.onnx").is_file())
            self.assertTrue((output / "manifest.json").is_file())
