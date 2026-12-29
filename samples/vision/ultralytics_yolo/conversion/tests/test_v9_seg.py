# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv9 mask checks for the export environment."""
import unittest

# Framework-dependent suite, listed separately by host validation.
import torch


class V9ExportTest(unittest.TestCase):
    def test_mask_order_and_prototypes(self):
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

    def test_reference_image_and_nested_output(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import cv2
        import numpy as np
        from samples.vision.ultralytics_yolo.conversion import export_v9_seg as exporter


        class FakeHead:
            reg_max, nc, nm = 16, 80, 32
            stride = torch.tensor([8, 16, 32])

        model = MagicMock()
        model.float.return_value.eval.return_value.fuse.return_value = model
        model.model = [FakeHead()]
        model.names = [str(k) for k in range(80)]
        model.return_value = (torch.ones(1, 116, 8400), {"proto": torch.ones(1)})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "yolov9c-seg.pt"
            weights.write_bytes(b"test checkpoint")
            annotation = root / "instances.json"
            annotation.write_text(json.dumps({"categories": [
                {"id": i, "name": name} for i, name in enumerate(model.names)
            ]}))
            image = root / "reference.png"
            output = root / "missing" / "nested" / "export"
            pins = {weights.stem: hashlib.sha256(weights.read_bytes()).hexdigest()}

            with patch.object(exporter, "WEIGHTS", pins), \
                    patch("ultralytics.nn.modules.head.Segment", FakeHead), \
                    patch("ultralytics.YOLO", return_value=SimpleNamespace(model=model)):
                with self.assertRaisesRegex(ValueError, "Unreadable test image"):
                    exporter.convert(weights, annotation, image, output)

                self.assertTrue(cv2.imwrite(str(image), np.zeros((32, 48, 3), np.uint8)))
                with patch.object(torch.onnx, "export",
                                  side_effect=lambda model, image, path, **kwargs: Path(path).write_bytes(b"graph")) as export, \
                        patch("onnxruntime.InferenceSession"), \
                        patch.object(exporter, "check"):
                    with patch.object(exporter, "check", side_effect=ValueError("mismatch")):
                        with self.assertRaisesRegex(ValueError, "mismatch"):
                            exporter.convert(weights, annotation, image, output)
                        self.assertFalse(output.exists())
                        self.assertEqual(list(output.parent.iterdir()), [])
                    exporter.convert(weights, annotation, image, output)
                    self.assertEqual(export.call_args.kwargs["opset_version"], 17)
                    self.assertEqual(json.loads((output / "manifest.json").read_text())["opset"], 17)
                    x5 = root / "x5"
                    exporter.convert(weights, annotation, image, x5, opset=11)
                    self.assertEqual(export.call_args.kwargs["opset_version"], 11)
                    self.assertEqual(json.loads((x5 / "manifest.json").read_text())["opset"], 11)
            self.assertTrue((output / "model.onnx").is_file())
            self.assertTrue((output / "manifest.json").is_file())
