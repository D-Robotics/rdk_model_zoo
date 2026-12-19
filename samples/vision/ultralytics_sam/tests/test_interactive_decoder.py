# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Test the interactive image decoder interface without a pretrained checkpoint."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in
                         ("torch", "ultralytics", "onnx", "onnxruntime")), "Requires SAM export dependencies")
class TestInteractiveDecoder(unittest.TestCase):
    def test_sam3_box(self):
        self.check_decoder(True)

    def test_sam2_box(self):
        self.check_decoder(False)

    def check_decoder(self, sam3):
        import onnxruntime as ort
        import torch
        import ultralytics
        if ultralytics.__version__ != "8.4.153":
            self.skipTest("Uses the Ultralytics 8.4.153 interactive architecture")
        from ultralytics.models.sam import build_sam3
        from ultralytics.models.sam.build import build_sam2_t
        from samples.vision.ultralytics_sam.conversion.modules import Decoder

        with torch.random.fork_rng(devices=[]), torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(123)
            # Instantiate only the architecture. No model files or network access.
            if sam3:
                with patch.object(build_sam3, "_load_checkpoint", side_effect=lambda model, *a, **kw: model):
                    model = build_sam3.build_interactive_sam3(None, with_backbone=False)
                side, grid = 1008., 72
            else:
                model = build_sam2_t()
                side, grid = 1024., 64
            decoder = Decoder(model, True).eval()
            self.assertEqual((decoder.side, decoder.grid), (side, (grid, grid)))
            features = (torch.randn(1, 256, grid, grid), torch.randn(1, 32, grid * 4, grid * 4),
                        torch.randn(1, 64, grid * 2, grid * 2))
            boxes = (torch.tensor([[0., 0., side, side]]), torch.tensor([[17.25, 62., 533., 805.5]]))
            names = ["box", "embedding", "high_4", "high_8"]
            refs = []
            for box in boxes:
                points = (box.reshape(1, 2, 2), torch.tensor([[2, 3]], dtype=torch.int32))
                sparse, dense = model.sam_prompt_encoder(points=points, boxes=None, masks=None)
                native = model.sam_mask_decoder.predict_masks(
                    features[0], model.sam_prompt_encoder.get_dense_pe(), sparse, dense,
                    repeat_image=False, high_res_features=list(features[1:]))[:2]
                self.assertEqual(native[0].shape, (1, 4, grid * 4, grid * 4))
                self.assertEqual(native[1].shape, (1, 4))
                torch.testing.assert_close(decoder(box, *features), native)
                refs.append(native)
            for opset in (11, 17):
                path = str(Path(tmp) / f"decoder-{opset}.onnx")
                torch.onnx.export(decoder, (boxes[0], *features), path, opset_version=opset,
                                  input_names=names, output_names=["masks", "scores"], dynamo=False)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
                for box, native in zip(boxes, refs):
                    inputs = dict(zip(names, [v.numpy() for v in (box, *features)]))
                    outputs = session.run(["masks", "scores"], inputs)
                    for out, ref in zip(outputs, native):
                        np.testing.assert_allclose(out, ref.numpy(), atol=1e-4, rtol=1e-4)
