# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

import numpy as np


class ImageAttentionTest(unittest.TestCase):
    def test_opset11_attention(self):
        try:
            import torch
            import onnx
            import onnxruntime as ort
        except ImportError:
            self.skipTest("Requires PyTorch, ONNX and ONNX Runtime")
        from samples.vision.clip.conversion.export_mobileclip import export_graph

        class Encoder(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.scaled_dot_product_attention(x, x + 1, x * 2)

        x = torch.randn((1, 3, 7, 8), generator=torch.Generator().manual_seed(42))
        model = torch.jit.trace(Encoder().eval(), x)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.onnx"
            export_graph(model, x, path, "image", 11, False)
            graph = onnx.load(path)
            onnx.checker.check_model(graph)
            self.assertEqual(graph.opset_import[0].version, 11)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            engine = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            for sample in (x, x.flip(3)):
                actual, = engine.run(None, {"image": sample.numpy()})
                np.testing.assert_allclose(actual, model(sample).numpy(), rtol=1e-5, atol=1e-5)

    def test_causal_attention_is_rejected(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")
        from samples.vision.clip.conversion.export_mobileclip import export_graph

        class Causal(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)

        x = torch.ones(1, 2, 3, 4)
        model = torch.jit.trace(Causal().eval(), x)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "unmasked MobileCLIP2"):
                export_graph(model, x, Path(folder) / "causal.onnx", "image", 11, False)
