# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export RT-DETR with a separately testable multi-scale decoder boundary."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from ultralytics import RTDETR


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = model.model[:-1]
        self.saved = set(model.save)
        self.indices = model.model[-1].f

    def forward(self, images):
        x, saved = images, []
        for layer in self.layers:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [
                    x if i == -1 else saved[i] for i in layer.f
                ]
            x = layer(x)
            saved.append(x if layer.i in self.saved else None)
        return tuple(saved[i] for i in self.indices)


class Decoder(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, p3, p4, p5):
        _, raw = self.head([p3, p4, p5])
        boxes, logits = raw[:2]
        return torch.cat((boxes.squeeze(0), logits.squeeze(0).sigmoid()), dim=2)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def export(weights, output, encoder_opset=17):
    if not weights.is_file() or output.exists():
        raise ValueError("Expected local weights and a new output directory")
    torch.backends.mha.set_fastpath_enabled(False)
    model = RTDETR(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    if head.nc != 80 or head.num_queries != 300 or len(head.f) != 3:
        raise ValueError("Expected a 300-query COCO RT-DETR head")
    encoder = Encoder(model).eval()
    decoder = Decoder(head).eval()
    features = ["p3", "p4", "p5"]
    image = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(26))
    expected, raw = model(image)
    maps = encoder(image)
    scores = decoder(*maps)
    torch.testing.assert_close(head.postprocess(scores[:, :, :4], scores[:, :, 4:]), expected)
    torch.testing.assert_close(scores[:, :, :4], raw[0].squeeze(0))
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        torch.onnx.export(encoder, image, str(root / "encoder.onnx"), opset_version=encoder_opset,
                          input_names=["images"], output_names=features, dynamo=False)
        torch.onnx.export(decoder, maps, str(root / "decoder.onnx"), opset_version=17,
                          input_names=features, output_names=["queries"], dynamo=False)
        enc = session(root / "encoder.onnx")
        dec = session(root / "decoder.onnx")
        values = enc.run(features, {"images": image.numpy()})
        for name, original, converted in zip(features, maps, values):
            print(name, converted.shape, np.max(np.abs(original.numpy() - converted)))
            np.testing.assert_allclose(converted, original.numpy(), rtol=2e-3, atol=2e-4)
        out, = dec.run(None, dict(zip(features, values)))
        if out.shape != (1, 300, 84) or not np.isfinite(out).all():
            raise ValueError("Unexpected decoder outputs")
        # TopK can permute near-tied queries. Require a bijection of complete
        # 84-value rows, never an independent sort of boxes and class scores.
        reference = scores.numpy()[0]
        rows, cols = linear_sum_assignment(cdist(reference, out[0], metric="chebyshev"))
        np.testing.assert_allclose(out[0, cols], reference[rows], atol=1e-3, rtol=1e-3)
        print("queries reordered", int((rows != cols).sum()),
              "max_abs", float(np.max(np.abs(out[0, cols] - reference[rows]))))
        manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [weights, root / "encoder.onnx", root / "decoder.onnx"]}
        (root / "sha256.json").write_text(json.dumps(manifest, indent=2))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--encoder-opset", type=int, choices=(11, 17), default=17,
                        help="Encoder ONNX opset for the target compiler. The CPU decoder uses opset 17.")
    args = parser.parse_args()
    export(args.weights, args.output, args.encoder_opset)
