# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the Market-1501 checkpoint as a 448-square normalized descriptor."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import ReidModel

from export_yolo26_reid_bpu import export


def convert(weights, reference, output):
    if len({p.resolve() for p in (weights, reference, output)}) != 3:
        raise ValueError("Use distinct checkpoint, float ONNX and BPU input paths")
    yolo = YOLO(str(weights))
    model = yolo.model.float().eval()
    if not isinstance(model, ReidModel) or model.model[-1].embed_dim != 512:
        raise ValueError("Expected a YOLO26-ReID model with 512 features")
    if yolo.ckpt["train_args"]["imgsz"] != 448 or "market-1501" not in str(
        yolo.ckpt["train_args"]["data"]
    ).lower():
        raise ValueError("Expected a 448-pixel Market-1501 checkpoint")
    with TemporaryDirectory(dir=reference.parent) as tmp, torch.no_grad():
        path = Path(tmp) / "normalized.onnx"
        crops = torch.rand(3, 3, 448, 448, generator=torch.Generator().manual_seed(26))
        embeddings = [model(crop[None])[0].numpy() for crop in crops]
        model.model[-1].export = True
        torch.onnx.export(model, crops[:1], str(path), opset_version=17, dynamo=False,
                          input_names=["images"], output_names=["embeddings"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for crop, expected in zip(crops, embeddings):
            actual, = session.run(None, {"images": crop[None].numpy()})
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4, equal_nan=False)
            print(f"PyTorch vs ONNX max_abs={np.abs(actual - expected).max():.8g}")
        export(path, output)
        path.replace(reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.weights, args.reference, args.output)
