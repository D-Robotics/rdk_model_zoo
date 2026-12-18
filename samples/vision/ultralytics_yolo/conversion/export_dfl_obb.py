# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export YOLOv8/11 DOTA heads to the existing distance/radian OBB runtime."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import OBB
from ultralytics.utils.tal import dist2rbox, make_anchors


def direct_heads(head, features):
    outputs = []
    for i, x in enumerate(features):
        batch, _, h, w = x.shape
        logits = head.cv3[i](x)
        bins = head.cv2[i](x).reshape(batch, 4 * head.reg_max, h * w)
        distances = head.dfl(bins).reshape(batch, 4, h, w)
        angle = (head.cv4[i](x).sigmoid() - 0.25) * math.pi
        outputs.extend(t.permute(0, 2, 3, 1) for t in (logits, distances, angle))
    return tuple(outputs)


def reconstruct(outputs, strides):
    """Rebuild upstream pre-NMS xywh, scores and angles from exported NHWC heads."""
    levels = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs]
    anchors, scales = make_anchors(levels[::3], strides, 0.5)
    logits, distances, angles = [
        torch.cat([t.flatten(2) for t in levels[i::3]], dim=2) for i in range(3)
    ]
    boxes = dist2rbox(distances, angles, anchors.T, dim=1) * scales.T
    return torch.cat((boxes, logits.sigmoid(), angles), dim=1)


@torch.no_grad()
def convert(weights, output, size):
    if not weights.is_file() or weights.resolve() == output.resolve():
        raise ValueError("Provide local weights and a distinct output")
    if size < 32 or size % 32:
        raise ValueError("Input side must be a positive multiple of 32")
    model = YOLO(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    if (type(head) is not OBB or head.nc != 15 or head.reg_max != 16 or head.ne != 1
            or head.stride.tolist() != [8, 16, 32]):
        raise ValueError("Expected a 15-class DFL DOTA OBB checkpoint")
    sample = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(11))
    expected = model(sample)[0]
    head.forward = MethodType(direct_heads, head)
    names = [f"{kind}_{stride}" for stride in (8, 16, 32) for kind in ("cls", "box", "angle")]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "obb.onnx"
        torch.onnx.export(model, sample, str(path), input_names=["images"], output_names=names,
                          opset_version=17, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        raw = session.run(names, {"images": sample.numpy()})
        for i, value in enumerate(raw):
            side = size // (8 << (i // 3))
            if value.shape != (1, side, side, (15, 4, 1)[i % 3]) or not np.isfinite(value).all():
                raise ValueError(f"Unexpected {names[i]} shape or nonfinite data: {value.shape}")
        result = reconstruct(raw, head.stride)
        for field, sl, atol in [("xywh", slice(4), 0.01), ("scores", slice(4, 19), 1e-5),
                                ("angle", slice(19, 20), 1e-5)]:
            actual, target = result[:, sl], expected[:, sl]
            torch.testing.assert_close(actual, target, atol=atol, rtol=1e-4)
            print(f"{field} max_abs={(actual-target).abs().max().item():.8g}")
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--imgsz", default=1024, type=int)
    args = parser.parse_args()
    convert(args.weights, args.output, args.imgsz)
