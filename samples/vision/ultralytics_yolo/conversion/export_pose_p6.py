# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the four raw YOLOv8x-Pose-P6 scales and check the decoded graph."""
import argparse
import hashlib
import json
from pathlib import Path
from types import MethodType

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.conversion.export_monkey_patch import Pose_forward

WEIGHTS = "319004a4a2fe2da6734f881fe628f5825e5864f59a990e0faa90f7cbe30f4842"
STRIDES = (8, 16, 32, 64)
NAMES = [f"{role}_{s}" for s in STRIDES for role in ("cls", "box", "kpts")]


def decode_raw(outputs):
    import torch

    levels = []
    for i, stride in enumerate(STRIDES):
        grid = 1280 // stride
        cls, box, pts = outputs[i * 3:i * 3 + 3]
        for x, channels in zip((cls, box, pts), (1, 64, 51)):
            if tuple(x.shape) != (1, grid, grid, channels):
                raise ValueError("Unexpected raw P6 tensor shape")
        y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        anchor = torch.stack((x, y), -1).reshape(1, -1, 2).float()
        distances = box.reshape(1, -1, 4, 16).softmax(-1) @ torch.arange(16).float()
        lo = anchor + 0.5 - distances[..., :2]
        hi = anchor + 0.5 + distances[..., 2:]
        pts = pts.reshape(1, -1, 17, 3)
        xy = (pts[..., :2] * 2 + anchor.unsqueeze(2)) * stride
        keypoints = torch.cat((xy, pts[..., 2:].sigmoid()), -1).flatten(2)
        levels.append(torch.cat(((lo + hi) * (stride / 2), (hi - lo) * stride,
                                 cls.reshape(1, -1, 1).sigmoid(), keypoints), -1))
    return torch.cat(levels, 1).transpose(1, 2)


def export(args):
    import torch
    if getattr(args, "native_cpu", False):
        with torch.backends.mkldnn.flags(enabled=False):
            return _export(args)
    return _export(args)


def _export(args):
    import torch
    import onnxruntime as ort
    from ultralytics import YOLO

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Expected the verified YOLOv8x-Pose-P6 checkpoint")
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError("Missing validation image")
    image = cv2.resize(image, (1280, 1280))
    data = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    model = YOLO(str(args.weights)).model.float().eval()
    head = model.model[-1]
    if tuple(head.stride.tolist()) != STRIDES or tuple(head.kpt_shape) != (17, 3):
        raise ValueError("Invalid P6 stride or keypoint configuration")
    args.output.mkdir(exist_ok=False, parents=True)
    path = args.output / "yolov8x-pose-p6.bpu.onnx"
    with torch.no_grad():
        original = model(data)[0]
        head.forward = MethodType(Pose_forward, head)
        raw = model(data)
        decoded = decode_raw(raw)
        torch.testing.assert_close(original, decoded, rtol=1e-4, atol=1e-3)
        torch.onnx.export(model, data, str(path), input_names=["images"], output_names=NAMES,
                          opset_version=args.opset, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    outputs = session.run(NAMES, {"images": data.numpy()})
    for a, b in zip(raw, outputs):
        np.testing.assert_allclose(a.numpy(), b, rtol=1e-4, atol=1e-4)
    result = dict(torch_mkldnn_enabled=torch.backends.mkldnn.enabled,
                  opset=args.opset, weights_sha256=WEIGHTS, onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(), output_names=NAMES,
                  decode_max_abs=float((original - decoded).abs().max()),
                  export_max_abs=max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(raw, outputs)))
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--opset", type=int, choices=(11, 17), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-cpu", action="store_true", help="Disable oneDNN for the reference and export")
    export(parser.parse_args())
