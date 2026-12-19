# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Adapt the YOLO-NAS S/M/L checkpoints to the RGB/NV12 detection pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import cv2
import onnxruntime as ort
import torch

from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify

SHA256 = {
    "yolo_nas_l.pt": "07eee91d2b2a61aa0a5eeacf890ed31b621dc30dc769761978b57d497da3288e",
    "yolo_nas_m.pt": "79db5308e794364686f8060a3d003c7bd0842be01cf731cc6ac88651d5cab04b",
    "yolo_nas_s.pt": "8264b24baf6326a613738c915c564169438c5d9b14df301cc7e02fe38ca36d18",
}


def raw_heads(head, features):
    outputs = []
    for index, feature in enumerate(features[:3], 1):
        regression, logits = getattr(head, f"head{index}")(feature)
        n, _, h, w = regression.shape
        bins = head.reg_max + 1
        distribution = regression.reshape(n, 4, bins, h * w).transpose(1, 2)
        distances = torch.nn.functional.conv2d(
            distribution.softmax(1), head.proj_conv
        ).reshape(n, 4, h, w)
        outputs.extend(t.permute(0, 2, 3, 1) for t in (logits, distances))
    return tuple(outputs)


def reference_prediction(model, x):
    (boxes, scores), _ = model(x)
    lo, hi = boxes.chunk(2, dim=-1)
    return torch.cat(((lo + hi) / 2, hi - lo, scores), dim=-1).transpose(1, 2)


@torch.no_grad()
def convert(weights, output, annotation, test_image, opset):
    if output.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != SHA256.get(weights.name):
        raise ValueError("Expected the official YOLO-NAS checkpoint and a new output")
    categories = sorted(json.loads(annotation.read_text())["categories"], key=lambda c: c["id"])
    model = torch.load(weights, map_location="cpu", weights_only=False).float().eval()
    head = model.heads
    strides = torch.tensor(head.fpn_strides)
    if (head.num_heads != 3 or strides.tolist() != [8, 16, 32]
            or head.num_classes != 80 or head.grid_cell_offset != .5
            or [c["name"] for c in categories] != list(model._class_names)):
        raise ValueError("Expected COCO-80 YOLO-NAS model")
    bgr = cv2.imread(str(test_image))
    if bgr is None:
        raise ValueError("Expected a real validation image")
    rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    real = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    noise = torch.rand(real.shape, generator=torch.Generator().manual_seed(11))
    cases = [(x, reference_prediction(model, x)) for x in (noise, real)]
    if cases[-1][1][:, 4:].max() < .001:
        raise ValueError("Real input has no active locations")
    head.forward = MethodType(raw_heads, head)
    names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "box")]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "nas.onnx"
        for sample, reference in cases:
            verify([t.numpy() for t in model(sample)], reference, strides, strict=True)
        torch.onnx.export(model, noise, str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, reference in cases:
            verify(session.run(names, {"images": sample.numpy()}), reference, strides)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "output", "annotation", "test-image"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--opset", choices=(11, 17), type=int, required=True)
    convert(**vars(parser.parse_args()))
