# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Adapt the one-channel YOLO11n checkpoint to the RGB/NV12 detection pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify

SHA256 = "b81f01d60918e3194df21c305d9bd2275ab33cfddc79b26ca145a9190d1932f5"


def raw_heads(head, features):
    result = []
    for i, x in enumerate(features):
        n, _, h, w = x.shape
        distances = head.dfl(head.cv2[i](x).reshape(n, 64, h * w)).reshape(n, 4, h, w)
        result.extend(t.permute(0, 2, 3, 1) for t in (head.cv3[i](x), distances))
    return tuple(result)


def luminance():
    layer = torch.nn.Conv2d(3, 1, 1, bias=False)
    layer.weight.requires_grad_(False)
    layer.weight.copy_(torch.tensor([.299, .587, .114]).view(1, 3, 1, 1))
    return layer


@torch.no_grad()
def convert(weights, output, annotation, test_image, opset):
    if output.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the official grayscale checkpoint and a new output")
    categories = sorted(json.loads(annotation.read_text())["categories"], key=lambda c: c["id"])
    model = YOLO(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    if (model.model[0].conv.in_channels != 1 or type(head) is not Detect or head.nc != 80
            or head.reg_max != 16 or head.stride.tolist() != [8, 16, 32]
            or [c["name"] for c in categories] != [model.names[i] for i in range(80)]):
        raise ValueError("Expected a one-channel COCO-80 detector")
    bgr = cv2.imread(str(test_image))
    if bgr is None:
        raise ValueError("Expected a real validation image")
    rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    real = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    noise = torch.rand(real.shape, generator=torch.Generator().manual_seed(11))
    gray = luminance()
    cases = [(x, model(gray(x))[0]) for x in (noise, real)]
    if cases[-1][1][:, 4:].max() < .001:
        raise ValueError("Real input has no active locations")
    head.forward = MethodType(raw_heads, head)
    wrapped = torch.nn.Sequential(gray, model).eval()
    names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "box")]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "grayscale.onnx"
        for sample, reference in cases:
            verify([t.numpy() for t in wrapped(sample)], reference, head.stride, strict=True)
        torch.onnx.export(wrapped, noise, str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, reference in cases:
            verify(session.run(names, {"images": sample.numpy()}), reference, head.stride)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "output", "annotation", "test-image"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--opset", choices=(11, 17), type=int, required=True)
    convert(**vars(parser.parse_args()))
