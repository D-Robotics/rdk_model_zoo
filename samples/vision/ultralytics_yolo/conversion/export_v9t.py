# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify the COCO YOLOv9t exports for S600."""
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

from samples.vision.ultralytics_yolo.conversion.export_grayscale import raw_heads as detect
from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify

WEIGHTS = {
    "yolov9t": "410e3caca789aa8fec19971c05577616cbb963a416bcd0228171b2dff7f718f7",
}


@torch.no_grad()
def convert(weights, annotation, test_image, output):
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != WEIGHTS.get(weights.stem) or output.exists():
        raise ValueError("Expected pinned YOLOv9 weights and new directory")
    model = YOLO(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    categories = sorted(json.loads(annotation.read_text())["categories"], key=lambda c: c["id"])
    labels = [c["name"] for c in categories]
    if (type(head) is not Detect or head.reg_max != 16 or head.nc != 80
            or head.stride.tolist() != [8, 16, 32]
            or labels != [model.names[i] for i in range(80)]):
        raise ValueError("Unexpected YOLOv9 COCO model")
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(test_image)), (640, 640)), cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    cases = []
    for x in (torch.rand(image.shape, generator=torch.Generator().manual_seed(9)), image):
        prediction, _ = model(x)
        cases.append((x, prediction))
    if cases[-1][1][:, 4:84].max() < .001:
        raise ValueError("Real image has no active detections")
    head.forward = MethodType(detect, head)
    kinds = ["cls", "box"]
    names = [f"{k}_{s}" for s in (8, 16, 32) for k in kinds]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "model.onnx"
        torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                          opset_version=17, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, prediction in cases:
            verify(session.run(names, {"images": sample.numpy()}), prediction, head.stride)
        manifest = dict(variant=weights.stem, mkldnn_enabled=torch.backends.mkldnn.enabled, mode="closed-set", labels=labels, checkpoint_sha256=sha,
                        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), outputs=names)
        output.mkdir()
        path.replace(output / path.name)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "annotation", "test-image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--disable-mkldnn", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("disable_mkldnn"):
        torch.backends.mkldnn.enabled = False
    convert(**args)
