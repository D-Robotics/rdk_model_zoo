# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify the COCO YOLOv9c/e-seg exports for X5 and S-series boards."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify

WEIGHTS = {
    "yolov9c-seg": "73c2ac85148fa6fa560ef9933f8931e40d0dbc8f8c7c0a6d165145b6e5713565",
    "yolov9e-seg": "d7803f5946df2897c1746658bdc46c61c2de1a740ce740804f7099c8abbe660e",
}


def segment(head, features):
    outputs = []
    for i, x in enumerate(features):
        n, _, h, w = x.shape
        bins = head.cv2[i](x).reshape(n, 4 * head.reg_max, h * w)
        distances = head.dfl(bins).reshape(n, 4, h, w)
        outputs.extend(t.permute(0, 2, 3, 1) for t in (head.cv3[i](x), distances, head.cv4[i](x)))
    return (*outputs, head.proto(features[0]).permute(0, 2, 3, 1))


def check(raw, prediction, proto, strides):
    import torch

    if proto is None:
        raise ValueError("Missing segmentation prototypes")
    if len(raw) != 10 or prediction.shape != (1, 116, 8400):
        raise ValueError("Unexpected COCO segmentation outputs")
    verify([raw[i] for i in (0, 1, 3, 4, 6, 7)], prediction[:, :84], strides)
    masks = torch.cat([torch.from_numpy(raw[i]).permute(0, 3, 1, 2).flatten(2) for i in (2, 5, 8)], 2)
    torch.testing.assert_close(masks, prediction[:, 84:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(torch.from_numpy(raw[-1]).permute(0, 3, 1, 2), proto, atol=1e-4, rtol=1e-4)


def convert(weights, annotation, test_image, output, *, opset=17):
    if opset not in (11, 17):
        raise ValueError("Expected ONNX opset 11 or 17")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != WEIGHTS.get(weights.stem) or output.exists() or output.is_symlink():
        raise ValueError("Expected pinned YOLOv9 weights and new directory")
    bgr = cv2.imread(str(test_image))
    if bgr is None:
        raise ValueError("Unreadable test image")
    import torch

    with torch.no_grad():
        _export_verified(weights, annotation, bgr, output, opset, sha)


def _export_verified(weights, annotation, bgr, output, opset, sha):
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules.head import Segment

    model = YOLO(str(weights)).model.float().eval().fuse()
    head = model.model[-1]
    categories = sorted(json.loads(annotation.read_text())["categories"], key=lambda c: c["id"])
    labels = [c["name"] for c in categories]
    if (type(head) is not Segment or head.reg_max != 16 or head.nc != 80
            or head.stride.tolist() != [8, 16, 32] or head.nm != 32
            or labels != [model.names[i] for i in range(80)]):
        raise ValueError("Unexpected YOLOv9 COCO model")
    rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    cases = []
    for x in (torch.rand(image.shape, generator=torch.Generator().manual_seed(9)), image):
        prediction, info = model(x)
        if isinstance(prediction, tuple):
            prediction, proto = prediction
        else:
            proto = info["proto"] if isinstance(info, dict) else info[-1]
        cases.append((x, prediction, proto))
    if cases[-1][1][:, 4:84].max() < .001:
        raise ValueError("Real image has no active detections")
    head.forward = MethodType(segment, head)
    kinds = ["cls", "box", "mces"]
    names = [f"{k}_{s}" for s in (8, 16, 32) for k in kinds] + ["protos"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        path = stage / "model.onnx"
        torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, prediction, proto in cases:
            check(session.run(names, {"images": sample.numpy()}), prediction, proto, head.stride)
        manifest = dict(variant=weights.stem, opset=opset, mkldnn_enabled=torch.backends.mkldnn.enabled, mode="closed-set", labels=labels, checkpoint_sha256=sha,
                        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), outputs=names)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "annotation", "test-image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--opset", type=int, choices=(11, 17), required=True)
    parser.add_argument("--disable-mkldnn", action="store_true")
    return parser


if __name__ == "__main__":
    args = vars(build_parser().parse_args())
    if args.pop("disable_mkldnn"):
        import torch
        torch.backends.mkldnn.enabled = False
    convert(**args)
