# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the official YOLOv5 v7.0 instance segmentation models in a dedicated process."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

COMMIT = "915bbf294bb74c859f0b41f1c23bc395014ea679"
CHECKPOINTS = {
    "yolov5l-seg.pt": "06fb9b8403a16d2b08db33b879790b5b68871b395166eef2ed2b37c82605580f",
    "yolov5m-seg.pt": "2a66141ea97b14c2ccb6440d442c0757ff03e51b4e311904b3629b0249a4dc4f",
    "yolov5n-seg.pt": "1ee00e5e14e3863898c5446c62734776759e29be08fd1c174774992f7aaa9985",
    "yolov5s-seg.pt": "78558867515e9d9654c52ed87c40c22d90a983bea63450c611cbd8c2b13e3aa2",
    "yolov5x-seg.pt": "a7f2c881dd1e82b305875de01c44ad28c12807f58dcd2be41ef6544166e4c3e0",
}


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verify_source(source, weights):
    sha = file_digest(weights)
    if sha != CHECKPOINTS.get(weights.name):
        raise ValueError("Expected the original v7.0 segmentation file and digest")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise ValueError("Use a clean YOLOv5 v7.0 source checkout")
    return sha


def raw_forward(head, features):
    proto = head.proto(features[0])
    levels = [layer(features[i]) for i, layer in enumerate(head.m)]
    return tuple(t.permute(0, 2, 3, 1).contiguous() for t in (*levels, proto))


def export(source, weights, image, output, opset=11):
    from types import MethodType

    if opset not in (11, 17):
        raise ValueError("Expected opset 11 or 17")

    digest = verify_source(source, weights)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(source.resolve()))
    import torch
    import onnxruntime as ort
    from models.yolo import Segment
    from utils.augmentations import letterbox

    torch.set_num_threads(1)
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    model = (payload.get("ema") or payload["model"]).float().eval()
    head = model.model[-1]
    if (type(head) is not Segment or (head.nc, head.nm, head.na) != (80, 32, 3)
            or head.stride.tolist() != [8, 16, 32]):
        raise ValueError("Expected a three-level COCO segmentation head")
    anchors = head.anchors * head.stride[:, None, None]
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError("Missing reference image")
    padded = letterbox(frame, (640, 640), auto=False)[0]
    cases = [torch.from_numpy(padded[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255,
             torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(7))]
    names = ["pred_8", "pred_16", "pred_32", "proto"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
        refs = []
        for x in cases:
            _, proto, raw = model(x)
            refs.append([t.permute(0, 2, 3, 1, 4).flatten(3) for t in raw] + [proto.permute(0, 2, 3, 1)])
        head.forward = MethodType(raw_forward, head)
        for x, targets in zip(cases, refs):
            for actual, ref in zip(model(x), targets, strict=True):
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        path = Path(tmp) / "model.onnx"
        torch.onnx.export(model, cases[0], str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False, do_constant_folding=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        errors = []
        for x, targets in zip(cases, refs):
            values = session.run(names, {"images": x.numpy()})
            for value, ref in zip(values, targets, strict=True):
                np.testing.assert_allclose(value, ref.numpy(), rtol=1e-4, atol=1e-4, equal_nan=False)
            errors.append({k: float(np.max(np.abs(a - b.numpy()))) for k, a, b in zip(names, values, targets)})
        report = dict(checkpoint_sha256=digest, source_commit=COMMIT, anchors=anchors.tolist(),
                      image_sha256=file_digest(image), outputs=names,
                      onnx_sha256=file_digest(path), opset=opset,
                      raw_head_bit_exact=True, max_absolute_errors=errors)
        (Path(tmp) / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        Path(tmp).rename(output)
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "weights", "image", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--opset", type=int, choices=(11, 17), required=True)
    export(**vars(parser.parse_args()))
