# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze YOLO-World checkpoint COCO embeddings and export six direct LTRB heads."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import WorldDetect
from ultralytics.utils.tal import dist2bbox, make_anchors


def attention(equation, a, b):
    """Express the four World attention contractions with opset 11 matrix products."""
    if equation == "bmchw,bnmc->bmhwn":
        batch, heads, _, height, width = a.shape
        value = a.flatten(3).transpose(2, 3) @ b.permute(0, 2, 3, 1)
        return value.reshape(batch, heads, height, width, b.shape[1])
    if equation == "bnmc,bkmc->bmnk":
        return a.transpose(1, 2) @ b.permute(0, 2, 3, 1)
    if equation == "bmnk,bkmc->bnmc":
        return (a @ b.transpose(1, 2)).transpose(1, 2)
    if equation == "bchw,bkc->bkhw":
        return (b @ a.flatten(2)).reshape(a.shape[0], b.shape[1], *a.shape[2:])
    raise ValueError(f"Unreviewed World contraction {equation}")


def pool_windows(layer, x):
    """Exact adaptive max bins, including overlapping edges at 20, 40 and 80."""
    if layer.output_size not in (3, (3, 3)) or layer.return_indices:
        raise ValueError("Expected the World 3x3 image pooling branch")
    for axis in (-2, -1):
        length = int(x.shape[axis])
        bins = []
        for i in range(3):
            start, end = i * length // 3, ((i + 1) * length + 2) // 3
            bins.append(x.narrow(axis, start, end - start).amax(dim=axis, keepdim=True))
        x = torch.cat(bins, dim=axis)
    return x


def raw_heads(head, features, text):
    outputs = []
    for i, x in enumerate(features):
        n, _, h, w = x.shape
        bins = head.cv2[i](x).reshape(n, 4 * head.reg_max, h * w)
        distances = head.dfl(bins).reshape(n, 4, h, w)
        scores = head.cv4[i](head.cv3[i](x), text)
        outputs.extend(t.permute(0, 2, 3, 1) for t in (scores, distances))
    return tuple(outputs)


def check_predictions(xywh, scores, reference, *, strict):
    # All scores matter. Include every location accepted on either side of
    # the evaluator threshold so a threshold crossing cannot hide a bad box.
    torch.testing.assert_close(scores, reference[:, 4:], atol=1e-4, rtol=1e-4)
    active = torch.maximum(scores, reference[:, 4:]).amax(1, keepdim=True) >= .001
    selected = active.expand_as(xywh)
    delta = (xywh - reference[:, :4]).abs()
    print("all_box_max_px", delta.max().item(), "active_locations", int(active.sum()),
          "active_box_max_px", delta[selected].max().item() if selected.any() else None,
          "score_max_abs", (scores - reference[:, 4:]).abs().max().item())
    torch.testing.assert_close(xywh[selected], reference[:, :4][selected], atol=.03, rtol=1e-4)
    if strict:
        torch.testing.assert_close(xywh, reference[:, :4], atol=.03, rtol=1e-4)
    elif delta.max() > .5:
        raise ValueError("World background coordinate drift exceeds half a pixel")


def verify(raw, reference, strides, *, strict=False):
    if len(raw) != 6:
        raise ValueError("Expected six World outputs")
    for i, t in enumerate(raw):
        side = 80 >> (i // 2)
        if t.shape != (1, side, side, (80, 4)[i % 2]) or not np.isfinite(t).all():
            raise ValueError(f"Invalid World head {i}")
    levels = [torch.from_numpy(t).permute(0, 3, 1, 2) for t in raw]
    anchors, scales = make_anchors(levels[::2], strides, 0.5)
    scores, boxes = [torch.cat([t.flatten(2) for t in levels[i::2]], 2) for i in range(2)]
    xywh = dist2bbox(boxes, anchors.T, xywh=True, dim=1) * scales.T
    check_predictions(xywh, scores.sigmoid(), reference, strict=strict)


@torch.no_grad()
def convert(weights, output, opset, annotation, sha256, test_image, *, skip_fuse=False):
    if output.exists() or not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("Provide local .pt weights and a new output path")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != sha256:
        raise ValueError("Checkpoint digest mismatch")
    categories = json.loads(annotation.read_text())["categories"]
    labels = [c["name"] for c in sorted(categories, key=lambda c: c["id"])]
    model = YOLO(str(weights)).model.float().eval()
    if not skip_fuse:
        model = model.fuse()
    head = model.model[-1]
    if (type(head) is not WorldDetect or head.nc != 80 or head.reg_max != 16
            or head.stride.tolist() != [8, 16, 32] or model.txt_feats.shape != (1, 80, 512)
            or len(set(labels)) != 80 or [model.names[i] for i in range(80)] != labels):
        raise ValueError("Expected COCO-80 World checkpoint with matching embedded class order")
    model.txt_feats = model.txt_feats.detach().cpu().float()
    norms = model.txt_feats.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=.005):
        raise ValueError("Expected normalized text embeddings")
    print("text_sha256", hashlib.sha256(model.txt_feats.numpy().tobytes()).hexdigest())
    image = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(26))
    bgr = cv2.imread(str(test_image))
    if bgr is None:
        raise ValueError("Expected a readable real test image")
    rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    real = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    cases = [(x, model(x)[0]) for x in (image, real)]
    if cases[1][1][:, 4:].max() < .001:
        raise ValueError("The real image needs at least one active detection")
    for layer in model.modules():
        if isinstance(layer, torch.nn.AdaptiveMaxPool2d):
            layer.forward = MethodType(pool_windows, layer)
    head.forward = MethodType(raw_heads, head)
    names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "box")]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "world.onnx"
        with patch.object(torch, "einsum", attention):
            for sample, reference in cases:
                verify([t.numpy() for t in model(sample)], reference, head.stride, strict=True)
            torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                              opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for sample, reference in cases:
            verify(session.run(names, {"images": sample.numpy()}), reference, head.stride)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--annotation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--opset", type=int, choices=(11, 17), default=17)
    parser.add_argument("--test-image", required=True, type=Path)
    parser.add_argument("--disable-mkldnn", action="store_true")
    parser.add_argument("--skip-fuse", action="store_true",
                        help="Keep the original PyTorch Conv/BN layers for YOLOv8x-WorldV2 parity")
    args = parser.parse_args()
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False
    convert(args.weights, args.output, args.opset, args.annotation, args.sha256, args.test_image,
            skip_fuse=args.skip_fuse)
