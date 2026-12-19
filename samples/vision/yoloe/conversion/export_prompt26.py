# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze ordered text or visual YOLOE v8/11/26 prompts into a direct-LTRB segmenter."""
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
from ultralytics import YOLOE
from ultralytics.nn.modules.head import YOLOESegment, YOLOESegment26


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visual_prompt(model, path, count):
    with np.load(path, allow_pickle=False) as item:
        image, masks = item["rgb"], item["masks"]
    if image.shape != (640, 640, 3) or image.dtype != np.uint8 or masks.shape != (count, 640, 640):
        raise ValueError("Use a 640-square uint8 RGB image and one aligned mask per class")
    if not np.isin(masks, (0, 1)).all():
        raise ValueError("Expected binary prompt masks")
    reduced = np.stack([cv2.resize(m.astype(np.uint8), (80, 80), interpolation=cv2.INTER_NEAREST)
                        for m in masks])
    if not reduced.any(axis=(1, 2)).all():
        raise ValueError("Every class must have a visible prompt at stride 8")
    x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255
    return model.get_visual_pe(x, torch.from_numpy(reduced).float()[None])


def forward(head, features):
    levels = features[:3]
    outputs = []
    for i, x in enumerate(levels):
        boxes = head.cv2[i](x)
        if head.reg_max == 16:
            boxes = head.dfl(boxes.flatten(2)).reshape(x.shape[0], 4, *x.shape[2:])
        outputs.extend(t.permute(0, 2, 3, 1) for t in (head.cv3[i](x), boxes, head.cv5[i](x)))
    proto = head.proto(levels[0]) if head.reg_max == 16 else head.proto(levels, return_semantic=False)
    return (*outputs, proto.permute(0, 2, 3, 1))


@torch.no_grad()
def export(args):
    if getattr(args, "native_cpu", False):
        with torch.backends.mkldnn.flags(enabled=False):
            return _export(args)
    return _export(args)


def _export(args):
    labels = json.loads(args.labels.read_text())
    if (not isinstance(labels, list) or not labels or not all(isinstance(n, str) and n.strip() for n in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Expected an ordered JSON list of distinct nonempty class names")
    if args.output.exists() or not args.weights.is_file():
        raise ValueError("Use local weights and a new output directory")
    model = YOLOE(str(args.weights)).model.float().eval()
    head = model.model[-1]
    bins = {YOLOESegment: 16, YOLOESegment26: 1}.get(type(head))
    if (bins is None or hasattr(head, "lrpc") or head.is_fused
            or head.reg_max != bins or head.nm != 32 or head.end2end):
        raise ValueError("Expected a YOLOE prompt checkpoint with dense inference")
    if args.visual:
        embedding = visual_prompt(model, args.visual, len(labels))
        source = args.visual
    else:
        encoder = getattr(model, "text_model", "mobileclip:blt")
        files = {"mobileclip:blt": "mobileclip_blt.ts", "mobileclip2:b": "mobileclip2_b.ts"}
        if encoder not in files or not Path(files[encoder]).is_file():
            raise ValueError(f"Missing local encoder for {encoder}")
        source = Path(files[encoder])
        embedding = model.get_text_pe(labels, cache_clip_model=False)
    if embedding.shape != (1, len(labels), 512) or not torch.isfinite(embedding).all():
        raise ValueError("Invalid prompt embeddings")
    model.set_classes(labels, embedding)
    image = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(26))
    (_, proto), raw = model(image)
    ref = raw.get("one2many", raw)
    if bins == 16:
        ref["boxes"] = head.dfl(ref["boxes"])
    head.fuse(embedding)
    head.forward = MethodType(forward, head)
    names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "box", "mces")] + ["protos"]
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "segment.onnx"
        torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                          opset_version=args.opset, dynamo=False, do_constant_folding=not args.no_fold)
        options = ort.SessionOptions()
        if args.no_ort_optimizations:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        values = session.run(names, {"images": image.numpy()})
        levels = [torch.from_numpy(t).permute(0, 3, 1, 2) for t in values]
        errors = {}
        for i, field in enumerate(("scores", "boxes", "mask_coefficient", "proto")):
            actual = levels[-1] if i == 3 else torch.cat([t.flatten(2) for t in levels[i:-1:3]], dim=2)
            expected = proto if i == 3 else ref[field]
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
            errors[field] = float((actual - expected).abs().max())
        meta = dict(reg_max=bins, labels=labels, mode="visual" if args.visual else "text", weights_sha256=digest(args.weights),
                    prompt_source_sha256=digest(source), onnx_sha256=digest(path), opset=args.opset,
                    torch_mkldnn_enabled=torch.backends.mkldnn.enabled, torch_version=str(torch.__version__),
                    ort_version=ort.__version__, max_absolute_errors=errors,
                    constant_folding=not args.no_fold, ort_optimizations=not args.no_ort_optimizations)
        (Path(tmp) / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        Path(tmp).rename(args.output)
        print(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--visual", type=Path, help="NPZ with aligned rgb and masks instead of text prompts")
    parser.add_argument("--opset", type=int, choices=(11, 17), default=17)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-cpu", action="store_true",
                        help="Disable oneDNN for the PyTorch reference and export, keeping parity tolerances unchanged")
    parser.add_argument("--no-fold", action="store_true", help="Disable constant folding during export")
    parser.add_argument("--no-ort-optimizations", action="store_true", help="Verify the original ONNX graph")
    export(parser.parse_args())
