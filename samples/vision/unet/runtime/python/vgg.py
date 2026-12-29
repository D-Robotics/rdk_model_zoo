# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Independent VGG16/VOC21 UNet featuremap variant with source letterboxing."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.py_utils.converted_featuremap import Runner, select

SAMPLE = Path(__file__).resolve().parents[2]
VARIANT = "vgg16-voc21-letterbox-512-featuremap-int16-cpuptq-o1-20261105-r02"


def preprocess(source):
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            rgb = image.convert("RGB")
    elif isinstance(source, Image.Image):
        rgb = source.convert("RGB")
    else:
        raise TypeError("Expected an image path or PIL image")
    width, height = rgb.size
    # Preserve aspect ratio and center the resized image on the gray training canvas.
    scale = min(512 / width, 512 / height)
    resized_width, resized_height = int(width * scale), int(height * scale)
    canvas = Image.new("RGB", (512, 512), (128, 128, 128))
    left, top = (512 - resized_width) // 2, (512 - resized_height) // 2
    canvas.paste(rgb.resize((resized_width, resized_height), Image.Resampling.BICUBIC), (left, top))
    value = np.asarray(canvas).astype(np.float32) / np.float32(255)
    return np.ascontiguousarray(value.transpose(2, 0, 1)[None]), {
        "original_size": [height, width],
        "resized": [resized_height, resized_width],
        "padding": [top, left],
    }


def postprocess(logits, context):
    if (
        logits.dtype != np.float32
        or logits.shape != (1, 21, 512, 512)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected complete F32 VOC21 logits [1,21,512,512]")
    # Move classes to the last axis so OpenCV can resize all probabilities together.
    score = logits[0].transpose(1, 2, 0)
    score = np.exp(score - score.max(axis=2, keepdims=True))
    score /= score.sum(axis=2, keepdims=True)
    resized_height, resized_width = context["resized"]
    top, left = context["padding"]
    height, width = context["original_size"]
    # Crop away padding and interpolate probabilities before choosing class IDs.
    restored = cv2.resize(
        score[top : top + resized_height, left : left + resized_width],
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    return restored.argmax(axis=2).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["s100"], default="s100")
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--asset-id")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--test-img", type=Path, required=True)
    parser.add_argument("--backend", choices=["board", "source-onnx"], default="board")
    parser.add_argument("--source-onnx", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selection = select(
        SAMPLE, args.target, args.variant, asset_id=args.asset_id, model_path=args.model_path
    )
    if args.dry_run:
        print(json.dumps({"asset_id": selection.asset.reference, "profile": selection.profile}))
        return 0
    value, context = preprocess(args.test_img)
    outputs = Runner(selection, backend=args.backend, source_onnx=args.source_onnx)(value)
    labels = postprocess(outputs["logits"], context)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels).save(args.output)
    ids, counts = np.unique(labels, return_counts=True)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "asset_id": selection.asset.reference,
                "shape": list(labels.shape),
                "class_pixels": {str(class_id): int(count) for class_id, count in zip(ids, counts)},
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
