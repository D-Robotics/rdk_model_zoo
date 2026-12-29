# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""ViT-B/16 ImageNet-1k float32 featuremap inference helper.

Separated from the CIFAR-10 NV12 pipeline because the torchvision ViT-B/16
ImageNet-1k checkpoint uses PIL bilinear resize, center crop, and float32
RGB normalization into a featuremap input tensor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from utils.py_utils.converted_featuremap import Runner, select

VARIANT = "tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105"
SAMPLE = Path(__file__).resolve().parents[2]


def preprocess(source: str | Path | Image.Image) -> np.ndarray:
    """Resize, center-crop, and normalize one RGB image for ViT-B/16.

    Args:
        source: Image file path or an open ``PIL.Image.Image``.

    Returns:
        Contiguous float32 NCHW array of shape ``(1, 3, 224, 224)``.

    Raises:
        TypeError: If ``source`` is neither a path nor a PIL image.
        ValueError: If the decoded image has zero width or height.
    """
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            rgb = image.convert("RGB")
    elif isinstance(source, Image.Image):
        rgb = source.convert("RGB")
    else:
        raise TypeError("Supply an image path or PIL RGB image")

    width, height = rgb.size
    if min(width, height) <= 0:
        raise ValueError("Empty image")

    # Resize the shorter side to 256 using PIL bilinear interpolation, then center-crop 224x224.
    if width <= height:
        resized_size = (256, int(256 * height / width))
    else:
        resized_size = (int(256 * width / height), 256)
    rgb = rgb.resize(resized_size, Image.Resampling.BILINEAR)
    left = int(round((rgb.width - 224) / 2))
    top = int(round((rgb.height - 224) / 2))
    rgb = rgb.crop((left, top, left + 224, top + 224))

    # Apply standard ImageNet RGB mean/std normalization in NCHW float32 layout.
    pixels = np.asarray(rgb).astype(np.float32).transpose(2, 0, 1) / np.float32(255.0)
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None]
    return np.ascontiguousarray(((pixels - mean) / std)[None])


def predictions(logits: np.ndarray, labels: list[str], top_k: int = 5) -> list[dict]:
    """Convert raw ImageNet-1k logits into ranked Top-K probability records.

    Args:
        logits: Finite float32 array of shape ``(1, 1000)``.
        labels: Sequence of 1,000 ImageNet class names.
        top_k: Number of top classes to return, in ``[1, 1000]``.

    Returns:
        List of dictionaries with ``class_id``, ``label``, and ``probability``.

    Raises:
        ValueError: If tensor shape, dtype, finiteness, label count, or ``top_k`` is invalid.
    """
    if (
        logits.shape != (1, 1000)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected F32 ImageNet-1k logits [1,1000]")
    if len(labels) != 1000 or not 1 <= top_k <= 1000:
        raise ValueError("Wrong label count or top-k")

    # Compute stable softmax in float64 and keep deterministic tie ordering.
    shifted = logits[0].astype(np.float64)
    shifted = shifted - shifted.max()
    probs = np.exp(shifted)
    probs /= probs.sum()
    top_ids = np.argsort(-probs, kind="stable")[:top_k]
    return [
        {"class_id": int(idx), "label": labels[idx], "probability": float(probs[idx])}
        for idx in top_ids
    ]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ViT-B/16 ImageNet-1k inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["s100"], default="s100")
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--asset-id")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--test-img", type=Path, required=True)
    parser.add_argument("--backend", choices=["board", "source-onnx"], default="board")
    parser.add_argument("--source-onnx", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    """Resolve the model artifact and run dry-run preview or featuremap inference."""
    args = build_parser().parse_args()
    selection = select(
        SAMPLE,
        args.target,
        args.variant,
        asset_id=args.asset_id,
        model_path=args.model_path,
    )
    if args.dry_run:
        preview = {
            "target": selection.target,
            "asset_id": selection.asset.reference,
            "profile": selection.profile,
        }
        print(json.dumps(preview))
        return 0

    labels = json.loads((SAMPLE / "model/imagenet1k_labels.json").read_text(encoding="utf-8"))
    runner = Runner(selection, backend=args.backend, source_onnx=args.source_onnx)
    outputs = runner(preprocess(args.test_img))
    payload = {
        "backend": args.backend,
        "target": selection.target,
        "asset_id": selection.asset.reference,
        "topk": predictions(outputs["logits"], labels, args.top_k),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
