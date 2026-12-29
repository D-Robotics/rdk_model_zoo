# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Pinned Google base224 image encoder, retaining pooled and patch features."""

import argparse
import json
from pathlib import Path

import numpy as np

from utils.py_utils.converted_featuremap import Runner, select

from .public_preprocess import prepare_image

SAMPLE = Path(__file__).resolve().parents[2]
VARIANT = "base-patch16-224-bicubic-dual-r02"


def validate_outputs(outputs):
    expected = {"pooler_output": (1, 768), "last_hidden_state": (1, 196, 768)}
    if set(outputs) != set(expected):
        raise ValueError("Both the trained pooler and all patch features are required")
    for name, shape in expected.items():
        value = outputs[name]
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError("Expected complete finite F32 SigLIP outputs")
    return outputs


def patch_projection(outputs):
    """Project actual patch features to three PCA colors; not class labels."""
    patches = validate_outputs(outputs)["last_hidden_state"][0].astype(np.float64)
    centered = patches - patches.mean(axis=0)
    _, _, directions = np.linalg.svd(centered, full_matrices=False)
    directions = directions[:3].copy()
    # Anchor each PCA sign to its largest loading for consistent color orientation.
    for direction in directions:
        if direction[np.argmax(np.abs(direction))] < 0:
            direction *= -1
    values = centered @ directions.T
    # Limit outlier influence by stretching the central 96 percent of each channel.
    lo, hi = np.percentile(values, [2, 98], axis=0)
    rgb = np.uint8(np.rint(np.clip((values - lo) / np.maximum(hi - lo, 1e-12), 0, 1) * 255))
    # A 224-pixel image with 16-pixel patches produces a 14 by 14 grid.
    return rgb.reshape(14, 14, 3), {
        "method": "Patch-feature PCA, sign anchored, component percentiles 2–98",
        "semantic_labels": False,
        "grid": [14, 14],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["s100"], default="s100")
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--asset-id")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--backend", choices=["board", "source-onnx"], default="board")
    parser.add_argument("--source-onnx", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/siglip-public/features.npz"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    selection = select(
        SAMPLE, args.target, args.variant, asset_id=args.asset_id, model_path=args.model_path
    )
    if args.dry_run:
        print(json.dumps({"asset_id": selection.asset.reference, "profile": selection.profile}))
        return 0
    if args.image is None:
        parser.error("--image is required")
    outputs = validate_outputs(
        Runner(selection, backend=args.backend, source_onnx=args.source_onnx)(
            prepare_image(args.image)
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **outputs)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "asset_id": selection.asset.reference,
                "output": str(args.output),
                "shapes": {k: list(v.shape) for k, v in outputs.items()},
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
