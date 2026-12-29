# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Select YOLOE artifacts, preview configurations and render predictions.

Listing and dry-run use local metadata. Image decoding and drawing import
OpenCV only when the caller requests them.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from samples.vision.yoloe.model.vocabulary import LABELS_SHA256
from samples.vision.yoloe.runtime.python.spec import (
    CONVERTED_S,
    SAMPLE_DIR,
    Config,
    Selection,
    list_models,
    resolve_selection,
    validate_config,
)


def build_parser():
    """Build a host-safe CLI for inference and manifest inspection."""
    p = argparse.ArgumentParser(
        description="YOLOE-v8/11/26 prompt-free segmentation with native float or SCALE-quantized outputs."
    )
    p.add_argument(
        "--target", type=str, help="Board target or auto-detection.", choices=("auto", "x5", "s100", "s100p", "s600"), default="auto"
    )
    p.add_argument(
        "--variant", type=str,
        default=None,
        help="v8s/m/l, 11s/m/l, 26n/s/m/l/x, X5 11s-native-20261102 or X5 11/v8 with -int16 suffix; defaults unchanged.",
    )
    p.add_argument(
        "--asset-id", type=str, default=None, help="Exact original publication identity."
    )
    p.add_argument("--model-path", type=str, default=None, help="Local model file.")
    p.add_argument(
        "--local-float-sha256", type=str,
        default=None,
        help="SHA-256 of your separately converted floating-output model; requires --model-path.",
    )
    p.add_argument("--test-img", type=str, help="Input image.", default=str(SAMPLE_DIR / "test_data/office_desk.jpg"))
    p.add_argument("--label-file", type=str, help="Ordered PF vocabulary.", default=str(SAMPLE_DIR / "test_data/classes.names"))
    p.add_argument("--no-save", action="store_true", default=False,
                   help="Run inference without writing the annotated image.")
    p.add_argument("--img-save-path", type=str, help="Annotated image destination.", default=str(SAMPLE_DIR / "outputs/result.jpg"))
    p.add_argument("--score-thres", type=float, default=0.25, help="Minimum confidence.")
    p.add_argument(
        "--nms-thres",
        type=float,
        default=None,
        help="YOLOE-11 default .7; forbidden for 26.",
    )
    p.add_argument("--resize-type", type=int, choices=(0, 1), default=1, help="0 stretch, 1 letterbox.")
    p.add_argument(
        "--no-morph",
        action="store_true",
        help="Disable source CLI default opening for S YOLOE-11 ROI masks.",
    )
    p.add_argument(
        "--no-contour", action="store_true", help="Disable mask contour outlines."
    )
    p.add_argument("--max-det", type=int, default=300, help="YOLOE-26 only, 1..8400.")
    p.add_argument(
        "--multi-label",
        action="store_true",
        help="YOLOE-26 only; permit multiple classes per anchor.",
    )
    p.add_argument("--priority", type=int, default=0, help="Scheduling priority 0..255.")
    p.add_argument("--bpu-cores", type=int, nargs="+", default=[0], help="BPU core IDs.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true", default=False, help="List catalog assets.")
    mode.add_argument("--dry-run", action="store_true", default=False, help="Inspect selection without inference.")
    return p


def run_list_models(target) -> int:
    """Print the manifest model matrix for ``target`` (model-free)."""

    print(
        json.dumps(
            [
                {
                    "target": t,
                    "variant": v,
                    "asset_id": a.reference,
                    "published_float": (t == "x5" and not v.endswith("-int16")) or a.filename in CONVERTED_S,
                    "published_int16": v.endswith("-int16"),
                }
                for t, v, a in list_models(target)
            ],
            indent=2,
        )
    )
    return 0


def run_dry_run(selection, config) -> int:
    """Print the resolved selection and config without loading a model."""

    print(
        json.dumps(
            {
                "target": selection.target,
                "variant": selection.variant,
                "source_asset_id": selection.source_asset_id,
                "model_path": str(selection.model_path),
                "published_float": selection.published_float,
                "published_int16": selection.published_int16,
                "local_float_sha256": selection.local_float_sha256,
                "runtime_metadata_verified": False,
                "config": asdict(config),
                "status": "metadata validation required",
            },
            indent=2,
        )
    )
    return 0


def validate_scheduling(args) -> None:
    """Reject scheduling values the run would refuse, including during dry-run."""

    if (
        not 0 <= args.priority <= 255
        or not args.bpu_cores
        or any(c < 0 for c in args.bpu_cores)
    ):
        raise ValueError("Invalid scheduling priority/core list.")


def print_result_report(result, selection, args) -> None:
    """Print the JSON detection summary for one finished prediction."""

    print(
        json.dumps(
            {
                "target": selection.target,
                "variant": selection.variant,
                "count": len(result.scores),
                "class_ids": result.class_ids.tolist(),
                "scores": result.scores.tolist(),
                "mask_layout": result.mask_layout,
                "image_saved": str(Path(args.img_save_path).expanduser()) if not args.no_save else None,
            },
            indent=2,
        )
    )


def load_inputs(image_path, label_path):
    import cv2

    image = cv2.imread(str(Path(image_path).expanduser()), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    # Channel indices depend on the exact label order, even when the count is unchanged.
    raw = Path(label_path).expanduser().read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABELS_SHA256:
        raise ValueError(
            "Vocabulary checksum mismatch; the PF model requires its fixed ordered 4585 classes."
        )
    labels = raw.decode("utf-8").splitlines()
    if len(labels) != 4585:
        raise ValueError("Expected 4585 vocabulary entries.")
    return image, labels


def draw_result(image, result, labels, *, contours=True):
    import cv2
    import numpy as np

    canvas = image.copy()
    for box, score, cls, mask in zip(
        result.boxes, result.scores, result.class_ids, result.masks
    ):
        cls = int(cls)
        if not 0 <= cls < len(labels):
            raise ValueError("Class ID is outside the fixed vocabulary.")
        x1, y1, x2, y2 = box.astype(int)
        color = np.array(
            [(37 * cls + 50) % 256, (67 * cls + 80) % 256, (97 * cls + 110) % 256],
            dtype=np.uint8,
        )
        # Draw ROI contours in crop coordinates and full masks in source-image coordinates.
        view = canvas if result.mask_layout == "full" else canvas[y1:y2, x1:x2]
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != view.shape[:2]:
            raise ValueError("Mask geometry differs from its declared layout.")
        view[selected] = (view[selected].astype(np.float32) * 0.6 + color * 0.4).astype(
            np.uint8
        )
        if contours and selected.size:
            curves, _ = cv2.findContours(
                selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(view, curves, -1, tuple(int(v) for v in color), 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), tuple(int(v) for v in color), 2)
        cv2.putText(
            canvas,
            f"{labels[cls]} {float(score):.3f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            tuple(int(v) for v in color),
            1,
        )
    return canvas


def save_result(path, image, result, labels, *, contours=True):
    import cv2

    destination = Path(path).expanduser()
    # The default output directory is created only when saving is requested.
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(destination), draw_result(image, result, labels, contours=contours)
    ):
        raise OSError(f"Cannot save result: {destination}")
