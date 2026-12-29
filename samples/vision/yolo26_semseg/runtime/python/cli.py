# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Local ADE20K artifact selection and command-line options."""

import argparse
from pathlib import Path
from samples.vision.yolo26_semseg.model.artifacts import show
from utils.py_utils.platforms import resolve_target

ROOT = Path(__file__).resolve().parents[2]
MARCH = {"x5": "bayese", "s100": "nashe", "s100p": "nashm", "s600": "nashp"}


def model_path(target, variant):
    """Return the installation path for one concrete target."""
    target = resolve_target(target)
    extension = "bin" if target == "x5" else "hbm"
    if variant not in tuple("nsmlx"):
        raise ValueError("Unknown variant")
    # Resolve relative to the sample so a launcher can run from any directory.
    return (
        ROOT
        / "model"
        / target
        / f"yolo26{variant}-sem-ade20k.bpu_{MARCH[target]}_640x640_nv12.{extension}"
    )


def build_parser():
    """Build an SDK-free parser for both artifact listing and board execution."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--target", type=str, choices=["auto", *MARCH], default="auto", help="RDK board"
    )
    parser.add_argument(
        "--variant", type=str, choices=list("nsmlx"), default="n", help="Model size"
    )
    parser.add_argument(
        "--model-path", type=Path, default=None, help="Local artifact override"
    )
    parser.add_argument(
        "--test-img", type=Path, default=ROOT / "test_data/bus.jpg", help="BGR image"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("result"), help="New output directory"
    )

    # Discovery flags must work before OpenCV or the board SDK is imported.
    parser.add_argument(
        "--list-models", action="store_true", default=False, help="List published models"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Resolve without loading SDK",
    )
    parser.add_argument(
        "--no-save", action="store_true", default=False, help="Disable file output"
    )
    return parser


def list_models(target):
    """Print all published models matching the target filter."""
    # For listing, auto means every published board, even on a host PC.
    for board in MARCH if target == "auto" else [target]:
        for variant in "nsmlx":
            show(model_path(board, variant))


def save_results(output, result):
    """Write the two single-channel ID maps and the BGR preview as PNGs."""
    import cv2

    output.mkdir(parents=True)
    for name in ("canvas", "labels", "overlay"):
        path = output / f"{name}.png"
        if not cv2.imwrite(str(path), getattr(result, name)):
            raise OSError(f"Failed to write {path}")
