# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Model artifact selection and JSON delivery for Hand Landmark."""

import argparse
import json
from pathlib import Path

from utils.py_utils.platforms import resolve_target

TARGETS = ("x5", "s100", "s100p", "s600")


def build_parser():
    """Build the single-image CLI without loading the board SDK.

    Returns:
        An ArgumentParser for model paths, thresholds and JSON output.
    """
    p = argparse.ArgumentParser(description="MediaPipe hand landmarks")
    p.add_argument("--target", choices=("auto", *TARGETS), default="auto")
    p.add_argument("--palm-model", type=Path)
    p.add_argument("--landmark-model", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--score-thres", type=float, default=0.5)
    p.add_argument("--nms-thres", type=float, default=0.3)
    p.add_argument("--hand-thres", type=float, default=0.5)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--skip-palm", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def select(args):
    """Resolve the target and decide whether inference is required.

    Args:
        args: Parsed namespace. Resolution updates target in place and
            clears palm_model when skip_palm is set.

    Returns:
        True to run inference, False after listing models or printing a preview.

    Raises:
        ValueError: Invalid board, model suffix, threshold, limit or missing input.
    """
    # Listing describes the published model filenames per board without loading the SDK.
    if args.list_models:
        for target in TARGETS:
            ext = ".bin" if target == "x5" else ".hbm"
            print(target, "palm" + ext, "landmark" + ext, "published")
        return False
    args.target = resolve_target(args.target)
    if args.max_hands < 1 or not all(
        0 <= x <= 1 for x in (args.score_thres, args.nms_thres, args.hand_thres)
    ):
        raise ValueError("Invalid thresholds or max-hands")
    # The pipeline selects full-frame regression from a missing detector path.
    if args.skip_palm:
        args.palm_model = None
    for model in (args.palm_model, args.landmark_model):
        if model and model.suffix != (".bin" if args.target == "x5" else ".hbm"):
            raise ValueError("Model suffix does not match target")
    # Preview accepts partial paths so the host can check a target alone.
    if args.dry_run:
        print(json.dumps(vars(args), default=str))
        return False
    if (
        not args.image
        or not args.landmark_model
        or not (args.skip_palm or args.palm_model)
    ):
        raise ValueError(
            "Supply --image, --landmark-model and either --palm-model or --skip-palm"
        )
    return True


def deliver(args, hands):
    """Print predictions and optionally save them under the output directory.

    Args:
        args: Parsed namespace with output_dir and no_save.
        hands: List of hand dictionaries with 21 float XYZ triples per hand.

    Raises:
        ValueError: A prediction contains a nonfinite number.
        OSError: The output directory or JSON file cannot be written.
    """
    # Serialize once so stdout and the file use identical coordinates.
    data = json.dumps(hands, allow_nan=False)
    print(data)
    if not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "hands.json").write_text(data + "\n")
