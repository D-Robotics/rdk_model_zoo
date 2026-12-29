# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Select an XFeat target, validate extraction options and render matches."""

import argparse
import json
import math
from pathlib import Path
from utils.py_utils.platforms import resolve_target

MARCH = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}


def check_path(path, target):
    """Check the model format before loading the board SDK.

    Args:
        path: Local compiled graph path.
        target: Resolved board ID, x5, s100, s100p or s600.

    Raises:
        ValueError: The path lacks the target's .bin or .hbm suffix.
    """
    if Path(path).suffix != (".bin" if target == "x5" else ".hbm"):
        raise ValueError(f"Wrong model suffix for {target}")


def build_parser():
    """Build the parser without importing the board SDK.

    Returns:
        An ArgumentParser for single-image extraction and pair matching.
    """
    p = argparse.ArgumentParser(
        description="XFeat sparse extraction and matching", allow_abbrev=False
    )
    p.add_argument("--target", choices=["auto", *MARCH], default="auto")
    for key in ("model-path", "image0", "image1"):
        p.add_argument("--" + key)
    p.add_argument("--max-kpts", type=int, default=1024)
    p.add_argument("--min-cossim", type=float, default=0.82)
    p.add_argument("--ransac-thresh", type=float, default=3.0)
    p.add_argument("--output-dir", default="outputs")
    for key in ("no-save", "list-models", "dry-run"):
        p.add_argument("--" + key, action="store_true")
    return p


def parse_args(argv=None):
    """Resolve one target and check the parameters for extraction or matching.

    Args:
        argv: Argument strings without the program name, or None for sys.argv.

    Returns:
        A namespace with a concrete target, or None after listing or previewing.

    Raises:
        SystemExit: argparse handles help or rejects the command syntax.
        ValueError: Target resolution, model suffix, thresholds or paths are invalid.
    """
    a = build_parser().parse_args(argv)
    # The model list comes from the build matrix and needs no board identity.
    if a.list_models:
        for target, march in MARCH.items():
            print(target, march, "640x480", ".bin" if target == "x5" else ".hbm")
        return
    a.target = resolve_target(a.target)
    if a.model_path:
        check_path(a.model_path, a.target)
    # Bound the point count by the 640×480 heatmap and reject nonfinite thresholds.
    if (
        not 1 <= a.max_kpts <= 307200
        or not -1 <= a.min_cossim <= 1
        or not 0 < a.ransac_thresh < math.inf
    ):
        raise ValueError("Invalid feature count, cosine or RANSAC threshold")
    # Preview the selected mode before requiring local model and image files.
    if a.dry_run:
        print(a.target, "640x480", a.model_path, "match" if a.image1 else "extract")
        return
    if not a.model_path or not a.image0:
        raise ValueError("Provide --model-path and --image0")
    return a


def deliver(args, images, result):
    """Print the result and optionally save JSON and a pair visualization.

    Args:
        args: Parsed model path, output directory and save policy.
        images: One or two original uint8 BGR frames shaped (H, W, 3).
        result: Feature dict from predict or correspondence dict from match.

    Raises:
        OSError: The model cannot be read or an output cannot be written.
        ValueError: A nonfinite result cannot be serialized as JSON.
    """
    import cv2
    import numpy as np
    from utils.py_utils.assets import sha256_file

    # Serialize arrays once so stdout and the saved file carry the same model hash.
    record = {
        key: (v.tolist() if isinstance(v, np.ndarray) else v)
        for key, v in result.items()
    }
    record["model_sha256"] = sha256_file(Path(args.model_path))
    text = json.dumps(record, allow_nan=False)
    print(text)
    if args.no_save:
        return
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = "matches" if len(images) == 2 else "features"
    (out / (name + ".json")).write_text(text + "\n")
    if len(images) == 2:
        a, b = images
        # Keep both source resolutions and leave unused rows of the shorter view black.
        canvas = np.zeros((max(len(a), len(b)), a.shape[1] + b.shape[1], 3), np.uint8)
        canvas[: len(a), : a.shape[1]] = a
        canvas[: len(b), a.shape[1] :] = b
        # Only the second endpoint needs the horizontal offset of the left image.
        for p, q, ok in zip(result["points0"], result["points1"], result["inliers"]):
            cv2.line(
                canvas,
                tuple(np.rint(p).astype(int)),
                tuple(np.rint(q + [a.shape[1], 0]).astype(int)),
                (0, 220, 0) if ok else (0, 0, 220),
                1,
            )
        if not cv2.imwrite(str(out / "matches.png"), canvas):
            raise OSError("Cannot save matches.png")
