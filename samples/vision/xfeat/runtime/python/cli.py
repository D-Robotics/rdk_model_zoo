# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import math
from pathlib import Path
from utils.py_utils.platforms import resolve_target

MARCH = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}


def check_path(path, target):
    """Reject artifacts belonging to another SDK."""
    if Path(path).suffix != (".bin" if target == "x5" else ".hbm"):
        raise ValueError(f"Wrong model suffix for {target}")


def build_parser():
    """Build the hardware-independent CLI."""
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
    """Validate options before opening files or loading the SDK."""
    a = build_parser().parse_args(argv)
    if a.list_models:
        for target, march in MARCH.items():
            print(target, march, "640x480", ".bin" if target == "x5" else ".hbm")
        return
    a.target = resolve_target(a.target)
    if a.model_path:
        check_path(a.model_path, a.target)
    if (
        not 1 <= a.max_kpts <= 307200
        or not -1 <= a.min_cossim <= 1
        or not 0 < a.ransac_thresh < math.inf
    ):
        raise ValueError("Invalid feature count, cosine or RANSAC threshold")
    if a.dry_run:
        print(a.target, "640x480", a.model_path, "match" if a.image1 else "extract")
        return
    if not a.model_path or not a.image0:
        raise ValueError("Provide --model-path and --image0")
    return a


def deliver(args, images, result):
    """Emit JSON and optionally draw correspondences in original coordinates."""
    import cv2
    import numpy as np
    from utils.py_utils.assets import sha256_file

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
        canvas = np.zeros((max(len(a), len(b)), a.shape[1] + b.shape[1], 3), np.uint8)
        canvas[: len(a), : a.shape[1]] = a
        canvas[: len(b), a.shape[1] :] = b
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
