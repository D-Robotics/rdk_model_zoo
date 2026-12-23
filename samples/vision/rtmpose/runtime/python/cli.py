# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Model profiles, command-line validation and overlay delivery."""

import argparse
import json
import math
from pathlib import Path
from utils.py_utils.platforms import resolve_target

PROFILES = {
    "hand-21": (256, 256, 21),
    "body-17": (192, 256, 17),
    "wholebody-133": (192, 256, 133),
}
MARCH = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}


def check_path(path, target):
    """Reject artifacts belonging to another SDK."""
    if Path(path).suffix != (".bin" if target == "x5" else ".hbm"):
        raise ValueError(f"Wrong model suffix for {target}")


def box(values):
    """Validate a finite source-space xyxy rectangle."""
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 4
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e8
            for v in values
        )
    ):
        raise ValueError("Expected four finite pixel coordinates")
    a, b, c, d = map(float, values)
    if not (c > a and d > b):
        raise ValueError("Empty bbox")
    return a, b, c, d


def boxes(value):
    """Accept CSV, inline JSON or a JSON file, retaining input order."""
    if value is None:
        return [None]
    if value.endswith(".json"):
        rows = json.loads(Path(value).read_text())
    elif value.startswith("["):
        rows = json.loads(value)
    else:
        rows = [list(map(float, value.split(",")))]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty bbox list")
    return [box(row) for row in rows]


def build_parser():
    """Build a parser without loading the SDK."""
    p = argparse.ArgumentParser(
        description="RTMPose top-down SimCC", allow_abbrev=False
    )
    p.add_argument("--target", choices=["auto", *MARCH], default="auto")
    p.add_argument("--variant", choices=PROFILES, default="body-17")
    p.add_argument("--model-path")
    p.add_argument("--image")
    p.add_argument("--bbox", help="x1,y1,x2,y2 or JSON array of boxes / .json path")
    p.add_argument("--score-thres", type=float, default=0.3)
    p.add_argument("--output-dir", default="outputs")
    for key in ("no-save", "list-models", "dry-run"):
        p.add_argument("--" + key, action="store_true")
    return p


def parse_args(argv=None):
    """Validate previews and require explicit local files for inference."""
    args = build_parser().parse_args(argv)
    if args.list_models:
        for t, m in MARCH.items():
            print(t, m, *PROFILES)
        return
    args.target = resolve_target(args.target)
    if args.model_path:
        check_path(args.model_path, args.target)
    if not 0 <= args.score_thres <= 1:
        raise ValueError("Expected threshold in [0,1]")
    args.boxes = boxes(args.bbox)
    if args.dry_run:
        print(args.target, args.variant, PROFILES[args.variant], args.model_path)
        return
    if not args.model_path or not args.image:
        raise ValueError("Provide --model-path and --image")
    return args


def deliver(args, image, results):
    """Print ordered keypoints and optionally render visible points."""
    print(json.dumps([r.tolist() for r in results], allow_nan=False))
    if args.no_save:
        return
    import cv2

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for points in results:
        for x, y, s in points:
            if float(s) >= args.score_thres:
                cv2.circle(
                    image, (round(float(x)), round(float(y))), 3, (0, 220, 255), -1
                )
    if not cv2.imwrite(str(out / "pose.png"), image):
        raise OSError("Cannot save pose.png")
