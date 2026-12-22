# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run a single rectified stereo pair."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.py_utils.image import read_bgr_image
from samples.vision.dstereo.runtime.python.cli import (
    build_parser,
    parse_args,
    save_results,
)


def main():
    """Run the selected graph and release the SDK even on delivery errors."""
    args = parse_args()
    if args is None:
        return
    from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

    left, right = read_bgr_image(args.left), read_bgr_image(args.right)
    model = DStereoEstimator(args.model, args.target, args.variant)
    try:
        result = model.predict(left, right, args.fx, args.baseline)
        save_results(args, *result)
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
