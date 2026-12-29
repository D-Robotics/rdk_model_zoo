# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for DStereo stereo depth inference.

Pipeline flow:
    1. Parse CLI arguments and resolve the target board/variant (no SDK loaded).
    2. Decode the rectified left and right BGR input frames.
    3. Instantiate ``DStereoEstimator`` and run ``predict()``.
    4. Write disparity/depth arrays, previews, and JSON metadata, then release
       the SDK session cleanly.
"""

import sys
from pathlib import Path

# Ensure repository root is importable when invoked directly via python3.
ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from samples.vision.dstereo.runtime.python.cli import (
    build_parser,
    parse_args,
    save_results,
)
from utils.py_utils.image import read_bgr_image


def main():
    """Run one rectified stereo pair and release the SDK on all exit paths."""
    # Step 1: Parse arguments; returns None after --list-models or --dry-run.
    args = parse_args()
    if args is None:
        return

    # Lazy-import DStereoEstimator so host inspection commands remain SDK-free.
    from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

    # Step 2: Load the rectified BGR stereo image pair.
    left_image = read_bgr_image(args.left)
    right_image = read_bgr_image(args.right)

    # Step 3: Run BPU inference and ensure the runtime session is always closed.
    model = DStereoEstimator(args.model, args.target, args.variant)
    try:
        disparity, depth = model.predict(left_image, right_image, args.fx, args.baseline)
        # Step 4: Save NumPy arrays, Turbo preview, optional depth, and report.json.
        save_results(args, disparity, depth)
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
