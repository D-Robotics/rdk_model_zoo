# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run one RTMPose graph over ordered regions of interest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.rtmpose.runtime.python.cli import build_parser, parse_args, deliver
from utils.py_utils.image import read_bgr_image


def main(argv=None):
    """Run all requested regions with one session and release it on error.

    Args:
        argv: Command-line arguments without the program name, or None.

    Raises:
        ValueError: Invalid options, model metadata or prediction inputs.
        OSError: The image, model or output file is inaccessible.
        RuntimeError: The board SDK fails to load or execute the model.
    """
    args = parse_args(argv)
    if args is None:
        return
    # Host previews finish before importing the OpenCV and NumPy pipeline.
    from samples.vision.rtmpose.runtime.python.pose import RTMPose

    image = read_bgr_image(args.image)
    model = RTMPose(args.model_path, args.target, args.variant)
    try:
        # Predict all boxes before drawing so overlapping crops see the same pixels.
        results = [model.predict(image, b) for b in args.boxes]
        deliver(args, image, results)
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"RTMPose: {exc}") from exc
