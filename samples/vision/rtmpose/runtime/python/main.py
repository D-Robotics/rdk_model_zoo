# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run one RTMPose graph over ordered regions of interest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.rtmpose.runtime.python.cli import build_parser, parse_args, deliver
from utils.py_utils.image import read_bgr_image


def main(argv=None):
    """Release the runtime on inference and output errors."""
    args = parse_args(argv)
    if args is None:
        return
    from samples.vision.rtmpose.runtime.python.pose import RTMPose

    image = read_bgr_image(args.image)
    model = RTMPose(args.model_path, args.target, args.variant)
    try:
        results = [model.predict(image, b) for b in args.boxes]
        deliver(args, image, results)
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"RTMPose: {exc}") from exc
