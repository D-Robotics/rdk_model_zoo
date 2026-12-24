# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract XFeat descriptors or match two images."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.xfeat.runtime.python.cli import build_parser, parse_args, deliver
from utils.py_utils.image import read_bgr_image


def main(argv=None):
    """Release the runtime on inference and output errors."""
    args = parse_args(argv)
    if args is None:
        return
    from samples.vision.xfeat.runtime.python.matching import XFeat, match

    images = [read_bgr_image(args.image0)]
    if args.image1:
        images.append(read_bgr_image(args.image1))
    model = XFeat(args.model_path, args.target, args.max_kpts)
    try:
        result = model.predict(images[0])
        if len(images) == 2:
            result = match(
                result, model.predict(images[1]), args.min_cossim, args.ransac_thresh
            )
        deliver(args, images, result)
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"XFeat: {exc}") from exc
