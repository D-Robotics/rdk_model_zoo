# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract XFeat descriptors or match two images."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.xfeat.runtime.python.cli import build_parser, parse_args, deliver
from utils.py_utils.image import read_bgr_image


def main(argv=None):
    """Extract one or two feature sets in a shared session and deliver the result.

    Args:
        argv: Optional CLI arguments without the program name.

    Raises:
        ValueError: An option, input image or graph tensor is invalid.
        OSError: A model or image cannot be read or results cannot be saved.
        RuntimeError: The board SDK cannot load or execute the graph.
    """
    # Finish host-only commands before importing the inference stack.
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
        # The first result owns its arrays, so the second pass can reuse SDK buffers.
        if len(images) == 2:
            result = match(
                result, model.predict(images[1]), args.min_cossim, args.ransac_thresh
            )
        deliver(args, images, result)
    finally:
        # Release the session even if matching or output delivery fails.
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"XFeat: {exc}") from exc
