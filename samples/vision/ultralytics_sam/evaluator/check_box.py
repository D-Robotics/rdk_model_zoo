# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate the reference PNG for single-box parity checks."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_sam.runtime.python.pipeline import BoxPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "image", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--box", nargs=4, required=True, type=float)
    parser.add_argument("--target", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--compiled", type=Path)
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None or args.output.suffix.lower() != ".png":
        parser.error("Expected a readable image and a .png output")
    pipe = BoxPipeline(args.model, target=args.target, compiled=args.compiled)
    mask, quality, token = pipe.decode(pipe.encode(image), args.box)
    ok, data = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise RuntimeError("Cannot encode mask")
    with args.output.open("xb") as stream:
        stream.write(data.tobytes())
    print(json.dumps(dict(variant=pipe.metadata["variant"], backend=args.target,
                          quality=quality, token=token, foreground=int(mask.sum()))))


if __name__ == "__main__":
    main()
