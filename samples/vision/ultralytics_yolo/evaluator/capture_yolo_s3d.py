# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Collect lossless stereo predictions in independent batches for host scoring."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.stereo_output import StereoOutput


def capture(args):
    paths = sorted((args.root / "images" / args.split / "left").glob("*.jpg"))
    if len(paths) != {"test": 3769, "dev": 540}[args.split]:
        raise ValueError("Incomplete KITTI split")
    if not 0 <= args.start < len(paths) or args.count < 1:
        raise ValueError("Invalid capture range")
    args.output.mkdir(parents=True, exist_ok=True)
    model = StereoOutput(args.model, args.backend, siamese=args.siamese)
    sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    for path in paths[args.start:args.start + args.count]:
        right = path.parent.parent / "right" / path.name
        pair = [p.read_bytes() for p in (path, right)]
        inputs = [cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) for data in pair]
        raw = model.predict(*inputs)
        with (args.output / (path.stem + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, raw=raw, model_sha256=sha, backend=args.backend,
                                inputs=[hashlib.sha256(data).hexdigest() for data in pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--siamese", action="store_true", help="Historical stereo3ddet graph")
    parser.add_argument("--backend", required=True, choices=("x5", "s100", "s100p", "s600"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=3769)
    capture(parser.parse_args())
