# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Build an independent calibration set from a directory of training frames."""

import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
from utils.py_utils.image import read_bgr_image


def prepare(source, output):
    """Copy sorted training images and add a deterministic exposure sweep."""
    files = sorted(
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".ppm")
    )
    if not files:
        raise ValueError("Empty training directory")
    output.mkdir(parents=True, exist_ok=False)
    for i, path in enumerate(files):
        shutil.copyfile(path, output / path.name)
        if i % 4:
            continue
        gamma = 1.8 if i % 8 == 0 else 0.65
        lut = np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
        pixels = cv2.LUT(read_bgr_image(path), lut)
        name = output / f"{path.stem}_gamma.png"
        if (source / name.name).exists() or name.exists():
            raise ValueError(f"Calibration filename collision: {name}")
        if not cv2.imwrite(str(name), pixels):
            raise OSError(f"Cannot save {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.images, args.output_dir)
