# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Build the two OE calibration layouts from the exact encoder preprocessing."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_sam.runtime.python.pipeline import sha
from samples.vision.ultralytics_sam.runtime.python.prompts import normalized, prepare


def generate(source, output):
    files = sorted(source.glob("*.jpg"))
    if len(files) < 32:
        raise ValueError("Supply at least 32 training images")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("x5", "s"):
        (output / folder).mkdir()
    records = []
    for i, path in enumerate(files):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path.name)
        value = normalized(prepare(image))
        raw = output / "x5" / f"{i:04}.bin"
        npy = output / "s" / f"{i:04}.npy"
        value.tofile(raw)
        np.save(npy, value)
        records.append(dict(name=path.name, source=sha(path), x5=sha(raw), s=sha(npy)))
    (output / "sources.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    generate(**vars(parser.parse_args()))
