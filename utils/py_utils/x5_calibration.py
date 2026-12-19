# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Convert float32 NCHW calibration arrays to headerless X5 hb_mapper inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def convert(source, destination, shape, count):
    paths = sorted(source.glob("*.npy"))
    if count <= 0 or len(paths) != count or len(shape) != 4 or shape[0] != 1 or min(shape) < 1:
        raise ValueError("Expected a complete calibration set of batch-one NCHW tensors")
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for path in paths:
        data = np.load(path, allow_pickle=False)
        if data.dtype != np.dtype("<f4") or data.shape != tuple(shape) or not np.isfinite(data).all():
            raise ValueError(f"Invalid calibration tensor {path}")
        raw = destination / (path.stem + ".bin")
        data.tofile(raw)
        payload = raw.read_bytes()
        if payload != data.tobytes(order="C"):
            raise IOError(f"Raw calibration mismatch for {path}")
        records.append(dict(file=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            raw=raw.name, raw_sha256=hashlib.sha256(payload).hexdigest()))
    return dict(shape=shape, count=count, dtype="<f4", records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--shape", nargs=4, type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    print(json.dumps(convert(**vars(parser.parse_args())), indent=2))
