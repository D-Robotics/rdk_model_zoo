# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prepare lossless, already letterboxed YOLOv8-Human calibration images."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .export_human import prepare
else:
    from export_human import prepare


def sha(data):
    return hashlib.sha256(data).hexdigest()


def generate(source, output):
    if output.exists():
        raise FileExistsError(output)
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise ValueError("No calibration images")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        images = Path(tmp) / "images"
        images.mkdir()
        for index, path in enumerate(files):
            data = path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable calibration image: {path.name}")
            expected = prepare(frame).numpy()
            rgb = np.rint(expected[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            dest = images / f"{index:05}.png"
            if not cv2.imwrite(str(dest), rgb[:, :, ::-1]):
                raise OSError(f"Could not write {dest.name}")
            decoded = cv2.imread(str(dest), cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape != (640, 640, 3):
                raise ValueError(f"Invalid PNG: {dest.name}")
            raw = decoded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
            np.testing.assert_array_equal(raw / 255, expected)
            records.append(dict(source=path.name, source_sha256=sha(data), file=dest.name,
                                png_sha256=sha(dest.read_bytes()), rgbchw_sha256=sha(raw.tobytes()),
                                normalized_sha256=sha(expected.tobytes())))
        manifest = dict(opencv=cv2.__version__, images=records)
        (Path(tmp) / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        Path(tmp).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.source, args.output)
