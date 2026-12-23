"""Project FreiHAND training annotations for the first RGB background variant."""

import argparse
import json
from pathlib import Path
import numpy as np
from utils.py_utils.assets import sha256_file


def project(root, start, count):
    """Return MediaPipe-ordered XY labels from camera-space XYZ and intrinsics."""
    xyz = json.loads((root / "training_xyz.json").read_text())
    cameras = json.loads((root / "training_K.json").read_text())
    if start < 0 or count <= 0 or start + count > min(len(xyz), len(cameras)):
        raise ValueError("Invalid subset")
    rows = []
    for i in range(start, start + count):
        image = f"training/rgb/{i:08d}.jpg"
        points = np.array(xyz[i]) @ np.array(cameras[i]).T
        if points.shape != (21, 3) or not np.all(points[:, 2] > 0):
            raise ValueError(image)
        rows.append(
            dict(
                image=image,
                sha256=sha256_file(root / image),
                xy=(points[:, :2] / points[:, 2:]).tolist(),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(project(args.root, args.start, args.count), allow_nan=False) + "\n"
    )
