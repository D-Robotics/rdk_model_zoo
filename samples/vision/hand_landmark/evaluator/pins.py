"""Freeze expected dataset and graph identities before running board comparisons."""

import argparse
import json
from pathlib import Path

from utils.py_utils.assets import sha256_file
from samples.vision.hand_landmark.model.download import pair


def expected(dataset, export_dir, target):
    """Bind the release manifest and the matching verified FP32 export."""
    manifest = json.loads((export_dir / "manifest.json").read_text())
    version = 11 if target == "x5" else 17
    onnx = []
    for stage in ("palm", "landmark"):
        name = f"{stage}_{version}.onnx"
        checksum = sha256_file(export_dir / name)
        if checksum != manifest[name]["sha256"]:
            raise ValueError(f"Changed reference graph {name}")
        onnx.append(checksum)
    board = [asset.sha256 for asset in pair(target).values()]
    return {"dataset": sha256_file(dataset), "onnx": onnx, target: board}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "export-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--target", choices=["x5", "s100", "s100p", "s600"], required=True
    )
    args = parser.parse_args()
    result = expected(args.dataset, args.export_dir, args.target)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
