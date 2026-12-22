"""Freeze expected dataset and graph identities before running board comparisons."""

import argparse
import json
from pathlib import Path

from utils.py_utils.assets import sha256_file
from samples.vision.hand_landmark.model.download import pair


def expected(dataset, export_dir, target, local_models=None):
    """Bind either the release pair or an explicit local experiment to the FP32 export."""
    manifest = json.loads((export_dir / "manifest.json").read_text())
    version = 11 if target == "x5" else 17
    onnx = []
    for stage in ("palm", "landmark"):
        name = f"{stage}_{version}.onnx"
        checksum = sha256_file(export_dir / name)
        if checksum != manifest[name]["sha256"]:
            raise ValueError(f"Changed reference graph {name}")
        onnx.append(checksum)
    if local_models is None:
        board = [asset.sha256 for asset in pair(target).values()]
    else:
        suffix = ".bin" if target == "x5" else ".hbm"
        if any(p.suffix != suffix or not p.stat().st_size for p in local_models):
            raise ValueError(f"Expected nonempty {suffix} artifacts")
        board = [sha256_file(p) for p in local_models]
        if len(set(board)) != 2:
            raise ValueError("Expected distinct palm and landmark artifacts")
    return {"dataset": sha256_file(dataset), "onnx": onnx, target: board}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "export-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--target", choices=["x5", "s100", "s100p", "s600"], required=True
    )
    parser.add_argument(
        "--local-models",
        nargs=2,
        type=Path,
        metavar=("PALM", "LANDMARK"),
        help="Pin experimental files instead of release hashes",
    )
    args = parser.parse_args()
    result = expected(args.dataset, args.export_dir, args.target, args.local_models)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
