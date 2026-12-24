"""Fetch a matched, SHA-256 verified MediaPipe graph pair from the release manifest."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from utils.py_utils.assets import Asset, download_asset, list_assets

EXAMPLE = Asset(
    "example", "hand_landmark", "hand.jpg", "jpg",
    "https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg",
    "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12",
)


def pair(target):
    """Resolve both stages before writing anything."""
    ext = "bin" if target == "x5" else "hbm"
    assets = list_assets("x5" if target == "x5" else "s", "hand_landmark")
    result = {}
    for stage in ("palm", "landmark"):
        filename = f"mediapipe_{stage}_{target}.{ext}"
        (asset,) = [a for a in assets if Path(a.filename).name == filename]
        if not asset.sha256 or asset.format != ext or not asset.url:
            raise ValueError(f"Incomplete manifest entry for {stage} on {target}")
        result[Path(target) / stage / f"{stage}.{ext}"] = asset
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=("x5", "s100", "s100p", "s600"), required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-image", action="store_true", help="Also download the example hand.jpg")
    args = parser.parse_args()
    assets = pair(args.target)
    if args.with_image:
        assets[Path(EXAMPLE.filename)] = EXAMPLE
    for path, asset in assets.items():
        dest = args.output_dir / path
        print(download_asset(asset, dest), dest)


if __name__ == "__main__":
    main()
