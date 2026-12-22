"""Fetch a matched, SHA-256 verified MediaPipe graph pair from the release manifest."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from utils.py_utils.assets import download_asset, list_assets


def pair(target):
    """Resolve both stages before writing anything."""
    ext = "bin" if target == "x5" else "hbm"
    assets = list_assets("x5" if target == "x5" else "s", "hand_landmark")
    result = {}
    for stage in ("palm", "landmark"):
        prefix = f"mediapipe_{stage}_{target}_v2_"
        (asset,) = [a for a in assets if Path(a.filename).name.startswith(prefix)]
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
    args = parser.parse_args()
    for path, asset in pair(args.target).items():
        dest = args.output_dir / path
        print(download_asset(asset, dest), dest)


if __name__ == "__main__":
    main()
