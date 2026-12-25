"""Download and verify one published YOLO26 SemSeg model."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.vision.yolo26_semseg.model.artifacts import describe, show
from samples.vision.yolo26_semseg.runtime.python.cli import (
    MARCH,
    list_models,
    model_path,
)
from utils.py_utils.assets import Asset, download_asset


def install(path):
    """Verify an existing copy or atomically install the selected release."""
    url, digest, size = describe(path)
    target = path.parent.name
    asset = Asset(
        "x5" if target == "x5" else "s",
        "yolo26_semseg",
        f"{target}/{path.name}",
        path.suffix[1:],
        url,
        digest,
    )
    download_asset(asset, path)
    if path.stat().st_size != size:
        raise ValueError("Artifact size mismatch")


def main():
    """Select a release without loading board SDKs."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--target",
        type=str,
        choices=["auto", *MARCH],
        default="auto",
        help="Board to install for",
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=list("nsmlx"),
        default="n",
        help="Model size",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="Show all matching releases without downloading",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show the selected release without downloading",
    )
    args = parser.parse_args()
    if args.list_models:
        return list_models(args.target)
    path = model_path(args.target, args.variant)
    show(path)
    if not args.dry_run:
        try:
            install(path)
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")


if __name__ == "__main__":
    main()
