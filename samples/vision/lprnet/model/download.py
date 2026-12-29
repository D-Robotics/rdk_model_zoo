# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Explicit LPRNet asset downloader; never invoked by runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.py_utils.assets import download_asset
from samples.vision.lprnet.runtime.python.cli import SUPPORTED_TARGETS, resolve_selection


ASSET_ID = "x5:lprnet:lpr.bin"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download one exact published LPRNet model.")
    parser.add_argument("--target", choices=SUPPORTED_TARGETS, default="x5")
    parser.add_argument("--asset-id")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    asset = resolve_selection(args.target, asset_id=args.asset_id).asset
    destination = args.output_dir / asset.filename
    digest = download_asset(asset, destination)
    print(f"Prepared {asset.reference} at {destination} (observed_sha256={digest})")
    if asset.sha256 is None:
        print("Publisher sha256: null (unknown)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
