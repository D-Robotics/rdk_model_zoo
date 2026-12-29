# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Fetch one published RTMPose model from the S-series manifest."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.vision.rtmpose.runtime.python.cli import PROFILES
from utils.py_utils.assets import download_asset, resolve_asset


def main(argv=None):
    """Download or verify the selected model without overwriting local files."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--target", choices=["s100", "s100p", "s600"], required=True)
    parser.add_argument("--variant", choices=PROFILES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    filename = f"rtmpose_{args.variant.replace('-', '_')}_{args.target}.hbm"
    asset = resolve_asset(f"s:rtmpose:{filename}")
    if not asset.sha256 or not asset.url or not asset.url.startswith("https://"):
        parser.error("Missing HTTPS URL or SHA-256 in the S-series manifest")
    path = args.output_dir / filename
    digest = download_asset(asset, path)
    print(f"{digest}  {path}")


if __name__ == "__main__":
    main()
