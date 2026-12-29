# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Download an XFeat model and optionally its upstream example pair."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from utils.py_utils.assets import Asset, download_asset, resolve_asset

IMAGES = {
    "ref.png": "1292e2ba509b338a05820e7bf62dcda0b26688a4a4307996ee7c295e6627bee2",
    "tgt.png": "ffd0fe993cd7967f2e0e44495c9f60828f8e2d6a61440ede4a951ee67b865613",
}


def main(argv=None):
    """Verify existing files or download them to the selected directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--target", choices=["x5", "s100", "s100p", "s600"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-images", action="store_true")
    args = parser.parse_args(argv)
    group, ext = ("x5", "bin") if args.target == "x5" else ("s", "hbm")
    stem = f"xfeat_{args.target}"
    model = resolve_asset(f"{group}:xfeat:{stem}.{ext}")
    if not model.sha256 or not model.url or not model.url.startswith("https://"):
        parser.error("Missing HTTPS URL or SHA-256 in the model manifest")
    assets = [model]
    if args.with_images:
        base = f"https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_{args.target}/xfeat/{stem}/v1/"
        for name, digest in IMAGES.items():
            assets.append(Asset(group, "xfeat", name, "png", base + name, digest))
    for asset in assets:
        path = args.output_dir / asset.filename
        print(f"{download_asset(asset, path)}  {path}")


if __name__ == "__main__":
    main()
