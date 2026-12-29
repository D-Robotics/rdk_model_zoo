# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Look up the selected deployment artifact in the shared release manifest."""

from utils.py_utils.assets import resolve_asset


def published_asset(path):
    """Require a complete manifest record for this board and filename."""
    board = path.parent.name
    group = "x5" if board == "x5" else "s"
    asset = resolve_asset(f"{group}:yolo26_semseg:{board}/{path.name}")
    if not asset.url or not asset.sha256 or type(asset.size_bytes) is not int or asset.size_bytes < 1:
        raise ValueError(f"Incomplete release manifest entry: {asset.reference}")
    return asset


def show(path):
    """Display the selected release and its installation path."""
    asset = published_asset(path)
    print(f"{asset.url} sha256={asset.sha256} size_bytes={asset.size_bytes} {path}")
