# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Target path validation helper shared by XFeat model and CLI modules."""

from pathlib import Path


def check_path(path, target):
    """Check the model format before loading the board SDK.

    Args:
        path: Local compiled graph path.
        target: Resolved board ID, x5, s100, s100p or s600.

    Raises:
        ValueError: The path lacks the target's .bin or .hbm suffix.
    """
    if Path(path).suffix != (".bin" if target == "x5" else ".hbm"):
        raise ValueError(f"Wrong model suffix for {target}")
