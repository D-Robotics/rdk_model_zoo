# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Model profile definitions and input validation helpers for RTMPose.

Kept separate from CLI parsing so ``pose.py`` never depends on ``cli.py`` and
CLI dry-runs remain free of OpenCV, NumPy, and board SDK imports.
"""

import math
from pathlib import Path

# Each profile gives crop width, crop height and the number of SimCC rows.
PROFILES = {
    "hand-21": (256, 256, 21),
    "body-17": (192, 256, 17),
    "wholebody-133": (192, 256, 133),
}


def check_path(path, target):
    """Check the compiled model extension before opening a session.

    Args:
        path: Local model path.
        target: Resolved board ID.

    Raises:
        ValueError: The suffix is not .bin for X5 or .hbm for S-series.
    """
    if Path(path).suffix != (".bin" if target == "x5" else ".hbm"):
        raise ValueError(f"Wrong model suffix for {target}")


def box(values):
    """Validate one continuous rectangle without clipping it to the frame.

    Args:
        values: Four source pixel coordinates in a list or tuple.

    Returns:
        Float (x1, y1, x2, y2) with positive width and height.

    Raises:
        ValueError: Coordinates are malformed, exceed 1e8 in magnitude or
            describe an empty region.
    """
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 4
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e8
            for v in values
        )
    ):
        raise ValueError("Expected four finite pixel coordinates")
    x1, y1, x2, y2 = map(float, values)
    if not (x2 > x1 and y2 > y1):
        raise ValueError("Empty bbox")
    return x1, y1, x2, y2
