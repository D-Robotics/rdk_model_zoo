# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Target and variant catalog resolution for DStereo.

Kept separate from CLI parsing so model modules never depend on ``cli.py`` and
host-only previews never import NumPy, OpenCV, or board SDKs.
"""

import json
from pathlib import Path

from utils.py_utils import platforms

ROOT = Path(__file__).resolve().parents[2]
MODELS = json.loads((ROOT / "model/variants.json").read_text(encoding="utf-8"))[
    "variants"
]


def select_model(target, variant, model=None):
    """Resolve one supported target/variant row and validate its model suffix.

    Args:
        target: Requested board identifier (``auto``, ``x5``, ``s100``, ``s600``).
        variant: Requested graph version (``auto``, ``v2.4``, ``v2.7``, ``v3.1``).
        model: Optional explicit path to a compiled ``.bin`` or ``.hbm`` model.

    Returns:
        Matching variant dictionary from ``model/variants.json``.

    Raises:
        ValueError: If the target disagrees with the local board, the model
            extension mismatches the platform format, or the combination is
            unsupported.
    """
    # Resolve target identity and prevent running a mismatched board profile.
    resolved_target = platforms.resolve_target(target)
    detected_board = platforms.detect_target()
    if detected_board and detected_board != resolved_target:
        raise ValueError("Local board mismatch")

    # Map 'auto' to the default variant per hardware family.
    resolved_variant = variant
    if resolved_variant == "auto":
        resolved_variant = "v2.7" if resolved_target == "x5" else "v3.1"

    for row in MODELS:
        if (row["target"], row["variant"]) == (resolved_target, resolved_variant):
            if model is not None and Path(model).suffix != "." + row["format"]:
                raise ValueError("Wrong model extension")
            return row
    raise ValueError(
        f"Unsupported DStereo combination {resolved_target} {resolved_variant}"
    )
