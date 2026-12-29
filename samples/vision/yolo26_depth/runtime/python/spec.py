# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve published YOLO26 Depth assets without importing the board SDK."""

from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]
TARGETS = ("x5", "s100", "s100p", "s600")
VARIANTS = ("n", "s", "m", "l", "x")
MARCH = {"s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}
LITE_CALIBRATION = {"l": (1.0, -0.2498779296875), "x": (1.0, -0.316650390625)}


@dataclass(frozen=True)
class ModelSelection:
    """Published contract, preprocessing profile and local model path."""

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool
    variant: str
    profile: str
    converted_model: bool = False


def list_available_assets(target=None):
    """List all published artifacts or filter by a concrete board target."""
    # X5 uses BIN files while S models are grouped by compiler march.
    if target not in (None, "auto", *TARGETS):
        raise ValueError(f"Unknown target {target!r}")
    rows = tuple(list_assets("x5", "yolo26_depth")) + tuple(
        list_assets("s", "yolo26_depth")
    )
    if target in (None, "auto"):
        return rows
    if target == "x5":
        return tuple(a for a in rows if a.filename.endswith(".bin"))
    return tuple(a for a in rows if a.filename.startswith(MARCH[target] + "/"))


def resolve_selection(
    target="auto",
    *,
    variant=None,
    asset_id=None,
    model_path=None,
    converted_model=False,
):
    """Select an artifact by exact reference or target and variant.

    Args:
        target: Board target, or auto to use the asset identity or local board.
        variant: Model size, defaulting to n when no asset is specified.
        asset_id: Qualified manifest reference.
        model_path: Optional path to the corresponding compiled model.
        converted_model: Use the published contract for a local conversion.

    Returns:
        ModelSelection: Resolved artifact, input profile and local path.

    Raises:
        ValueError: The request is incomplete, inconsistent or unpublished.
    """
    if converted_model and (model_path is None or asset_id is None):
        raise ValueError(
            "Converted models require --model-path and an exact --asset-id contract reference"
        )
    # An exact reference determines both board and size on a host without an SDK.
    if asset_id is not None:
        matches = [a for a in list_available_assets() if a.reference == asset_id]
        if len(matches) != 1:
            raise ValueError(f"Unknown YOLO26 Depth asset-id {asset_id!r}")
        asset = matches[0]
        inferred = (
            "x5"
            if asset.filename.endswith(".bin")
            else next(t for t, m in MARCH.items() if asset.filename.startswith(m + "/"))
        )
        inferred_variant = Path(asset.filename).name[len("yolo26")]
        if target not in (None, "auto", inferred) or variant not in (
            None,
            inferred_variant,
        ):
            raise ValueError("target/variant and asset-id select different artifacts")
        target, variant = inferred, inferred_variant
    target = resolve_target(target) if target in (None, "auto") else target
    variant = "n" if variant is None else variant
    if target not in TARGETS or variant not in VARIANTS:
        raise ValueError(f"Unsupported target/variant: {target!r}/{variant!r}")
    # Only the large S-series models consume normalized RGB instead of NV12.
    profile = "lite" if target != "x5" and variant in LITE_CALIBRATION else "nv12"
    if target == "x5":
        filename = f"yolo26{variant}_depth_bayese_768x768_nv12.bin"
    else:
        march = MARCH[target]
        suffix = march.replace("-", "")
        filename = (
            f"{march}/yolo26{variant}_depth_lite_{suffix}_768x768.hbm"
            if profile == "lite"
            else f"{march}/yolo26{variant}_depth_{suffix}_768x768_nv12.hbm"
        )
    rows = [asset] if asset_id is not None else [
        a for a in list_available_assets(target) if a.filename == filename
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one published artifact for {target}/{variant}")
    if model_path is not None and asset_id is None:
        raise ValueError("External model paths require the exact --asset-id")
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / rows[0].filename
    )
    return ModelSelection(
        target, rows[0], path, model_path is not None, variant, profile, converted_model
    )
