# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve published DINOv2 assets without importing the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]
SUPPORTED_TARGETS = ("s100", "s100p", "s600")
MARCHES = {"s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}
VARIANTS = ("legacy", "vits14_224_int16_20261102_o1")
OUTPUTS = ("cls_feat", "patch_feat")
OUTPUT_SHAPES = {
    "cls_feat": (1, 384),
    "patch_feat": (1, 256, 384),
}


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        asset: Manifest asset record backing the selection.
        target: Concrete execution target (s100, s100p, or s600).
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    asset: Asset
    target: str
    model_path: Path
    explicit_model_path: bool = False


def _expected_filename(target: str, variant: str = "legacy") -> str:
    march = MARCHES[target]
    suffix = {"nash-e": "nashe", "nash-m": "nashm", "nash-p": "nashp"}[march]
    version = "_20261102_o1" if variant == "vits14_224_int16_20261102_o1" else ""
    return f"{march}/dinov2_vits14_224_int16_{suffix}{version}.hbm"


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """Return the reviewed HBM rows from the S publication manifest.

    Args:
        target: Concrete target filter; ``auto``/None lists all publications.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        ValueError: The target is unknown or the publication changed.
    """
    if target not in (None, "auto", *SUPPORTED_TARGETS):
        if target == "x5":
            return ()
        raise ValueError(f"Unknown target: {target}")
    assets = list_assets("s", "dinov2")
    # Each board must retain its default even during a partial variant rollout.
    legacy = {_expected_filename(key) for key in SUPPORTED_TARGETS}
    expected = {_expected_filename(key, v) for key in SUPPORTED_TARGETS for v in VARIANTS}
    actual = {asset.filename for asset in assets}
    if (
        len(actual) != len(assets)
        or not legacy.issubset(actual)
        or not actual.issubset(expected)
        or any(asset.format != "hbm" for asset in assets)
    ):
        raise ValueError("DINOv2 publication changed; review its finite contracts first.")
    # Listing all models must work before a board is available.
    if target in (None, "auto"):
        return tuple(asset for asset in assets if asset.filename in expected)
    filenames = {_expected_filename(target, v) for v in VARIANTS}
    return tuple(asset for asset in assets if asset.filename in filenames)


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    variant: Optional[str] = None,
    model_path: "str | Path | None" = None,
    soc_name: Optional[str] = None,
    board_type: Optional[str] = None,
) -> ModelSelection:
    """Resolve an exact published asset without filename or target fallback.

    Args:
        target: ``auto`` resolves the executing board; s100/s100p/s600 are
            the published targets.
        variant: Optional named build, defaulting to legacy.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.
        soc_name: Optional board-identity override for ``auto`` resolution.
        board_type: Optional board-type override for ``auto`` resolution.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        ValueError: The target, asset, or path combination is invalid.
    """
    resolved = resolve_target(target, soc_name=soc_name, board_type=board_type)
    if resolved not in SUPPORTED_TARGETS:
        raise ValueError(f"No published DINOv2 support for {resolved}.")
    if model_path is not None and asset_id is None:
        raise ValueError("An external model-path requires the exact manifest asset-id.")

    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"Unknown DINOv2 variant: {variant}")
    assets = list_available_assets(resolved)
    # An explicit variant must agree with any supplied reference.
    if asset_id is None:
        matches = tuple(a for a in assets if a.filename == _expected_filename(resolved, variant or "legacy"))
    else:
        matches = tuple(a for a in assets if a.reference == asset_id)
        if variant is not None:
            matches = tuple(a for a in matches if a.filename == _expected_filename(resolved, variant))
    if len(matches) != 1:
        available = ", ".join(asset.reference for asset in assets)
        raise ValueError(f"Unknown DINOv2 asset-id {asset_id!r}; available: {available}")
    asset = matches[0]
    path = Path(model_path).expanduser() if model_path is not None else SAMPLE_DIR / "model" / asset.filename
    return ModelSelection(asset, resolved, path, model_path is not None)
