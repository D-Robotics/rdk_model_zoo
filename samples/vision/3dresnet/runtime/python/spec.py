# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Manifest selection and static model contracts for R3D-18, usable without the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]
SUPPORTED_TARGETS = ("s100",)
ASSET_FILENAME = "s100/r3d_18.hbm"
ASSET_ID = "s:3dresnet:s100/r3d_18.hbm"
INPUT_SHAPE = (1, 3, 16, 112, 112)
CLASS_COUNT = 400


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        asset: Manifest asset record backing the selection.
        target: Concrete execution target (``s100``).
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    asset: Asset
    target: str
    model_path: Path
    explicit_model_path: bool = False


def _published_asset() -> Asset:
    # The separate feature-map export has its own input contract.
    assets = tuple(
        asset for asset in list_assets("s", "3dresnet") if asset.filename == ASSET_FILENAME
    )
    if len(assets) != 1 or assets[0].format != "hbm":
        raise ValueError("The published 3DResNet S100 HBM asset is missing or changed.")
    return assets[0]


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List published R3D-18 assets for a target.

    Args:
        target: Concrete target filter; ``auto``/None resolves to S100.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.
    """
    # Listing works on hosts without probing the local board.
    if target not in (None, "auto", *SUPPORTED_TARGETS):
        return ()
    return (_published_asset(),)


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    model_path: "str | Path | None" = None,
    soc_name: Optional[str] = None,
    board_type: Optional[str] = None,
) -> ModelSelection:
    """Resolve the published R3D-18 artifact for a command.

    Args:
        target: ``auto`` resolves the executing board; s100 is the only
            published target.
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
        raise ValueError(f"No published 3DResNet support for {resolved}.")
    # An external path still needs an explicit link to the published artifact.
    if model_path is not None and asset_id is None:
        raise ValueError("An external model-path requires the exact manifest asset-id.")
    asset = _published_asset()
    if asset_id is not None and asset_id != asset.reference:
        raise ValueError(f"Unknown 3DResNet asset-id {asset_id!r}; expected {asset.reference!r}.")
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / asset.filename
    )
    return ModelSelection(asset, resolved, path, model_path is not None)
