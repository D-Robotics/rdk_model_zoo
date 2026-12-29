# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""PointNet manifest-backed model selection without runtime loading.

``BindingError``, ``ModelSelection``, ``list_available_assets``, and
``resolve_selection`` live here so ``pointnet.py`` and ``cli.py`` share one
selection contract while keeping dependencies strictly one-way
(``cli.py`` -> ``pointnet.py`` -> ``spec.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets


class BindingError(ValueError):
    """A PointNet selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "s:pointnet:s100/pointnet.hbm"


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (``s100`` for PointNet).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def _asset() -> Asset:
    # PointNet publishes exactly one S100 HBM entry in the S-series catalog.
    rows = list_assets("s", "pointnet")
    if len(rows) != 1 or rows[0].reference != ASSET_ID:
        raise BindingError(f"Expected one manifest asset {ASSET_ID!r}.")
    return rows[0]


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List the published S100 asset without board or SDK access.

    Args:
        target: Concrete target filter; other targets publish nothing.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target in (None, "auto", "s100"):
        return (_asset(),)
    if target in SUPPORTED_TARGETS:
        return ()
    raise BindingError(f"Unknown target {target!r}.")


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    model_path: "str | Path | None" = None,
) -> ModelSelection:
    """Resolve PointNet's exact published asset identity without loading it.

    Args:
        target: ``auto``/``s100``; other targets publish nothing.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        BindingError: The target, asset, or path combination is invalid.
    """
    # PointNet publishes a single S100 artifact, so ``auto`` selects ``s100``.
    key = (target or "auto").lower()
    if key == "auto":
        key = "s100"
    if key != "s100":
        raise BindingError("PointNet is published only for target s100.")
    asset = _asset()
    if asset_id is not None and asset_id != asset.reference:
        raise BindingError(f"Expected asset-id {asset.reference}, got {asset_id!r}.")
    # External local paths must declare the exact manifest identity they match.
    if model_path is not None and asset_id is None:
        raise BindingError("An external model path requires --asset-id s:pointnet:s100/pointnet.hbm.")
    return ModelSelection(
        target=key,
        asset=asset,
        model_path=Path(model_path).expanduser() if model_path else SAMPLE_DIR / "model" / asset.filename,
        explicit_model_path=model_path is not None,
    )


__all__ = [
    "ASSET_ID",
    "BindingError",
    "ModelSelection",
    "SAMPLE_DIR",
    "SUPPORTED_TARGETS",
    "list_available_assets",
    "resolve_selection",
]
