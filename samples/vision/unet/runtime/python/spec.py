# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Manifest selection and static model contracts for UNet, usable without the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets


class BindingError(ValueError):
    """A UNet selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
VARIANTS = ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (``x5`` for UNet).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
        variant: UNet backbone variant name.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False
    variant: str = "resnet18"


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List published UNet assets for a target.

    Args:
        target: Concrete target or ``auto``/None for the X5 publication.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target in (None, "auto", "x5"):
        return tuple(list_assets("x5", "unet"))
    if target in SUPPORTED_TARGETS:
        return ()
    raise BindingError(f"Unknown target {target!r}")


def resolve_selection(
    target: str = "auto",
    *,
    variant: Optional[str] = None,
    asset_id: Optional[str] = None,
    model_path: Optional[str] = None,
) -> ModelSelection:
    """Resolve the published UNet artifact for a command.

    Args:
        target: ``auto``/``x5``; other targets publish nothing.
        variant: Backbone variant; defaults to resnet18.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        BindingError: The target, variant, asset, or path combination is
            invalid.
    """
    key = (target or "auto").lower()
    # The catalog has a single target, so previewing it needs no board detection.
    if key == "auto":
        key = "x5"
    if key != "x5":
        raise BindingError("UNet has published assets only for x5.")
    rows = list_available_assets(key)
    if asset_id is not None:
        matches = [a for a in rows if a.reference == asset_id]
        if len(matches) != 1:
            raise BindingError(f"Unknown UNet asset {asset_id!r}")
        # Derive the backbone only from the matched manifest filename.
        inferred = matches[0].filename.removeprefix("unet_").split("_voc_")[0]
        if variant is not None and variant != inferred:
            raise BindingError("variant and asset-id select different UNet artifacts")
        variant = inferred
    variant = variant or "resnet18"
    if variant not in VARIANTS:
        raise BindingError(f"Unknown UNet backbone {variant!r}")
    filename = f"unet_{variant}_voc_512x512_nv12.bin"
    matches = [a for a in rows if a.filename == filename]
    if len(matches) != 1:
        raise BindingError(f"Expected one manifest asset for {variant}")
    # A local filename alone cannot establish the compiled model contract.
    if model_path is not None and asset_id is None:
        raise BindingError("External model paths require the exact --asset-id")
    return ModelSelection(
        key,
        matches[0],
        Path(model_path).expanduser() if model_path else SAMPLE_DIR / "model" / filename,
        model_path is not None,
        variant,
    )
