# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve the published HIMLoco model without importing the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets

SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "x5:himloco:himloco_go2_bayese_1x270.bin"


@dataclass(frozen=True)
class ModelSelection:
    """Published X5 asset and the local path chosen for this run."""

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def resolve_selection(target="auto", *, model_path=None, asset_id=None):
    """Resolve exact X5 asset; alternate paths require its explicit asset identity."""
    if target == "auto":
        from utils.py_utils.platforms import detect_target

        target = detect_target()
    if target != "x5":
        raise ValueError("HIMLoco has a published fused model only for x5")
    assets = list_assets("x5", "himloco")
    if len(assets) != 1 or assets[0].reference != ASSET_ID or assets[0].format != "bin":
        raise ValueError("Expected the single published HIMLoco BIN asset")
    asset = assets[0]
    if asset_id is not None and asset_id != asset.reference:
        raise ValueError(f"Expected asset-id {asset.reference}")
    if model_path is not None and asset_id is None:
        raise ValueError(
            "An external model path requires the explicit matching asset-id"
        )
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model/bayes-e" / asset.filename
    )
    if path.suffix != ".bin":
        raise ValueError("HIMLoco requires an X5 .bin artifact")
    return ModelSelection(target, asset, path, model_path is not None)


def validate_selection(selection):
    """Recheck the publication and path before binding a caller-supplied selection."""
    expected = resolve_selection(
        selection.target,
        model_path=selection.model_path if selection.explicit_model_path else None,
        asset_id=selection.asset.reference,
    )
    if selection != expected:
        raise ValueError("Selection differs from the declared publication and path")
