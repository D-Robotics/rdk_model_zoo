# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve published Depth Anything V2 assets without importing the board SDK."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets


class BindingError(ValueError):
    """A Depth Anything V2 selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "s:depth_anything_v2:s100/depth_any.hbm"
SMALL_ASSET_ID = "s:depth_anything_v2:s100/depth_anything_v2_small_518x686_nashe_20261102_o1.hbm"
VARIANT_ASSETS = {"legacy": ASSET_ID, "small-518x686-o1": SMALL_ASSET_ID}
# The original two variants have S100 bindings only.
VARIANT_TARGET_ASSETS = {name: {"s100": ref} for name, ref in VARIANT_ASSETS.items()}
_CONVERTED_EXPECTED = {}
_converted_path = SAMPLE_DIR / 'model/converted_assets.json'
if _converted_path.exists():
    _converted = json.loads(_converted_path.read_text())
    if _converted.get('sample') != 'depth_anything_v2':
        raise BindingError('Invalid converted Depth Anything V2 registry.')
    # Preserve the expected digest for each target when joining the manifest.
    for _variant, _targets in _converted["profiles"].items():
        VARIANT_TARGET_ASSETS[_variant] = {}
        for _target, _entry in _targets.items():
            _reference = "s:depth_anything_v2:" + _entry["filename"]
            VARIANT_TARGET_ASSETS[_variant][_target] = _reference
            _CONVERTED_EXPECTED[_reference] = _entry["sha256"]
        VARIANT_ASSETS[_variant] = next(iter(VARIANT_TARGET_ASSETS[_variant].values()))

# All Small profiles use the same fixed stretch and normalization.
SMALL_ASSET_IDS = frozenset(
    reference
    for name, targets in VARIANT_TARGET_ASSETS.items()
    if name != "legacy"
    for reference in targets.values()
)


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (for example, ``s100``).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def _asset(reference=ASSET_ID) -> Asset:
    rows = [row for row in list_assets("s", "depth_anything_v2") if row.reference == reference]
    if len(rows) != 1:
        raise BindingError(f"No unique manifest asset {reference!r}; this variant is not published.")
    if reference in _CONVERTED_EXPECTED and rows[0].sha256 != _CONVERTED_EXPECTED[reference]:
        raise BindingError('Depth Anything V2 manifest differs from its converted identity.')
    return rows[0]


def list_available_assets(target: Optional[str] = None) -> tuple:
    """List recognized published S-series assets without board or SDK access.

    Args:
        target: Concrete target filter for registered S-series profiles.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target not in (None, "auto", *SUPPORTED_TARGETS):
        raise BindingError(f"Unknown target {target!r}.")
    references = {
        ref for targets in VARIANT_TARGET_ASSETS.values()
        for board, ref in targets.items() if target in (None, "auto", board)
    }
    return tuple(row for row in list_assets("s", "depth_anything_v2") if row.reference in references)


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    variant: Optional[str] = None,
    model_path: "str | Path | None" = None,
) -> ModelSelection:
    """Resolve Depth Anything V2's exact published asset identity without loading it.

    Args:
        target: ``auto`` or a registered S-series target; auto keeps S100.
        variant: Explicit legacy or public Small binding; omitted keeps legacy.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        BindingError: The target, asset, or path combination is invalid.
    """
    key = (target or "auto").lower()
    if key == "auto":
        key = "s100"
    if key not in SUPPORTED_TARGETS:
        raise BindingError(f'Unknown target {key!r}.')
    if variant is not None and variant not in VARIANT_TARGET_ASSETS:
        raise BindingError(f"Unknown variant {variant!r}.")
    if variant is None:
        reference = asset_id or ASSET_ID
    else:
        reference = VARIANT_TARGET_ASSETS[variant].get(key)
    if reference is None or not any(targets.get(key) == reference for targets in VARIANT_TARGET_ASSETS.values()):
        raise BindingError(f"Unknown asset-id {reference!r}.")
    if asset_id is not None and asset_id != reference:
        raise BindingError("The asset-id and variant select different models.")
    asset = _asset(reference)
    if model_path is not None and asset_id is None:
        raise BindingError(
            "An external model path requires its exact --asset-id."
        )
    return ModelSelection(
        target=key,
        asset=asset,
        model_path=(
            Path(model_path).expanduser()
            if model_path
            else SAMPLE_DIR / "model" / asset.filename
        ),
        explicit_model_path=model_path is not None,
    )
