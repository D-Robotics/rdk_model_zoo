# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""PP-LiteSeg manifest-backed model selection without runtime loading.

``BindingError``, ``ModelSelection``, ``converted_profiles``,
``list_available_assets``, and ``resolve_selection`` live here so
``pp_liteseg.py`` and ``cli.py`` share one selection contract while keeping
dependencies strictly one-way (``cli.py`` -> ``pp_liteseg.py`` -> ``spec.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets, resolve_asset


class BindingError(ValueError):
    """A PP-LiteSeg selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "x5:pp_liteseg:pp_liteseg_stdc1_cityscapes_1024x512_nv12.bin"


def converted_profiles() -> tuple[dict, ...]:
    """Read accepted S profiles without loading a model or board SDK."""
    # Optional converted S-series profiles live under conversion/ as frozen JSON.
    path = SAMPLE_DIR / 'conversion/converted_targets_20261103.json'
    return tuple(json.loads(path.read_text())['profiles']) if path.is_file() else ()


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target.
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False

    @property
    def float_logits(self) -> bool:
        """S profiles consume normalized RGB and expose pre-argmax logits."""
        return self.target != 'x5'


def _asset() -> Asset:
    rows = list_assets("x5", "pp_liteseg")
    if len(rows) != 1 or rows[0].reference != ASSET_ID:
        raise BindingError(f"Expected one manifest asset {ASSET_ID!r}.")
    return rows[0]


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List exact published assets without board or SDK access.

    Args:
        target: Concrete target filter, or auto for all registered profiles.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target not in (None, 'auto', *SUPPORTED_TARGETS):
        raise BindingError(f"Unknown target {target!r}.")
    # Include the historical X5 class-map artifact alongside registered S profiles.
    rows = [_asset()] if target in (None, 'auto', 'x5') else []
    rows.extend(
        resolve_asset('s:pp_liteseg:' + p['components']['model']['filename'])
        for p in converted_profiles()
        if target in (None, 'auto', p['target']['platform'])
    )
    return tuple(rows)


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    model_path: "str | Path | None" = None,
    variant: Optional[str] = None,
) -> ModelSelection:
    """Resolve PP-LiteSeg's exact published asset identity without loading it.

    Args:
        target: Concrete target; auto preserves the X5 default.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.
        variant: Optional converted S variant name.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        BindingError: The target, asset, or path combination is invalid.
    """
    key = (target or "auto").lower()
    if key == "auto":
        key = "x5"
    if key not in SUPPORTED_TARGETS:
        raise BindingError(f'Unknown target {target!r}.')
    if key == 'x5':
        if variant is not None:
            raise BindingError('The X5 default has no named converted S variant.')
        asset = _asset()
    else:
        # S targets require an explicit converted variant or exact asset ID.
        if not asset_id and not variant:
            raise BindingError('Select an exact S --asset-id or converted --variant.')
        profiles = [
            p for p in converted_profiles()
            if p['target']['platform'] == key
            and (variant is None or p['variant'] == variant)
            and (asset_id is None or asset_id == 's:pp_liteseg:' + p['components']['model']['filename'])
        ]
        if len(profiles) != 1:
            raise BindingError('No exact PP-LiteSeg target/variant/asset combination is published.')
        asset = resolve_asset('s:pp_liteseg:' + profiles[0]['components']['model']['filename'])
    if asset_id is not None and asset_id != asset.reference:
        raise BindingError(f"Expected asset-id {asset.reference}, got {asset_id!r}.")
    if model_path is not None and asset_id is None:
        raise BindingError('An external model path requires the exact --asset-id.')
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
    "converted_profiles",
    "list_available_assets",
    "resolve_selection",
]
