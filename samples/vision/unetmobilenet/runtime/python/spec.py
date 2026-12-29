# Copyright (c) 2025-2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Published UnetMobileNet asset identity and host-safe target selection.

Keeping manifest resolution here keeps ``unetmobilenet.py`` independent of
``cli.py`` and lets host-only inspection modes run without OpenCV or board SDK
imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

# Resolve sample-relative model files regardless of caller working directory.
SAMPLE_DIR = Path(__file__).resolve().parents[2]
SUPPORTED_TARGETS = ('x5', 's100', 's100p', 's600')
FILE_NAME = 'unet_mobilenet_1024x2048_nv12.hbm'


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (s100 or s600).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List published UnetMobileNet assets for a target.

    Args:
        target: Concrete target filter; ``auto``/None lists all publications.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        ValueError: The target is unknown.
    """
    rows = tuple(list_assets('s', 'unetmobilenet'))
    if target in (None, 'auto'):
        return rows
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f'Unknown target {target!r}')
    # Match entries by their target directory prefix in docs/release/s/models.yaml.
    return tuple(a for a in rows if a.filename.startswith(target + '/'))


def resolve_selection(target: str = 'auto', *, asset_id: Optional[str] = None,
                      model_path: Optional[str] = None) -> ModelSelection:
    """Resolve the published UnetMobileNet artifact for a command.

    Args:
        target: ``auto``/None resolves the executing board; s100 or s600 are
            the published targets.
        asset_id: Qualified manifest reference; a ``model_path`` override
            requires the exact reference.
        model_path: Optional explicit local path for the selected asset.

    Returns:
        ModelSelection: Concrete target, manifest asset, and local path.

    Raises:
        ValueError: The target, asset, or path combination is invalid.
    """
    rows = list_available_assets()
    if asset_id is not None:
        matches = [asset for asset in rows if asset.reference == asset_id]
        if len(matches) != 1:
            raise ValueError(f'Unknown UnetMobileNet asset-id {asset_id!r}')
        inferred = matches[0].filename.split('/')[0]
        if target in (None, 'auto'):
            target = inferred
        elif target != inferred:
            raise ValueError('target and asset-id select different artifacts')
    key = resolve_target(target) if target in (None, 'auto') else target
    if key not in ('s100', 's600'):
        raise ValueError(f'UnetMobileNet has no published asset for {key}')
    matches = [asset for asset in rows if asset.filename == f'{key}/{FILE_NAME}']
    if len(matches) != 1:
        raise ValueError(f'Expected one UnetMobileNet asset for {key}')
    # External local files must explicitly match a registered manifest identity.
    if model_path is not None and asset_id is None:
        raise ValueError('External model paths require the exact --asset-id')
    asset = matches[0]
    path = Path(model_path).expanduser() if model_path is not None else SAMPLE_DIR / 'model' / asset.filename
    return ModelSelection(key, asset, path, model_path is not None)
