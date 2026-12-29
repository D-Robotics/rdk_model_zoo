# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""LaneNet manifest-backed model selection without runtime loading.

``BindingError``, ``ModelSelection``, ``converted_profiles``,
``list_available_assets``, and ``resolve_selection`` live here so
``lanenet.py`` and ``cli.py`` share one selection contract while keeping
dependencies strictly one-way (``cli.py`` -> ``lanenet.py`` -> ``spec.py``).
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets


class BindingError(ValueError):
    """A LaneNet selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "s:lanenet:s100/lanenet256x512.hbm"


@dataclass(frozen=True)
class ModelSelection:
    """One published manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (``s100`` for LaneNet).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
        profile: Optional converted featuremap profile metadata.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False
    profile: Optional[dict] = None


def _asset() -> Asset:
    rows = [a for a in list_assets("s", "lanenet") if a.reference == ASSET_ID]
    if len(rows) != 1 or rows[0].reference != ASSET_ID:
        raise BindingError(f"Expected one manifest asset {ASSET_ID!r}.")
    return rows[0]


def converted_profiles():
    """Load optional converted featuremap profile metadata keyed by asset ID."""
    # Optional converted profiles stay local to this sample's model directory.
    path = SAMPLE_DIR / 'model/converted_featuremap.json'
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if data.get('sample') != 'lanenet':
        raise BindingError('Converted profiles belong to another sample')
    return {p['asset_id']: p for p in data['profiles']}


def list_available_assets(target: Optional[str] = None) -> tuple:
    """List the published S100 asset without board or SDK access.

    Args:
        target: Concrete target filter; other targets publish nothing.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target in (None, "auto", "s100"):
        profiles = converted_profiles()
        return tuple(a for a in list_assets('s', 'lanenet')
                     if a.reference == ASSET_ID or a.reference in profiles)
    if target in SUPPORTED_TARGETS:
        return ()
    raise BindingError(f"Unknown target {target!r}.")


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    model_path: "str | Path | None" = None,
) -> ModelSelection:
    """Resolve LaneNet's exact published asset identity without loading it.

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
    # LaneNet is published only for S100, so ``auto`` resolves to ``s100``.
    key = (target or "auto").lower()
    if key == "auto":
        key = "s100"
    if key != "s100":
        raise BindingError("LaneNet is published only for target s100.")
    profile = converted_profiles().get(asset_id)
    # Converted profiles require an exact artifact digest match in the manifest.
    asset = _asset() if profile is None else next((a for a in list_assets('s', 'lanenet')
                  if a.reference == asset_id and a.sha256 == profile['artifact_sha256']), None)
    if asset is None or (asset_id is not None and asset_id != asset.reference):
        raise BindingError(f"Unregistered LaneNet asset-id {asset_id!r}.")
    if profile is not None and profile['target'] != key:
        raise BindingError('Converted artifact belongs to another target')
    if model_path is not None and asset_id is None:
        raise BindingError(
            "An external model path requires --asset-id s:lanenet:s100/lanenet256x512.hbm."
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
        profile=profile,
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
