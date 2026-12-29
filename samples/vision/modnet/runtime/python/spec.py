# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Published and converted MODNet asset identity and host-safe selection.

Keeping manifest resolution here keeps ``modnet.py`` independent of ``cli.py``
and lets host-only ``--list-models`` / ``--dry-run`` avoid OpenCV and board
SDK imports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.py_utils.assets import Asset, list_assets


class BindingError(ValueError):
    """A MODNet selection or metadata contract violation."""


# Resolve sample-relative model paths independent of caller working directory.
SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "x5:modnet:modnet_512x512_rgb.bin"
CONVERTED_ASSET_ID = "x5:modnet:modnet_photographic_portrait_512x512_rgb_bayese_20261102.bin"


@dataclass(frozen=True)
class ModelSelection:
    """One manifest asset and its selected local path.

    Attributes:
        target: Concrete execution target (``x5``, ``s100``, ``s100p``, or ``s600``).
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def _assets() -> tuple[Asset, ...]:
    rows = list_assets("x5", "modnet")
    references = {row.reference for row in rows}
    if ASSET_ID not in references or not references <= {ASSET_ID, CONVERTED_ASSET_ID}:
        raise BindingError("Unknown MODNet manifest contract; review its native binding.")
    if any(row.format != "bin" for row in rows):
        raise BindingError("MODNet X5 artifacts must be bin models.")
    # Append verified S-series HBM profiles registered alongside converted_assets.json.
    path = SAMPLE_DIR / "model/converted_assets.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("sample") != "modnet":
            raise BindingError("Invalid converted MODNet registry.")
        published = list_assets("s", "modnet")
        for profile in data["profiles"].values():
            for target, expected in profile.items():
                matches = [
                    a for a in published
                    if a.filename == expected["filename"]
                    and a.filename.startswith(target + "/")
                    and a.format == "hbm"
                    and a.sha256 == expected["sha256"]
                    and a.sha256 is not None
                ]
                if len(matches) != 1:
                    raise BindingError("MODNet converted asset differs from its frozen target identity.")
                rows = (*rows, matches[0])
    return tuple(rows)


def list_available_assets(target: Optional[str] = None) -> tuple[Asset, ...]:
    """List registered MODNet assets without board or SDK access.

    Args:
        target: Concrete target filter, or ``auto``/None to list all targets.

    Returns:
        tuple[Asset, ...]: Registered assets in manifest order.

    Raises:
        BindingError: The target is unknown.
    """
    if target in (None, "auto"):
        return _assets()
    if target in SUPPORTED_TARGETS:
        return tuple(
            a for a in _assets()
            if (a.group == "x5" if target == "x5" else a.group == "s" and a.filename.startswith(target + "/"))
        )
    raise BindingError(f"Unknown target {target!r}.")


def resolve_selection(
    target: str = "auto",
    *,
    asset_id: Optional[str] = None,
    model_path: "str | Path | None" = None,
) -> ModelSelection:
    """Resolve MODNet's exact manifest asset identity without loading it.

    Args:
        target: Concrete board target, or ``auto`` (defaults to ``x5``).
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
        key = "x5"
    if key not in SUPPORTED_TARGETS:
        raise BindingError(f"Unknown target {key!r}.")
    available = list_available_assets(key)
    reference = asset_id or (
        ASSET_ID if key == "x5" else available[0].reference if len(available) == 1 else None
    )
    matches = [row for row in available if row.reference == reference]
    if len(matches) != 1:
        raise BindingError(f"Unknown MODNet asset-id {reference!r}.")
    asset = matches[0]
    # External local files must be explicitly paired with their manifest asset ID.
    if model_path is not None and asset_id is None:
        raise BindingError("An external model path requires its exact --asset-id.")
    return ModelSelection(
        target=key,
        asset=asset,
        model_path=Path(model_path).expanduser() if model_path else SAMPLE_DIR / "model" / asset.filename,
        explicit_model_path=model_path is not None,
    )
