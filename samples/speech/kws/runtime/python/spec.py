# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Published S100 KWS asset identity and host-safe selection.

This module stays free of NumPy, audio libraries, and board SDK imports so
``--list-models`` and ``--dry-run`` remain lightweight while ``kws.py`` and
``cli.py`` share one-way dependencies on the asset contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets

# Resolve paths relative to samples/speech/kws regardless of caller cwd.
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "s:kws:s100/kws.hbm"


@dataclass(frozen=True)
class Selection:
    """Resolved target board, manifest asset record, and local HBM path.

    Attributes:
        target: Concrete board identifier (``s100`` for KWS).
        asset: Manifest asset entry backing this selection.
        model_path: Local path where the compiled HBM resides.
        explicit_model_path: Whether the caller supplied ``--model-path``.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def list_available_assets(target: str = "auto") -> tuple[Asset, ...]:
    """List manifest-backed KWS assets for the requested board target.

    Args:
        target: Board target filter (``auto``, ``x5``, ``s100``, ``s100p``,
            or ``s600``).

    Returns:
        tuple[Asset, ...]: Published KWS assets matching ``target``.

    Raises:
        ValueError: Target is unknown or the manifest contract is unexpected.
    """
    if target not in ("auto", "s100", "s100p", "s600", "x5"):
        raise ValueError(f"Unknown target {target!r}")
    # Only S100 publishes a KWS HBM artifact.
    if target not in ("auto", "s100"):
        return ()
    assets = tuple(list_assets("s", "kws"))
    if len(assets) != 1 or assets[0].reference != ASSET_ID:
        raise ValueError("Expected the exact S100 KWS publication")
    return assets


def resolve_selection(target: str = "auto", *, asset_id=None, model_path=None) -> Selection:
    """Resolve the exact S100 KWS publication without touching the SDK.

    Args:
        target: Concrete board name or ``auto`` to detect the current host.
        asset_id: Qualified manifest reference; required with ``model_path``.
        model_path: Optional explicit path to an external HBM file.

    Returns:
        Selection: Validated target, asset record, and resolved HBM path.

    Raises:
        ValueError: Target is unsupported or asset/path arguments conflict.
    """
    if target == "auto":
        from utils.py_utils.platforms import detect_target

        target = detect_target()
    if target != "s100":
        raise ValueError("KWS has a published asset only for s100")
    asset = list_available_assets("s100")[0]
    if asset_id is not None and asset_id != ASSET_ID:
        raise ValueError(f"Expected asset-id {ASSET_ID}")
    # External HBM files must explicitly bind to the exact published identity.
    if model_path is not None and asset_id is None:
        raise ValueError(f"An external model path requires --asset-id {ASSET_ID}")
    return Selection(
        target,
        asset,
        (
            Path(model_path).expanduser()
            if model_path
            else SAMPLE_DIR / "model" / asset.filename
        ),
        model_path is not None,
    )
