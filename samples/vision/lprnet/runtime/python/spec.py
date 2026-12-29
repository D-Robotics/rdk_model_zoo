# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve published LPRNet assets without importing the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target


class BindingError(ValueError):
    """A LPRNet selection or metadata contract violation."""


SUPPORTED_TARGETS = ("x5", "s100", "s100p", "s600")
SAMPLE_DIR = Path(__file__).resolve().parents[2]
ASSET_ID = "x5:lprnet:lpr.bin"


@dataclass(frozen=True)
class ModelSelection:
    """One exact manifest asset and the path selected for execution.

    Attributes:
        target: Concrete execution target for the selected artifact.
        asset: Manifest asset record backing the selection.
        model_path: Local compiled model path.
        explicit_model_path: Whether the caller supplied the path explicitly.
    """

    target: str
    asset: Asset
    model_path: Path
    explicit_model_path: bool = False


def list_available_assets(target: str | None = None) -> tuple[Asset, ...]:
    """List exact target assets without detecting hardware or loading an SDK."""
    if target not in (None, "auto") + SUPPORTED_TARGETS:
        raise BindingError(f"Unknown target {target!r}.")
    # Listing with auto includes every target and never probes the host.
    rows = list_assets("x5", "lprnet") + list_assets("s", "lprnet")
    return tuple(
        row for row in rows
        if target in (None, "auto")
        or (row.group == "x5" and target == "x5")
        or (row.group == "s" and row.filename.split("/", 1)[0] == target)
    )


def resolve_selection(
    target: str = "auto", *, asset_id: str | None = None,
    model_path: str | Path | None = None,
) -> ModelSelection:
    """Select a published plate recognizer for the requested board.

    Args:
        target: Concrete target or auto to detect the local board.
        asset_id: Optional exact manifest reference for this target.
        model_path: Optional local path paired with an explicit asset ID.

    Returns:
        ModelSelection: Concrete target, published asset and local path.

    Raises:
        ValueError: The board identity is unknown.
        BindingError: The target, reference or model path is inconsistent.
    """
    key = (target or "auto").lower()
    if key == "auto":
        # Resolve the board before filtering the manifest by target.
        key = resolve_target("auto")
    rows = list_available_assets(key)
    # X5 has a fixed default ID. Each S target publishes a single HBM.
    selected_id = ASSET_ID if key == "x5" and asset_id is None else asset_id
    matches = [row for row in rows if selected_id is None or row.reference == selected_id]
    if len(matches) != 1:
        raise BindingError(f"Select one published {key} LPRNet asset with --asset-id.")
    asset = matches[0]
    if model_path is not None and asset_id is None:
        raise BindingError(f"An external model path requires --asset-id {asset.reference}.")
    return ModelSelection(
        target=key,
        asset=asset,
        model_path=Path(model_path).expanduser() if model_path else SAMPLE_DIR / "model" / asset.filename,
        explicit_model_path=model_path is not None,
    )
