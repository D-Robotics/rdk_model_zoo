# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Manifest selection and static model contracts for FCOS, usable without the board SDK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import list_assets

ROOT = Path(__file__).resolve().parents[5]
SAMPLE = "fcos"
SAMPLE_DIR = ROOT / "samples" / "vision" / SAMPLE
SUPPORTED_TARGETS = ("x5",)
STRIDES = (8, 16, 32, 64, 128)
CLASSES = 80

_VARIANT_FILES = {
    "fcos_efficientnetb0_detect_512x512_bayese_nv12.bin": "efficientnetb0",
    "fcos_efficientnetb2_detect_768x768_bayese_nv12.bin": "efficientnetb2",
    "fcos_efficientnetb3_detect_896x896_bayese_nv12.bin": "efficientnetb3",
}

_VARIANT_SIZES = {"efficientnetb0": 512, "efficientnetb2": 768, "efficientnetb3": 896}


class BindingError(ValueError):
    """A requested selection or runtime metadata violates the FCOS contract."""


@dataclass(frozen=True)
class AssetRecord:
    """One exact manifest-backed FCOS artifact."""

    target: str
    sample_id: str
    variant: str
    filename: str
    model_format: str
    url: str | None
    sha256: str | None

    @property
    def asset_id(self) -> str:
        """Return the exact qualified manifest identity."""
        return f"x5:{self.sample_id}:{self.filename}"

    @property
    def reference(self) -> str:
        """Alias for callers shared with other model samples."""
        return self.asset_id


@dataclass(frozen=True)
class FCOSContract:
    """Static geometry and output semantics for one published variant.

    FCOS follows the fixed source's ``dequantize_outputs`` behavior: a SCALE
    descriptor is applied to every observed dtype, including F32.  The runtime
    metadata must therefore carry a complete descriptor even for a float
    output; the binding never guesses a raw-float path from dtype alone.
    """

    variant: str
    input_height: int
    input_width: int
    classes_num: int = CLASSES
    strides: tuple[int, ...] = STRIDES
    resize_type: int = 0
    conf_thres: float = 0.5
    iou_thres: float = 0.6
    output_transform: str = "dequant"


@dataclass(frozen=True)
class ModelSelection:
    """Resolved artifact identity and its source-proven FCOS contract."""

    asset_id: str
    target: str
    variant: str
    model_path: Path
    contract: FCOSContract
    explicit_model_path: bool = False


def _records() -> tuple[AssetRecord, ...]:
    result = []
    # Only known filenames have a validated pairing of feature strides and input size.
    for asset in list_assets("x5", SAMPLE):
        try:
            variant = _VARIANT_FILES[asset.filename]
        except KeyError as exc:
            raise BindingError(f"Unexpected FCOS manifest asset: {asset.filename!r}.") from exc
        result.append(
            AssetRecord(
                "x5", SAMPLE, variant, asset.filename, asset.format, asset.url, asset.sha256
            )
        )
    if {record.variant for record in result} != set(_VARIANT_SIZES):
        raise BindingError("FCOS manifest does not publish the required three variants.")
    return tuple(result)


def list_available_assets(target: str | None = None) -> tuple[AssetRecord, ...]:
    """List exact FCOS asset references for X5; ``auto`` is host-listing only."""
    if target not in (None, "auto", "x5"):
        raise BindingError(f"FCOS is published for x5 only, not {target!r}.")
    return _records()


def resolve_selection(
    target: str = "x5",
    *,
    asset_id: str | None = None,
    variant: str | None = None,
    model_path: str | Path | None = None,
) -> ModelSelection:
    """Resolve one exact manifest row and reject unqualified external paths."""
    # Listing accepts auto, but execution requires explicit X5 selection.
    if target == "auto":
        raise BindingError("FCOS execution requires explicit --target x5.")
    if target != "x5":
        raise BindingError(f"Unsupported FCOS target {target!r}; only x5 is published.")
    records = _records()
    if asset_id is None:
        requested_variant = "efficientnetb0" if variant is None else variant
        matches = [record for record in records if record.variant == requested_variant]
        if len(matches) != 1:
            raise BindingError("Select one FCOS variant with --variant or --asset-id.")
    else:
        # Treat a simultaneous variant as an assertion about the requested asset.
        matches = [record for record in records if record.asset_id == asset_id]
        if variant is not None:
            matches = [record for record in matches if record.variant == variant]
        if len(matches) != 1:
            raise BindingError(f"Unknown or mismatched FCOS asset_id {asset_id!r}.")
    record = matches[0]
    if model_path is not None and asset_id is None:
        raise BindingError("--model-path requires the exact --asset-id reference.")
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / record.filename
    )
    size = _VARIANT_SIZES[record.variant]
    return ModelSelection(
        record.asset_id,
        target,
        record.variant,
        path,
        FCOSContract(record.variant, size, size),
        model_path is not None,
    )
