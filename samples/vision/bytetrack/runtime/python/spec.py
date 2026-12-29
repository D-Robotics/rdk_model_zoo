# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""ByteTrack detector publications and paths for X5 and S-series boards."""

from dataclasses import dataclass
import json
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]
S_TARGETS = ("s100", "s100p", "s600")
X5_VARIANTS = (
    "n-v7.0",
    "s-v2.0",
    "m-v2.0",
    "l-v2.0",
    "x-v2.0",
    "s-v7.0",
    "m-v7.0",
    "l-v7.0",
    "x-v7.0",
)
_X5_NATIVE = {
    "s-v2.0-native-20261102": "yolov5s_tag_v2.0_native_640x640_bayese_nv12_20261102.bin",
    "n-v7.0-native-20261102": "yolov5n_tag_v7.0_native_640x640_bayese_nv12_20261102.bin",
}


def _x5_filename(variant):
    size, tag = variant.split("-v")
    return f"yolov5{size}_tag_v{tag}_detect_640x640_bayese_nv12.bin"


# X5 uses the YOLOv5 publisher but stores files under ByteTrack's model directory.
_X5_FILES = {variant: _x5_filename(variant) for variant in X5_VARIANTS}
_S_FILES = {target: {"x-672": f"{target}/yolov5x_672x672_nv12.hbm"} for target in S_TARGETS}
_PROFILE_SHA = {}
_registry = SAMPLE_DIR / "model/converted_assets.json"
if _registry.exists():
    # Only explicitly registered S profiles use the rebuilt raw-F32 heads.
    _catalog = json.loads(_registry.read_text())
    if _catalog.get("sample") != "bytetrack":
        raise ValueError("Invalid converted ByteTrack registry.")
    for _variant, _targets in _catalog["profiles"].items():
        for _target, _entry in _targets.items():
            _S_FILES[_target][_variant] = _entry["filename"]
            _PROFILE_SHA[_entry["filename"]] = _entry["sha256"]
BYTETRACK_CONVERTED_VARIANTS = tuple(
    dict.fromkeys(variant for files in _S_FILES.values() for variant in files if variant != "x-672")
)


@dataclass(frozen=True)
class ModelSelection:
    """Exact publication, target, local path and variant for one detector."""

    asset: Asset
    target: str
    model_path: Path
    variant: str
    consumer: str


def _checked_assets(group, consumer, required, optional, suffix):
    rows = list_assets(group, consumer)
    if group == "x5":
        # The X5 catalog also publishes segmentation models with different heads.
        segments = {f"x5/yolov5{size}-seg.bin" for size in "nsmlx"}
        rows = [asset for asset in rows if asset.filename not in segments]
    actual = {asset.filename for asset in rows}
    if not required <= actual <= required | optional or any(
        asset.format != suffix for asset in rows
    ):
        raise ValueError(f"{consumer} publication changed; review its finite contracts.")
    return rows


def list_available_assets(target=None):
    """List published detectors in manifest order without touching the board."""
    assets = []
    if target in (None, "auto", "x5"):
        assets.extend(
            _checked_assets(
                "x5", "yolov5", set(_X5_FILES.values()), set(_X5_NATIVE.values()), "bin"
            )
        )
    if target in (None, "auto", *S_TARGETS):
        required = {files["x-672"] for files in _S_FILES.values()}
        for asset in _checked_assets("s", "bytetrack", required, set(_PROFILE_SHA), "hbm"):
            if asset.filename in _PROFILE_SHA and asset.sha256 != _PROFILE_SHA[asset.filename]:
                raise ValueError("ByteTrack manifest differs from its converted identity.")
            if target in (None, "auto") or asset.filename.startswith(target + "/"):
                assets.append(asset)
    return tuple(assets)


def resolve_selection(
    target="auto", *, variant=None, asset_id=None, model_path=None, soc_name=None, board_type=None
):
    """Match a detector to the board and require its exact ID for external paths."""
    target = resolve_target(target, soc_name=soc_name, board_type=board_type)
    consumer = "yolov5" if target == "x5" else "bytetrack"
    files = {**_X5_FILES, **_X5_NATIVE} if target == "x5" else _S_FILES[target]
    assets = list_available_assets(target)
    if model_path is not None and asset_id is None:
        raise ValueError("External model-path requires an exact asset-id.")
    if asset_id is not None:
        matches = [asset for asset in assets if asset.reference == asset_id]
        if len(matches) != 1:
            raise ValueError(f"Unknown or mismatched {consumer} asset-id: {asset_id}.")
        asset = matches[0]
        inferred = next(key for key, filename in files.items() if filename == asset.filename)
        if variant is not None and variant != inferred:
            raise ValueError("variant and asset-id mismatch.")
        variant = inferred
    else:
        variant = variant or ("n-v7.0" if target == "x5" else "x-672")
        if variant not in files:
            raise ValueError(f"Unsupported {target} variant: {variant}.")
        matches = [asset for asset in assets if asset.filename == files[variant]]
        if len(matches) != 1:
            raise ValueError(f"No published {target} artifact for variant {variant}.")
        asset = matches[0]
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / asset.filename
    )
    return ModelSelection(asset, target, path, variant, consumer)
