# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve YOLOv5 detection and segmentation assets without loading an SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target


# Published YOLOv5/ByteTrack detector identities and selection.
# Decoder anchor/stride constants also serve as the parser defaults.
STRIDES = (8, 16, 32)
ANCHORS = (10, 13, 16, 30, 33, 23, 30, 61, 62, 45, 59, 119, 116, 90, 156, 198, 373, 326)


SAMPLE_DIR = Path(__file__).resolve().parents[2]


SEGMENT_VARIANTS = tuple(f"{size}-v7.0" for size in "nsmlx")
SEGMENT_TARGETS = ("x5", "s100", "s100p", "s600")
SEGMENT_FILENAMES = {
    (target, f"{size}-v7.0"): f"{target}/yolov5{size}-seg.{'bin' if target == 'x5' else 'hbm'}"
    for target in SEGMENT_TARGETS
    for size in "nsmlx"
}
_ALL_SEGMENT_FILENAMES = frozenset(SEGMENT_FILENAMES.values())

X5_VARIANTS = (
    'n-v7.0',
    's-v2.0',
    'm-v2.0',
    'l-v2.0',
    'x-v2.0',
    's-v7.0',
    'm-v7.0',
    'l-v7.0',
    'x-v7.0',
)
CONVERTED_VARIANTS = ('s-v2.0-native-20261102', 'n-v7.0-native-20261102')
_HISTORICAL_CONVERTED_VARIANTS = CONVERTED_VARIANTS
CONVERTED_PROFILE_FILES = {}
_CONVERTED_PROFILE_SHA = {}
_converted_path = SAMPLE_DIR / 'model/converted_assets.json'
if _converted_path.exists():
    _converted = json.loads(_converted_path.read_text())
    if _converted.get('sample') != 'yolov5':
        raise ValueError('Invalid converted YOLOv5 registry.')
    for _variant, _targets in _converted['profiles'].items():
        for _target, _entry in _targets.items():
            CONVERTED_PROFILE_FILES[(_target, _variant)] = _entry['filename']
            _CONVERTED_PROFILE_SHA[_entry['filename']] = _entry['sha256']
    CONVERTED_VARIANTS += tuple(_converted['profiles'])


# ByteTrack publishes its own detector assets under a separate sample ID.
BYTETRACK_PROFILE_FILES = {}
_BYTETRACK_PROFILE_SHA = {}
_bytetrack_path = SAMPLE_DIR.parent / 'bytetrack/model/converted_assets.json'
if _bytetrack_path.exists():
    _bytetrack = json.loads(_bytetrack_path.read_text())
    if _bytetrack.get('sample') != 'bytetrack':
        raise ValueError('Invalid converted ByteTrack registry.')
    for _variant, _targets in _bytetrack['profiles'].items():
        for _target, _entry in _targets.items():
            BYTETRACK_PROFILE_FILES[(_target, _variant)] = _entry['filename']
            _BYTETRACK_PROFILE_SHA[_entry['filename']] = _entry['sha256']
BYTETRACK_CONVERTED_VARIANTS = tuple(dict.fromkeys(v for t, v in BYTETRACK_PROFILE_FILES))


def converted_filename(target, variant, *, consumer="yolov5"):
    """Return the distinct filename for a reviewed native raw-F32 profile."""
    if consumer == 'bytetrack':
        try:
            return BYTETRACK_PROFILE_FILES[(target, variant)]
        except KeyError as error:
            raise ValueError('Unsupported converted ByteTrack target/variant.') from error
    if (target, variant) in CONVERTED_PROFILE_FILES:
        return CONVERTED_PROFILE_FILES[(target, variant)]
    if variant not in _HISTORICAL_CONVERTED_VARIANTS or target not in ('x5', 's100', 's600'):
        raise ValueError('Unsupported converted YOLOv5 target/variant.')
    size, tag = variant.split('-v', 1)
    tag = tag.split('-native-', 1)[0]
    march = {'x5': 'bayese', 's100': 'nashe', 's600': 'nashp'}[target]
    stem = f'yolov5{size}_tag_v{tag}_native_640x640_{march}_nv12_20261102'
    return stem + '.bin' if target == 'x5' else f'{target}/{stem}.hbm'


def _converted_candidates(target, consumer='yolov5'):
    if consumer == 'bytetrack':
        return [(v, f) for (t, v), f in BYTETRACK_PROFILE_FILES.items() if t == target]
    rows = [
        (v, converted_filename(target, v))
        for v in _HISTORICAL_CONVERTED_VARIANTS
        if target in ('x5', 's100', 's600')
    ]
    return rows + [(v, f) for (t, v), f in CONVERTED_PROFILE_FILES.items() if t == target]


def _x5_filename(variant):
    size, tag = variant.split('-v')
    return f'yolov5{size}_tag_v{tag}_detect_640x640_bayese_nv12.bin'


@dataclass(frozen=True)
class ModelSelection:
    """Bind a detector variant to one manifest entry, board and local file."""

    asset: Asset
    target: str
    model_path: Path
    variant: str
    consumer: str = 'yolov5'


def list_available_assets(target=None, *, consumer='yolov5'):
    """List finite source-published assets; does not inspect hardware or fetch data."""
    if consumer not in ('yolov5', 'bytetrack'):
        raise ValueError('Unknown detector consumer.')
    if target not in (None, 'auto', 'x5', 's100', 's100p', 's600'):
        raise ValueError('Unknown target.')
    groups = ('x5', 's') if consumer == 'yolov5' else ('s',)
    assets = []
    expected_sha = _CONVERTED_PROFILE_SHA if consumer == 'yolov5' else _BYTETRACK_PROFILE_SHA
    for group in groups:
        rows = [
            a
            for a in list_assets(group, consumer)
            if not (consumer == 'yolov5' and a.filename in _ALL_SEGMENT_FILENAMES)
        ]
        # Keep the original releases mandatory and match conversions by exact filename.
        expected = (
            {_x5_filename(v) for v in X5_VARIANTS}
            if group == 'x5'
            else {
                f'{t}/yolov5x_672x672_nv12.hbm'
                for t in (('s100', 's600') if consumer == 'yolov5' else ('s100', 's100p', 's600'))
            }
        )
        boards = ('x5',) if group == 'x5' else ('s100', 's100p', 's600')
        optional = {
            filename
            for board in boards
            for _, filename in _converted_candidates(board, consumer)
        }
        actual = {a.filename for a in rows}
        if not expected <= actual <= expected | optional or any(
            a.format != ('bin' if group == 'x5' else 'hbm') for a in rows
        ):
            raise ValueError(f'{consumer} publication changed; review its finite contracts.')
        for a in rows:
            if a.filename in expected_sha and a.sha256 != expected_sha[a.filename]:
                raise ValueError('YOLOv5 manifest differs from its converted identity.')
        assets.extend(
            a
            for a in rows
            if target in (None, 'auto')
            or (group == 'x5' and target == 'x5')
            or (group == 's' and a.filename.startswith(target + '/'))
        )
    return tuple(assets)


def resolve_selection(
    target='auto',
    *,
    variant=None,
    asset_id=None,
    model_path=None,
    consumer='yolov5',
    soc_name=None,
    board_type=None,
):
    """Resolve an exact target/variant. Custom paths require the matching asset ID."""
    target = resolve_target(target, soc_name=soc_name, board_type=board_type)
    assets = list_available_assets(target, consumer=consumer)
    if not assets:
        raise ValueError(f'No published {consumer} asset for {target}.')
    if model_path is not None and asset_id is None:
        raise ValueError('External model-path requires an exact asset-id.')
    if asset_id is not None:
        matches = [a for a in assets if a.reference == asset_id]
        if len(matches) != 1:
            raise ValueError(f'Unknown or mismatched {consumer} asset-id: {asset_id}.')
        asset = matches[0]
        inferred = next(
            (v for v, f in _converted_candidates(target, consumer) if f == asset.filename), None
        )
        if inferred is None:
            inferred = next((v for v in X5_VARIANTS if _x5_filename(v) == asset.filename), 'x-672')
        if variant is not None and variant != inferred:
            raise ValueError('variant and asset-id mismatch.')
        variant = inferred
    else:
        variant = variant or ('n-v7.0' if target == 'x5' else 'x-672')
        if (consumer == 'yolov5' and variant in CONVERTED_VARIANTS) or (
            consumer == 'bytetrack' and variant in BYTETRACK_CONVERTED_VARIANTS
        ):
            filename = converted_filename(target, variant, consumer=consumer)
        elif target == 'x5' and variant in X5_VARIANTS:
            filename = _x5_filename(variant)
        elif target != 'x5' and variant == 'x-672':
            filename = f'{target}/yolov5x_672x672_nv12.hbm'
        else:
            raise ValueError(f'Unsupported {target} variant: {variant}.')
        matches = [a for a in assets if a.filename == filename]
        if len(matches) != 1:
            raise ValueError(f'No published {target} artifact for variant {variant}.')
        asset = matches[0]
    root = SAMPLE_DIR if consumer == 'yolov5' else SAMPLE_DIR.parent / 'bytetrack'
    return ModelSelection(
        asset,
        target,
        Path(model_path).expanduser()
        if model_path is not None
        else root / 'model' / asset.filename,
        variant,
        consumer,
    )


@dataclass(frozen=True)
class SegmentationSelection:
    """Locate a v7 segmentation model for a concrete board and variant."""

    target: str
    variant: str
    model_path: Path


def resolve_segmentation(target, variant=None, model_path=None):
    """Resolve a published or custom 640-square YOLOv5 v7.0 segmentation artifact."""
    target = resolve_target(target)
    variant = variant or "n-v7.0"
    if variant not in SEGMENT_VARIANTS:
        raise ValueError(f"Unsupported segmentation variant: {variant}")
    path = SAMPLE_DIR / "model" / SEGMENT_FILENAMES[target, variant]
    if model_path is not None:
        path = Path(model_path).expanduser()
    return SegmentationSelection(target, variant, path)


def list_segmentation_assets(target=None):
    """List published YOLOv5 v7.0 segmentation assets from the active manifests."""
    if target not in (None, 'auto', *SEGMENT_TARGETS):
        raise ValueError('Unknown target.')
    groups = ('x5', 's') if target in (None, 'auto') else (('x5',) if target == 'x5' else ('s',))
    assets = []
    for group in groups:
        for asset in list_assets(group, 'yolov5'):
            if asset.filename not in _ALL_SEGMENT_FILENAMES:
                continue
            if target in (None, 'auto') or asset.filename.startswith(target + '/'):
                assets.append(asset)
    return tuple(assets)


def resolve_segmentation_asset(target='auto', *, variant=None, asset_id=None, model_path=None):
    """Resolve one published YOLOv5 v7.0 segmentation asset from the active manifest."""
    target = resolve_target(target)
    assets = list_segmentation_assets(target)
    if asset_id is not None:
        matches = [a for a in assets if a.reference == asset_id]
        if len(matches) != 1:
            raise ValueError(f'Unknown or mismatched yolov5 segmentation asset-id: {asset_id}.')
        asset = matches[0]
        inferred = next(
            v for (t, v), fn in SEGMENT_FILENAMES.items() if t == target and fn == asset.filename
        )
        if variant is not None and variant != inferred:
            raise ValueError('variant and asset-id mismatch.')
        variant = inferred
    else:
        variant = variant or 'n-v7.0'
        if (target, variant) not in SEGMENT_FILENAMES:
            raise ValueError(f'Unsupported segmentation variant: {variant}')
        filename = SEGMENT_FILENAMES[(target, variant)]
        matches = [a for a in assets if a.filename == filename]
        if len(matches) != 1:
            raise ValueError(f'No published {target} segmentation artifact for variant {variant}.')
        asset = matches[0]
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / 'model' / asset.filename
    )
    return ModelSelection(asset, target, path, variant, 'yolov5')


def segmentation_artifact_status(selection, model_path):
    """Only a default path with a published URL is downloadable."""
    if model_path is not None:
        return "manual"
    filename = SEGMENT_FILENAMES[(selection.target, selection.variant)]
    for asset in list_segmentation_assets(selection.target):
        if asset.filename == filename and asset.url:
            return "download"
    return "manual"
