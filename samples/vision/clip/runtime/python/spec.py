# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""CLIP manifest-backed encoder-pair selection without runtime loading.

``ModelSelection``, ``converted_pairs``, ``list_available_assets``, and
``resolve_selection`` live here so both ``matching.py`` and ``cli.py`` share
one specification boundary while keeping dependencies strictly one-way
(``cli.py`` -> ``matching.py`` -> ``spec.py``).
"""
from dataclasses import dataclass
import json
from pathlib import Path

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelSelection:
    """One published X5 or converted S encoder pair and its local paths.

    Attributes:
        target: Concrete execution target (``x5`` or converted S target).
        image_asset: Manifest asset of the BPU image encoder.
        text_asset: Manifest asset of the CPU ONNX text encoder.
        image_model_path: Local compiled image-encoder path.
        text_model_path: Local ONNX text-encoder path.
        variant: Named published or converted encoder-pair variant.
    """

    target: str
    image_asset: Asset
    text_asset: Asset
    image_model_path: Path
    text_model_path: Path
    variant: str = 'published'


def converted_pairs():
    """Read exact converted pairs; target identity alone never creates a pair."""
    path = SAMPLE_DIR / 'model/converted_pairs.json'
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if data.get('sample') != 'clip' or not isinstance(data.get('variants'), dict):
        raise ValueError('Invalid converted CLIP pair registry.')
    return data['variants']


def list_available_assets(target=None, variant=None):
    """List complete manifest-backed image/text pairs without runtime loading.

    Args:
        target: Concrete target filter; S targets require a converted pair.
        variant: Optional named variant filter.

    Returns:
        tuple[Asset, ...]: Published assets in manifest order.

    Raises:
        ValueError: The target or variant is unknown or the publication changed.
    """
    if target not in (None, 'auto', 'x5', 's100', 's100p', 's600'):
        raise ValueError(f'Unknown target: {target}')
    # Historical X5 pair stays the default; converted S pairs opt in by variant.
    pairs = {'published': {'x5': {
        'image': {'filename': 'img_encoder.bin'},
        'text': {'filename': 'text_encoder.onnx'},
    }}, **converted_pairs()}
    if variant is not None and variant not in pairs:
        raise ValueError(f'Unknown CLIP variant: {variant!r}')
    result = []
    for name, targets in pairs.items():
        if variant is not None and name != variant:
            continue
        for concrete, pair in targets.items():
            if target not in (None, 'auto', concrete):
                continue
            if concrete not in ('x5', 's100', 's100p', 's600') or set(pair) != {'image', 'text'}:
                raise ValueError('Incomplete converted CLIP pair.')
            rows = list_assets('x5' if concrete == 'x5' else 's', 'clip')
            for role in ('image', 'text'):
                expected = pair[role]
                fmt = ('bin' if concrete == 'x5' else 'hbm') if role == 'image' else 'onnx'
                matches = [a for a in rows if a.filename == expected['filename'] and a.format == fmt]
                if len(matches) != 1:
                    raise ValueError(f'No unique CLIP {name}/{concrete}/{role} asset.')
                # Converted pairs bind exact frozen hashes before runtime loading.
                if name != 'published' and (not expected.get('sha256') or matches[0].sha256 != expected['sha256']):
                    raise ValueError('CLIP manifest differs from its frozen pair identity.')
                result.append(matches[0])
    return tuple(result)


def resolve_selection(target='auto', *, image_asset_id=None, text_asset_id=None,
                      image_model_path=None, text_model_path=None, variant='published'):
    """Select both encoders; external paths require the corresponding exact ID.

    Args:
        target: ``auto`` resolves the executing board; x5 is the published default.
        image_asset_id: Optional exact image-encoder manifest reference.
        text_asset_id: Optional exact text-encoder manifest reference.
        image_model_path: Optional explicit local image-encoder path.
        text_model_path: Optional explicit local text-encoder path.
        variant: Named variant; defaults to ``published``.

    Returns:
        ModelSelection: Concrete target and the exact asset pair with paths.

    Raises:
        ValueError: The target or asset/path combination is invalid.
    """
    target = resolve_target(target)
    variant = variant or 'published'
    assets = list_available_assets(target, variant)
    if len(assets) != 2:
        raise ValueError(f'No complete CLIP encoder pair for {target}/{variant}.')
    selected = []
    paths = []
    # External model paths must declare their matching manifest asset reference.
    for asset, asset_id, path in (
        (assets[0], image_asset_id, image_model_path),
        (assets[1], text_asset_id, text_model_path),
    ):
        filename = asset.filename
        if path is not None and asset_id is None:
            raise ValueError(f'External {filename} path requires its exact asset-id.')
        if asset_id is not None and asset_id != asset.reference:
            raise ValueError(f'Expected exact asset-id {asset.reference}, got {asset_id!r}.')
        selected.append(asset)
        paths.append(Path(path).expanduser() if path is not None else SAMPLE_DIR / 'model' / filename)
    return ModelSelection(target, *selected, *paths, variant)


__all__ = ['ModelSelection', 'SAMPLE_DIR', 'converted_pairs',
           'list_available_assets', 'resolve_selection']
