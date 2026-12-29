# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Resolve YOLOE catalog entries and validate shared model options without an SDK."""

from dataclasses import dataclass
import json
import re
from numbers import Integral
from pathlib import Path

import numpy as np

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target

SAMPLE_DIR = Path(__file__).resolve().parents[2]


DEFAULTS = {"x5": "11s", "s100": "11s", "s100p": "26n"}
CONVERTED_X5 = {
    "yoloe_11s_seg_pf_bayese_640x640_nv12_float_20261102.bin": (
        "11s-native-20261102",
        "352e8b8e4b445a8223c2a76a7fdad5594b3317a6ea04e47cd70bdc2066fdc7df",
    ),
}
CONVERTED_S = {
    "nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1.hbm": (
        "26n-native-cal32-20261103-o1",
        "00340e52995a559be99fce15909babc7cad09e66785f8a596ab71f67bdeb61c4",
    ),
}
# S-series conversions use the march subdirectory as part of the artifact identity.
_converted_path = SAMPLE_DIR / 'model/converted_assets.json'
if _converted_path.exists():
    _converted = json.loads(_converted_path.read_text())
    if _converted.get('sample') != 'yoloe':
        raise ValueError('Invalid converted YOLOE registry.')
    for _variant, _targets in _converted['profiles'].items():
        for _entry in _targets.values():
            CONVERTED_S[_entry['filename']] = (_variant, _entry["sha256"])


@dataclass(frozen=True)
class Selection:
    """Identify one PF deployment.

    Attributes:
        target: Concrete board name after hardware or explicit selection.
        variant: Backbone size and optional conversion profile.
        asset: Catalog identity, absent for unpublished local combinations.
        model_path: File to load after digest validation.
        local_float_sha256: Expected digest of a private conversion, if supplied.
    """

    target: str
    variant: str
    asset: Asset | None
    model_path: Path
    local_float_sha256: str | None = None

    @property
    def packed_nv12(self):
        """Select the packed input ABI after resolving the platform."""
        return resolve_target(self.target) == "x5"

    @property
    def local_float(self):
        return self.local_float_sha256 is not None

    @property
    def source_asset_id(self):
        return self.asset.reference if self.asset is not None else None

    @property
    def published_int16(self):
        return (self.packed_nv12 and self.asset is not None and not self.local_float
                and self.asset.filename.endswith("_cls_int16.bin"))

    @property
    def published_float(self):
        return (
            self.asset is not None
            and not self.published_int16
            and (self.packed_nv12 or self.asset.filename in CONVERTED_S)
        )


def list_models(target=None):
    """Return (target, variant, publication) rows, including unavailable float routes."""
    if target not in (None, "auto", "x5", "s100", "s100p", "s600"):
        raise ValueError(f"Unknown target {target!r}.")
    rows = []
    for group, sample in [("x5", "yoloe"), ("s", "yoloe11_seg"), ("s", "yoloe26_seg")]:
        for asset in list_assets(group, sample):
            # X5 mixed models keep a distinct variant so float and INT16 cannot be swapped.
            mixed = re.fullmatch(
                r"yoloe_((?:11|v8)[sml])_seg_pf_bayese_640x640_nv12_cls_int16\.bin",
                asset.filename,
            )
            if group == "x5" and mixed:
                if asset.format != "bin" or not re.fullmatch("[0-9a-f]{64}", asset.sha256 or ""):
                    raise ValueError(f"Invalid mixed X5 asset: {asset.reference}")
                if target in (None, "auto", "x5"):
                    rows.append(("x5", mixed[1] + "-int16", asset))
                continue
            # Check dated builds before matching the original release filename pattern.
            converted = (CONVERTED_X5 if group == "x5" else CONVERTED_S).get(asset.filename)
            if converted is not None:
                variant, digest = converted
                if asset.sha256 != digest or asset.format != ("bin" if group == "x5" else "hbm"):
                    raise ValueError(f"Converted YOLOE identity mismatch: {asset.reference}.")
                concrete = "x5" if group == "x5" else {
                    "nash-e": "s100", "nash-m": "s100p", "nash-p": "s600"
                }[asset.filename.split('/')[0]]
                if target in (None, "auto", concrete):
                    rows.append((concrete, variant, asset))
                continue
            match = re.fullmatch(
                r"(?:nash-[em]/)?yoloe_(11[sml]|26[nslmx])_seg_pf_(bayese|nashe|nashm)_640x640_nv12\.(bin|hbm)",
                asset.filename,
            )
            if match is None:
                raise ValueError(
                    f"Unexpected YOLOE publication: {asset.reference}; review its protocol."
                )
            variant, march, _ = match.groups()
            concrete = {"bayese": "x5", "nashe": "s100", "nashm": "s100p"}[march]
            if target in (None, "auto", concrete):
                rows.append((concrete, variant, asset))
    return tuple(rows)


def resolve_selection(
    target="auto",
    *,
    variant=None,
    asset_id=None,
    model_path=None,
    local_float_sha256=None,
):
    """No implicit downloads or local-file trust; a custom float file needs its digest."""
    concrete = resolve_target(target)
    explicit_variant = variant
    rows = list_models(concrete)
    # An exact asset ID can select a nondefault variant without an explicit variant.
    if asset_id is not None:
        rows = tuple(row for row in rows if row[2].reference == asset_id)
    else:
        variant = variant or DEFAULTS.get(concrete)
    if variant is not None:
        rows = tuple(row for row in rows if row[1] == variant)
    if (not rows and asset_id is None and explicit_variant in
            ("v8s", "v8m", "v8l", "11s", "11m", "11l", "26n", "26s", "26m", "26l", "26x")
            and concrete in ("x5", "s100", "s100p", "s600")
            and model_path is not None and local_float_sha256 is not None):
        # No publication is implied by a private conversion.
        rows = ((concrete, explicit_variant, None),)
    if len(rows) != 1:
        raise ValueError(
            f"No unique YOLOE asset for target={concrete}, variant={variant}, asset_id={asset_id}."
        )
    _, variant, asset = rows[0]
    if local_float_sha256 is not None and variant and variant.endswith("-int16"):
        raise ValueError("Use the base variant for local conversions.")
    if local_float_sha256 is not None:
        if (
            model_path is None
            or re.fullmatch("[0-9a-fA-F]{64}", local_float_sha256) is None
        ):
            raise ValueError(
                "A local float model requires --model-path and a 64-digit --local-float-sha256."
            )
        local_float_sha256 = local_float_sha256.lower()
    elif model_path is not None and asset_id is None:
        raise ValueError(
            "--model-path requires the exact --asset-id or --local-float-sha256."
        )
    # Preserve march subdirectories when resolving published model paths.
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / concrete / asset.filename
    )
    return Selection(concrete, variant, asset, path, local_float_sha256)


@dataclass(frozen=True)
class Config:
    """Decode and resize policy for one PF model.

    Attributes:
        score_thres: Minimum detection probability.
        nms_thres: DFL suppression IoU, defaulting to 0.7.
        resize_type: Zero for stretch or one for letterbox.
        do_morph: Apply a 5x5 opening to S-series DFL masks.
        max_det: PF26 detection limit after ranking.
        single_label: Keep only the highest-scoring class per PF26 anchor.
    """

    score_thres: float = 0.25
    nms_thres: float | None = None
    resize_type: int = 1
    do_morph: bool = False
    max_det: int = 300
    single_label: bool = True


def validate_config(selection, cfg):
    """Reject incompatible family and geometry options before inference."""
    if not np.isfinite(cfg.score_thres) or not 0 < cfg.score_thres < 1:
        raise ValueError("score_thres must be finite and strictly between 0 and 1.")
    if cfg.resize_type not in (0, 1) or not isinstance(cfg.do_morph, bool):
        raise ValueError("resize_type must be 0/1 and do_morph must be boolean.")
    if (
        isinstance(cfg.max_det, bool)
        or not isinstance(cfg.max_det, Integral)
        or not 1 <= cfg.max_det <= 8400
        or not isinstance(cfg.single_label, bool)
    ):
        raise ValueError(
            "max_det must be an integer in 1..8400; single_label must be boolean."
        )
    # PF26 ranks direct boxes by score, so NMS and S11 mask opening do not apply.
    if selection.variant.startswith("26"):
        if cfg.nms_thres is not None or cfg.resize_type != 1 or cfg.do_morph:
            raise ValueError(
                "YOLOE-26 uses fixed round/114 letterbox, no NMS and no morphology."
            )
    else:
        if cfg.max_det != 300 or not cfg.single_label:
            raise ValueError("max_det and multi-label apply only to YOLOE-26.")
        if cfg.nms_thres is not None and (
            not np.isfinite(cfg.nms_thres) or not 0 <= cfg.nms_thres <= 1
        ):
            raise ValueError("nms_thres must be finite in [0,1].")
        if selection.packed_nv12 and cfg.do_morph:
            raise ValueError("Morphology applies only to S YOLOE-11 ROI masks.")
