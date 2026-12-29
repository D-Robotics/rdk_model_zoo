# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Select YOLOE artifacts, preview configurations and render predictions.

Listing and dry-run use local metadata. Image decoding and drawing import
OpenCV only when the caller requests them.
"""

from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
import re
from numbers import Integral
from pathlib import Path
import sys

import numpy as np

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target
from samples.vision.yoloe.model.vocabulary import LABELS_SHA256

SAMPLE_DIR = Path(__file__).resolve().parents[2]


DEFAULTS = {"x5": "11s", "s100": "11s", "s100p": "26n"}
CONVERTED_X5 = {
    "yoloe_11s_seg_pf_bayese_640x640_nv12_float_20261102.bin": (
        "11s-native-20261102",
        "352e8b8e4b445a8223c2a76a7fdad5594b3317a6ea04e47cd70bdc2066fdc7df",
    ),
}
CONVERTED_S = {'nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1.hbm': ('26n-native-cal32-20261103-o1', '00340e52995a559be99fce15909babc7cad09e66785f8a596ab71f67bdeb61c4')}
_converted_path = SAMPLE_DIR / 'model/converted_assets.json'
if _converted_path.exists():
    _converted = json.loads(_converted_path.read_text())
    if _converted.get('sample') != 'yoloe':
        raise ValueError('Invalid converted YOLOE registry.')
    for _variant, _targets in _converted['profiles'].items():
        for _entry in _targets.values():
            CONVERTED_S[_entry['filename']] = (_variant,_entry['sha256'])


@dataclass(frozen=True)
class Selection:
    """Concrete target and pinned local or published PF asset."""
    target: str
    variant: str
    asset: Asset | None
    model_path: Path
    local_float_sha256: str | None = None

    @property
    def packed_nv12(self):
        """Select the packed input ABI after resolving the platform."""
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform

        return resolve_platform(resolve_target(self.target)).is_packed_input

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
        return self.asset is not None and not self.published_int16 and (self.packed_nv12 or self.asset.filename in CONVERTED_S)


def list_models(target=None):
    """Return (target, variant, publication) rows, including unavailable float routes."""
    if target not in (None, "auto", "x5", "s100", "s100p", "s600"):
        raise ValueError(f"Unknown target {target!r}.")
    rows = []
    for group, sample in [("x5", "yoloe"), ("s", "yoloe11_seg"), ("s", "yoloe26_seg")]:
        for asset in list_assets(group, sample):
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
                    "nash-e":"s100", "nash-m":"s100p", "nash-p":"s600"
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
            variant, march, ext = match.groups()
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
    path = (
        Path(model_path).expanduser()
        if model_path is not None
        else SAMPLE_DIR / "model" / concrete / asset.filename
    )
    return Selection(concrete, variant, asset, path, local_float_sha256)


def build_parser():
    """Build a host-safe CLI for inference and manifest inspection."""
    p = argparse.ArgumentParser(
        description="YOLOE-v8/11/26 prompt-free segmentation with native float or SCALE-quantized outputs."
    )
    p.add_argument(
        "--target", type=str, help="Board target or auto-detection.", choices=("auto", "x5", "s100", "s100p", "s600"), default="auto"
    )
    p.add_argument(
        "--variant", type=str,
        default=None,
        help="v8s/m/l, 11s/m/l, 26n/s/m/l/x, X5 11s-native-20261102 or X5 11/v8 with -int16 suffix; defaults unchanged.",
    )
    p.add_argument(
        "--asset-id", type=str, default=None, help="Exact original publication identity."
    )
    p.add_argument("--model-path", type=str, default=None, help="Local model file.")
    p.add_argument(
        "--local-float-sha256", type=str,
        default=None,
        help="SHA-256 of your separately converted floating-output model; requires --model-path.",
    )
    p.add_argument("--test-img", type=str, help="Input image.", default=str(SAMPLE_DIR / "test_data/office_desk.jpg"))
    p.add_argument("--label-file", type=str, help="Ordered PF vocabulary.", default=str(SAMPLE_DIR / "test_data/classes.names"))
    p.add_argument("--no-save", action="store_true", default=False,
                   help="Run inference without writing the annotated image.")
    p.add_argument("--img-save-path", type=str, help="Annotated image destination.", default=str(SAMPLE_DIR / "test_data/result.jpg"))
    p.add_argument("--score-thres", type=float, default=0.25, help="Minimum confidence.")
    p.add_argument(
        "--nms-thres",
        type=float,
        default=None,
        help="YOLOE-11 default .7; forbidden for 26.",
    )
    p.add_argument("--resize-type", type=int, choices=(0, 1), default=1, help="0 stretch, 1 letterbox.")
    p.add_argument(
        "--no-morph",
        action="store_true",
        help="Disable source CLI default opening for S YOLOE-11 ROI masks.",
    )
    p.add_argument(
        "--no-contour", action="store_true", help="Disable mask contour outlines."
    )
    p.add_argument("--max-det", type=int, default=300, help="YOLOE-26 only, 1..8400.")
    p.add_argument(
        "--multi-label",
        action="store_true",
        help="YOLOE-26 only; permit multiple classes per anchor.",
    )
    p.add_argument("--priority", type=int, default=0, help="Scheduling priority 0..255.")
    p.add_argument("--bpu-cores", type=int, nargs="+", default=[0], help="BPU core IDs.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true", default=False, help="List catalog assets.")
    mode.add_argument("--dry-run", action="store_true", default=False, help="Inspect selection without inference.")
    return p


def run_list_models(target) -> int:
    """Print the manifest model matrix for ``target`` (model-free)."""

    print(
        json.dumps(
            [
                {
                    "target": t,
                    "variant": v,
                    "asset_id": a.reference,
                    "published_float": (t == "x5" and not v.endswith("-int16")) or a.filename in CONVERTED_S,
                    "published_int16": v.endswith("-int16"),
                }
                for t, v, a in list_models(target)
            ],
            indent=2,
        )
    )
    return 0


def run_dry_run(selection, config) -> int:
    """Print the resolved selection and config without loading a model."""

    print(
        json.dumps(
            {
                "target": selection.target,
                "variant": selection.variant,
                "source_asset_id": selection.source_asset_id,
                "model_path": str(selection.model_path),
                "published_float": selection.published_float,
                "published_int16": selection.published_int16,
                "local_float_sha256": selection.local_float_sha256,
                "runtime_metadata_verified": False,
                "config": asdict(config),
                "status": "metadata validation required",
            },
            indent=2,
        )
    )
    return 0


def validate_scheduling(args) -> None:
    """Reject scheduling values the run would refuse, including during dry-run."""

    if (
        not 0 <= args.priority <= 255
        or not args.bpu_cores
        or any(c < 0 for c in args.bpu_cores)
    ):
        raise ValueError("Invalid scheduling priority/core list.")


def print_result_report(result, selection, args) -> None:
    """Print the JSON detection summary for one finished prediction."""

    print(
        json.dumps(
            {
                "target": selection.target,
                "variant": selection.variant,
                "count": len(result.scores),
                "class_ids": result.class_ids.tolist(),
                "scores": result.scores.tolist(),
                "mask_layout": result.mask_layout,
                "image_saved": str(Path(args.img_save_path).expanduser()) if not args.no_save else None,
            },
            indent=2,
        )
    )


@dataclass(frozen=True)
class Config:
    """Decode and resize policy for one PF model."""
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


def load_inputs(image_path, label_path):
    import cv2

    image = cv2.imread(str(Path(image_path).expanduser()), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    # Channel indices depend on the exact label order, even when the count is unchanged.
    raw = Path(label_path).expanduser().read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABELS_SHA256:
        raise ValueError(
            "Vocabulary checksum mismatch; the PF model requires its fixed ordered 4585 classes."
        )
    labels = raw.decode("utf-8").splitlines()
    if len(labels) != 4585:
        raise ValueError("Expected 4585 vocabulary entries.")
    return image, labels


def draw_result(image, result, labels, *, contours=True):
    import cv2
    import numpy as np

    canvas = image.copy()
    for box, score, cls, mask in zip(
        result.boxes, result.scores, result.class_ids, result.masks
    ):
        cls = int(cls)
        if not 0 <= cls < len(labels):
            raise ValueError("Class ID is outside the fixed vocabulary.")
        x1, y1, x2, y2 = box.astype(int)
        color = np.array(
            [(37 * cls + 50) % 256, (67 * cls + 80) % 256, (97 * cls + 110) % 256],
            dtype=np.uint8,
        )
        # Draw ROI contours in crop coordinates and full masks in source-image coordinates.
        view = canvas if result.mask_layout == "full" else canvas[y1:y2, x1:x2]
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != view.shape[:2]:
            raise ValueError("Mask geometry differs from its declared layout.")
        view[selected] = (view[selected].astype(np.float32) * 0.6 + color * 0.4).astype(
            np.uint8
        )
        if contours and selected.size:
            curves, _ = cv2.findContours(
                selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(view, curves, -1, tuple(int(v) for v in color), 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), tuple(int(v) for v in color), 2)
        cv2.putText(
            canvas,
            f"{labels[cls]} {float(score):.3f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            tuple(int(v) for v in color),
            1,
        )
    return canvas


def save_result(path, image, result, labels, *, contours=True):
    import cv2

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(destination), draw_result(image, result, labels, contours=contours)
    ):
        raise OSError(f"Cannot save result: {destination}")
