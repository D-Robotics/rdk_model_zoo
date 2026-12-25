"""YOLOv5 command surface: options, listing, dry-run, and result rendering.

The entry point (``main.py``) parses arguments, constructs the runner and
task, and calls ``predict``; everything around selection and presentation
lives here — the published YOLOv5/ByteTrack asset identities and resolver,
the parser with the published defaults, the model-free ``--list-models`` and
``--dry-run`` modes, option validation, and the annotated-image drawing.
Nothing in this module loads the board SDK, NumPy, or OpenCV at import time.
The tensor contract, decode math and task stages live in ``detection.py``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dataclasses import dataclass

from utils.py_utils.assets import Asset, list_assets
from utils.py_utils.platforms import resolve_target




# ======================================================================
# Published YOLOv5/ByteTrack detector identities and selection.
# Decoder anchor/stride constants also serve as the parser defaults.
STRIDES = (8,16,32)
ANCHORS = (10,13,16,30,33,23,30,61,62,45,59,119,116,90,156,198,373,326)

# ======================================================================

SAMPLE_DIR = Path(__file__).resolve().parents[2]


SEGMENT_VARIANTS = tuple(f"{size}-v7.0" for size in "nsmlx")
SEGMENT_TARGETS = ("x5", "s100", "s100p", "s600")
SEGMENT_FILENAMES = {
    (target, f"{size}-v7.0"): f"{target}/yolov5{size}-seg.{'bin' if target == 'x5' else 'hbm'}"
    for target in SEGMENT_TARGETS
    for size in "nsmlx"
}
_ALL_SEGMENT_FILENAMES = frozenset(SEGMENT_FILENAMES.values())

X5_VARIANTS = ('n-v7.0','s-v2.0','m-v2.0','l-v2.0','x-v2.0','s-v7.0','m-v7.0','l-v7.0','x-v7.0')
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
            CONVERTED_PROFILE_FILES[(_target,_variant)] = _entry['filename']
            _CONVERTED_PROFILE_SHA[_entry['filename']] = _entry['sha256']
    CONVERTED_VARIANTS += tuple(_converted['profiles'])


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
    if (target,variant) in CONVERTED_PROFILE_FILES:
        return CONVERTED_PROFILE_FILES[(target,variant)]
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
    rows = [(v,converted_filename(target,v)) for v in _HISTORICAL_CONVERTED_VARIANTS
            if target in ('x5','s100','s600')]
    return rows + [(v,f) for (t,v),f in CONVERTED_PROFILE_FILES.items() if t == target]


def _x5_filename(variant):
    size,tag=variant.split('-v');return f'yolov5{size}_tag_v{tag}_detect_640x640_bayese_nv12.bin'


@dataclass(frozen=True)
class ModelSelection:
    asset: Asset
    target: str
    model_path: Path
    variant: str
    consumer: str = 'yolov5'


def list_available_assets(target=None, *, consumer='yolov5'):
    """List finite source-published assets; does not inspect hardware or fetch data."""
    if consumer not in ('yolov5','bytetrack'):raise ValueError('Unknown detector consumer.')
    if target not in (None,'auto','x5','s100','s100p','s600'):raise ValueError('Unknown target.')
    groups=('x5','s') if consumer=='yolov5' else ('s',)
    assets=[]
    for group in groups:
        rows = [
            a for a in list_assets(group, consumer)
            if not (consumer == 'yolov5' and a.filename in _ALL_SEGMENT_FILENAMES)
        ]
        expected=({_x5_filename(v) for v in X5_VARIANTS} if group=='x5' else
                  {f'{t}/yolov5x_672x672_nv12.hbm' for t in (('s100','s600') if consumer=='yolov5' else ('s100','s100p','s600'))})
        optional = ({f for t in (('x5',) if group == 'x5' else ('s100','s100p','s600'))
                     for v,f in _converted_candidates(t)} if consumer == 'yolov5' else
                    {f for t in ('s100', 's100p', 's600') for v, f in _converted_candidates(t, consumer)})
        actual = {a.filename for a in rows}
        if not expected <= actual <= expected | optional or any(a.format!=('bin' if group=='x5' else 'hbm') for a in rows):
            raise ValueError(f'{consumer} publication changed; review its finite contracts.')
        for a in rows:
            expected_sha = (_CONVERTED_PROFILE_SHA if consumer == 'yolov5' else _BYTETRACK_PROFILE_SHA)
            if a.filename in expected_sha and a.sha256 != expected_sha[a.filename]:
                raise ValueError('YOLOv5 manifest differs from its converted identity.')
        assets.extend(a for a in rows if target in (None,'auto') or (group=='x5' and target=='x5') or (group=='s' and a.filename.startswith(target+'/')))
    return tuple(assets)


def resolve_selection(target='auto', *, variant=None, asset_id=None, model_path=None, consumer='yolov5', soc_name=None, board_type=None):
    """Resolve an exact target/variant. Custom paths require the matching asset ID."""
    target=resolve_target(target,soc_name=soc_name,board_type=board_type)
    assets=list_available_assets(target,consumer=consumer)
    if not assets:raise ValueError(f'No published {consumer} asset for {target}.')
    if model_path is not None and asset_id is None:raise ValueError('External model-path requires an exact asset-id.')
    if asset_id is not None:
        matches=[a for a in assets if a.reference==asset_id]
        if len(matches)!=1:raise ValueError(f'Unknown or mismatched {consumer} asset-id: {asset_id}.')
        asset=matches[0]
        inferred=next((v for v,f in _converted_candidates(target,consumer) if f==asset.filename),None)
        if inferred is None:
            inferred=next((v for v in X5_VARIANTS if _x5_filename(v)==asset.filename),'x-672')
        if variant is not None and variant!=inferred:raise ValueError('variant and asset-id mismatch.')
        variant=inferred
    else:
        variant=variant or ('n-v7.0' if target=='x5' else 'x-672')
        if (consumer=='yolov5' and variant in CONVERTED_VARIANTS) or (consumer=='bytetrack' and variant in BYTETRACK_CONVERTED_VARIANTS):filename=converted_filename(target,variant,consumer=consumer)
        elif target=='x5' and variant in X5_VARIANTS:filename=_x5_filename(variant)
        elif target!='x5' and variant=='x-672':filename=f'{target}/yolov5x_672x672_nv12.hbm'
        else:raise ValueError(f'Unsupported {target} variant: {variant}.')
        matches=[a for a in assets if a.filename==filename]
        if len(matches)!=1:raise ValueError(f'No published {target} artifact for variant {variant}.')
        asset=matches[0]
    root=SAMPLE_DIR if consumer=='yolov5' else SAMPLE_DIR.parent/'bytetrack'
    return ModelSelection(asset,target,Path(model_path).expanduser() if model_path is not None else root/'model'/asset.filename,variant,consumer)


def build_parser() -> argparse.ArgumentParser:
    """Build the YOLOv5 command-line parser with its published defaults.

    Returns:
        argparse.ArgumentParser: Parser for target/variant selection, input,
        thresholds, resize policy, scheduling, and the model-free
        listing/dry-run modes.
    """
    parser = argparse.ArgumentParser(description="YOLOv5 customer CLI: explicit model preparation, inference and rendering.")
    parser.add_argument('--task', choices=('detect', 'segment', 'seg'), default='detect')
    parser.add_argument('--max-det', type=int, default=None, help='Segmentation maximum instances (effective default: 100).')
    parser.add_argument('--no-save', action='store_true', help='Skip writing the annotated image.')
    parser.add_argument('--target', choices=('auto', 'x5', 's100', 's100p', 's600'), default='auto')
    parser.add_argument('--variant', help='Detection: historical X5 n/s/m/l/x-v7.0 or s/m/l/x-v2.0; S x-672; converted native profiles. Segmentation: n/s/m/l/x-v7.0 (default n-v7.0).')
    parser.add_argument('--asset-id', help='Exact published detection asset reference; omit for segmentation.')
    parser.add_argument('--model-path', help='Prepared model path; segmentation accepts a custom local artifact.')
    parser.add_argument('--test-img', help='Default X5 bus.jpg; S kite.jpg from sample test_data.')
    parser.add_argument('--label-file', default=str(SAMPLE_DIR / 'test_data/coco_classes.names'))
    parser.add_argument('--img-save-path', default=str(SAMPLE_DIR / 'test_data/result_unified.jpg'))
    parser.add_argument('--score-thres', type=float, default=.25)
    parser.add_argument('--nms-thres', type=float, default=.45)
    parser.add_argument('--resize-type', type=int, choices=(0, 1), default=None, help='Detection: X5 stretch(0), S letterbox(1). Segmentation: letterbox(1) only.')
    parser.add_argument('--classes-num', type=int, choices=(80,), default=80, help='Published assets bind exactly 80 classes.')
    parser.add_argument('--anchors', type=lambda s: tuple(float(v) for v in s.split(',')), default=ANCHORS)
    parser.add_argument('--strides', type=lambda s: tuple(int(v) for v in s.split(',')), default=STRIDES, help='Published heads require 8,16,32.')
    parser.add_argument('--priority', type=int, default=0)
    parser.add_argument('--bpu-cores', nargs='+', type=int, default=[0])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--list-models', action='store_true')
    modes.add_argument('--dry-run', action='store_true')
    return parser


def list_models(target: str) -> int:
    """Print the published YOLOv5 asset references for ``target``.

    Args:
        target: Concrete target or ``auto`` to list every published target.

    Returns:
        int: 0 after printing, including for an empty result.
    """
    for asset in list_available_assets(target):
        print(asset.reference)
    return 0


def validate_options(args) -> None:
    """Reject option values the run would refuse, before any model work.

    Args:
        args: Parsed namespace from :func:`build_parser`.

    Raises:
        ValueError: A dry-run without an explicit target, thresholds outside
        [0,1], invalid scheduling values, or strides/anchors that do not
        match the published heads.
    """
    if args.task in ('segment', 'seg'):
        if args.asset_id is not None:
            raise ValueError('Segmentation uses --variant or --model-path; omit --asset-id.')
        if args.resize_type not in (None, 1):
            raise ValueError('Segmentation requires --resize-type 1 (letterbox).')
        if tuple(args.anchors) != ANCHORS:
            raise ValueError('Segmentation requires the fixed YOLOv5 v7.0 anchors.')
        if args.max_det is not None and args.max_det <= 0:
            raise ValueError('--max-det must be positive.')
    elif args.max_det is not None:
        raise ValueError('--max-det is supported for segmentation.')
    if args.dry_run and args.target == 'auto':
        raise ValueError('--dry-run requires an explicit --target.')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (args.score_thres, args.nms_thres)):
        raise ValueError('Thresholds must be finite in [0,1].')
    if not 0 <= args.priority <= 255 or any(v < 0 for v in args.bpu_cores):
        raise ValueError('Invalid scheduling priority/core index.')
    if tuple(args.strides) != STRIDES:
        raise ValueError('Published heads require strides 8,16,32.')
    if len(args.anchors) != 18 or any(not math.isfinite(v) or v <= 0 for v in args.anchors):
        raise ValueError('anchors require 18 finite positive numbers.')


def dry_run(selection, image_path: Path) -> int:
    """Print the resolved selection without downloading or loading the SDK.

    Args:
        selection: ModelSelection from the binding module.
        image_path: Image the run would use after default resolution.

    Returns:
        int: 0 after printing the plan.
    """
    print(json.dumps(dict(target=selection.target, variant=selection.variant,
                          asset_id=selection.asset.reference, model_path=str(selection.model_path),
                          test_img=str(image_path),
                          input_protocol='packed_nv12_640' if selection.target == 'x5' else ('split_nv12_640' if selection.variant in CONVERTED_VARIANTS else 'split_nv12_672'),
                          metadata_status='requires runtime metadata', board_status='not-run'), indent=2))
    return 0


def default_image_path(args, selection) -> Path:
    """Return the explicit or per-target default test image.

    Args:
        args: Parsed namespace from :func:`build_parser`.
        selection: Resolved model selection supplying the target.

    Returns:
        Path: Expanded explicit path, or bus.jpg (X5) / kite.jpg (S).
    """
    if args.test_img:
        return Path(args.test_img).expanduser()
    return SAMPLE_DIR / 'test_data' / ('bus.jpg' if selection.target == 'x5' else 'kite.jpg')


@dataclass(frozen=True)
class SegmentationSelection:
    target: str
    variant: str
    model_path: Path


def resolve_segmentation(target, variant=None, model_path=None):
    """Resolve a published or custom 640-square YOLOv5 v7.0 segmentation artifact."""
    target = resolve_target(target)
    variant = variant or "n-v7.0"
    if variant not in SEGMENT_VARIANTS:
        raise ValueError(f"Unsupported segmentation variant: {variant}")
    extension = ".bin" if target == "x5" else ".hbm"
    path = SAMPLE_DIR / "model" / target / f"yolov5{variant[0]}-seg{extension}"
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
        inferred = next(v for (t, v), fn in SEGMENT_FILENAMES.items() if t == target and fn == asset.filename)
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
    path = Path(model_path).expanduser() if model_path is not None else SAMPLE_DIR / 'model' / asset.filename
    return ModelSelection(asset, target, path, variant, 'yolov5')


def list_segmentation_models(target):
    """List the published YOLOv5 v7.0 segmentation model paths and URLs (without SDK)."""
    targets = SEGMENT_TARGETS if target == "auto" else (target,)
    by_filename = {a.filename: a for a in list_segmentation_assets(target)}
    for board in targets:
        for variant in SEGMENT_VARIANTS:
            selection = resolve_segmentation(board, variant)
            filename = SEGMENT_FILENAMES[(board, variant)]
            asset = by_filename.get(filename)
            if asset is not None and asset.url:
                print(f"{board} {variant} {selection.model_path} {asset.url} sha256={asset.sha256}")
            else:
                print(f"{board} {variant} {selection.model_path} manual")
    return 0


def segmentation_artifact_status(selection, model_path):
    """Only a default path with a published URL is downloadable."""
    if model_path is not None:
        return "manual"
    filename = SEGMENT_FILENAMES[(selection.target, selection.variant)]
    for asset in list_segmentation_assets(selection.target):
        if asset.filename == filename and asset.url:
            return "download"
    return "manual"


def dry_run_segmentation(selection, image_path, args):
    """Print the segmentation artifact plan without accessing files or hardware."""
    print(json.dumps(dict(task="segment", target=selection.target,
                          variant=selection.variant, model_path=str(selection.model_path),
                          test_img=str(image_path), input_size=640, resize_type=1,
                          score_threshold=args.score_thres, nms_threshold=args.nms_thres,
                          max_det=args.max_det or 100,
                          input_protocol="packed_nv12_640" if selection.target == "x5" else "split_nv12_640",
                          artifact_status=segmentation_artifact_status(selection, args.model_path),
                          board_status="not-run"), indent=2))
    return 0


def draw_segmentation(image, result, labels):
    """Overlay owned ROI masks and detection labels on a BGR image copy."""
    import cv2
    import numpy as np

    output = image.copy()
    for box, mask in zip(result.boxes, result.masks):
        x1, y1, x2, y2 = box.astype(int)
        roi = output[y1:y2, x1:x2]
        color = np.full_like(roi, (200, 120, 30))
        blend = cv2.addWeighted(roi, .55, color, .45, 0)
        roi[mask != 0] = blend[mask != 0]
    return draw_detections(output, result, labels)


def draw_detections(image, result, labels):
    """Draw one owned annotated BGR copy; source image and result are unchanged.

    Args:
        image: uint8 BGR image shaped (H, W, 3); not modified.
        result: DetectionResult with boxes, scores, and class_ids.
        labels: Class-name sequence; out-of-range IDs render as numbers.

    Returns:
        The annotated copy of ``image``.
    """
    import cv2

    output = image.copy()
    for box, score, class_id in zip(result.boxes, result.scores, result.class_ids):
        x1, y1, x2, y2 = (int(v) for v in box)
        label = labels[int(class_id)] if 0 <= class_id < len(labels) else str(class_id)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(output, f'{label}: {score:.3f}', (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 200, 0), 1)
    return output
