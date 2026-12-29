# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Parse options, preview model selections and render YOLOv5 results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Keep selection imports available to the downloader, launcher and API users.
from samples.vision.yolov5.runtime.python.spec import (  # noqa: F401 - selection API re-exports
    Asset,
    list_assets,
    resolve_target,
    ANCHORS,
    STRIDES,
    SAMPLE_DIR,
    X5_VARIANTS,
    CONVERTED_VARIANTS,
    BYTETRACK_CONVERTED_VARIANTS,
    BYTETRACK_PROFILE_FILES,
    CONVERTED_PROFILE_FILES,
    SEGMENT_FILENAMES,
    SEGMENT_TARGETS,
    SEGMENT_VARIANTS,
    ModelSelection,
    SegmentationSelection,
    _converted_candidates,
    _x5_filename,
    _HISTORICAL_CONVERTED_VARIANTS,
    converted_filename,
    list_available_assets,
    list_segmentation_assets,
    resolve_segmentation,
    resolve_segmentation_asset,
    resolve_selection,
    segmentation_artifact_status,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the YOLOv5 command-line parser with its published defaults.

    Returns:
        argparse.ArgumentParser: Parser for target/variant selection, input,
        thresholds, resize policy, scheduling, and the model-free
        listing/dry-run modes.
    """
    parser = argparse.ArgumentParser(
        description="YOLOv5 customer CLI: explicit model preparation, inference and rendering."
    )
    parser.add_argument('--task', choices=('detect', 'segment', 'seg'), default='detect')
    parser.add_argument(
        '--max-det',
        type=int,
        default=None,
        help='Segmentation maximum instances (effective default: 100).',
    )
    parser.add_argument('--no-save', action='store_true', help='Skip writing the annotated image.')
    parser.add_argument('--target', choices=('auto', 'x5', 's100', 's100p', 's600'), default='auto')
    parser.add_argument(
        '--variant',
        help='Detection: historical X5 n/s/m/l/x-v7.0 or s/m/l/x-v2.0; S x-672; converted native profiles. Segmentation: n/s/m/l/x-v7.0 (default n-v7.0).',
    )
    parser.add_argument(
        '--asset-id', help='Exact published detection asset reference; omit for segmentation.'
    )
    parser.add_argument(
        '--model-path', help='Prepared model path; segmentation accepts a custom local artifact.'
    )
    parser.add_argument('--test-img', help='Default X5 bus.jpg; S kite.jpg from sample test_data.')
    parser.add_argument('--label-file', default=str(SAMPLE_DIR / 'test_data/coco_classes.names'))
    parser.add_argument('--img-save-path', default=str(SAMPLE_DIR / 'test_data/result_unified.jpg'))
    parser.add_argument('--score-thres', type=float, default=0.25)
    parser.add_argument('--nms-thres', type=float, default=0.45)
    parser.add_argument(
        '--resize-type',
        type=int,
        choices=(0, 1),
        default=None,
        help='Detection: X5 stretch(0), S letterbox(1). Segmentation: letterbox(1) only.',
    )
    parser.add_argument(
        '--classes-num',
        type=int,
        choices=(80,),
        default=80,
        help='Published assets bind exactly 80 classes.',
    )
    parser.add_argument(
        '--anchors', type=lambda s: tuple(float(v) for v in s.split(',')), default=ANCHORS
    )
    parser.add_argument(
        '--strides',
        type=lambda s: tuple(int(v) for v in s.split(',')),
        default=STRIDES,
        help='Published heads require 8,16,32.',
    )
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
    # Segmentation has a fixed letterbox geometry and anchor set.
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
    print(
        json.dumps(
            dict(
                target=selection.target,
                variant=selection.variant,
                asset_id=selection.asset.reference,
                model_path=str(selection.model_path),
                test_img=str(image_path),
                input_protocol='packed_nv12_640'
                if selection.target == 'x5'
                else (
                    'split_nv12_640'
                    if selection.variant in CONVERTED_VARIANTS
                    else 'split_nv12_672'
                ),
                metadata_status='requires runtime metadata',
                board_status='not-run',
            ),
            indent=2,
        )
    )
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


def dry_run_segmentation(selection, image_path, args):
    """Print the segmentation artifact plan without accessing files or hardware."""
    print(
        json.dumps(
            dict(
                task="segment",
                target=selection.target,
                variant=selection.variant,
                model_path=str(selection.model_path),
                test_img=str(image_path),
                input_size=640,
                resize_type=1,
                score_threshold=args.score_thres,
                nms_threshold=args.nms_thres,
                max_det=args.max_det or 100,
                input_protocol="packed_nv12_640" if selection.target == "x5" else "split_nv12_640",
                artifact_status=segmentation_artifact_status(selection, args.model_path),
                board_status="not-run",
            ),
            indent=2,
        )
    )
    return 0


def draw_segmentation(image, result, labels):
    """Overlay owned ROI masks and detection labels on a BGR image copy."""
    import cv2
    import numpy as np

    # Each mask covers just its integer-truncated bounding box.
    output = image.copy()
    for box, mask in zip(result.boxes, result.masks):
        x1, y1, x2, y2 = box.astype(int)
        roi = output[y1:y2, x1:x2]
        color = np.full_like(roi, (200, 120, 30))
        blend = cv2.addWeighted(roi, 0.55, color, 0.45, 0)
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
        cv2.putText(
            output,
            f'{label}: {score:.3f}',
            (x1, max(15, y1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0),
            1,
        )
    return output
