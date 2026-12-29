# Copyright (c) 2025-2026 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Argument parsing, task dispatch and result presentation for YOLO.

Selection helpers remain available here for callers of the original CLI.
Task modules load only when the selected model configuration is requested.
"""

import argparse
import os

import numpy as np

from utils.py_utils.assets import Asset, list_assets  # Re-export for existing callers.

from samples.vision.ultralytics_yolo.runtime.python.spec import (
    SAMPLE_DIR,
    _MODEL_DIR,
    SOC_NAME_PATH,
    BOARD_TYPE_PATH,
    INPUT_PROTOCOL_PACKED,
    INPUT_PROTOCOL_SPLIT,
    MODEL_FORMAT_BIN,
    MODEL_FORMAT_HBM,
    UnsupportedPlatformError,
    PlatformProfile,
    PLATFORMS,
    available_platforms,
    model_base_url,
    read_board_info,
    detect_host_platform,
    match_platform,
    resolve_platform,
    model_directory,
    TASK_DETECT,
    TASK_SEG,
    TASK_POSE,
    TASK_CLS,
    SUPPORTED_TASKS,
    DEFAULT_FAMILY,
    DEFAULT_TASK,
    TASK_TOKENS,
    UnsupportedAssetError,
    FamilySpec,
    X5_FAMILIES,
    S_FAMILIES,
    CLASSIFICATION_LOW_RESOLUTION_FAMILIES,
    CLASSIFICATION_LOW_RESOLUTION_TARGETS,
    DEFAULT_RESOLUTION,
    family_registry,
    available_families,
    classification_resolution,
    asset_resolution,
    resolve_size,
    model_filename,
    model_url,
    direct_ltrb_manifest_asset,
    direct_ltrb_model_path,
    manifest_asset,
    model_path,
    is_nms_free,
    family_from_filename,
    family_listing,
    resolve_model_path,
    _validate_task,
    runtime_resize,
    default_resize_type,
    default_nms_thres,
    list_available_assets,
    RdkBundleInfo,
    is_rdk_bundle_path,
    inspect_rdk_bundle,
    select_manifest_reference,
    describe_plan,
    BindingError,
    DFLDetectionContract,
    DFLPoseContract,
    DFLSegmentationContract,
    LTRBDetectionContract,
    LTRBPoseContract,
    LTRBSegmentationContract,
    LTRBOBBContract,
    ClassificationContract,
    ModelSelection,
    default_dfl_contract,
    resolve_selection,
)

# ====================================================================
# Task dispatch: one (Model, Config) pair per family/task, lazily.
# ====================================================================

def get_task_types(profile, family, task):
    """Return the task model class and its config class for one family/task.

    Args:
        profile: Platform profile naming the published families.
        family: Model family, for example ``yolo11``, ``yolov10`` or ``yolo26``.
        task: Task name: ``detect``, ``cls``, ``seg``, ``pose`` or ``obb``.

    Returns:
        Tuple of the task model class and its configuration dataclass.

    Raises:
        UnsupportedAssetError: If the family is unknown or does not publish
            the requested task.
    """
    _validate_task(profile, family, task)
    if task == 'detect':
        if is_nms_free(profile, family):
            from samples.vision.ultralytics_yolo.runtime.python.detect import YoloV10Detect, YoloV10DetectConfig
            return YoloV10Detect, YoloV10DetectConfig
        if family == 'yolo26':
            from samples.vision.ultralytics_yolo.runtime.python.detect import YOLO26Detect, YOLO26DetectConfig
            return YOLO26Detect, YOLO26DetectConfig
        from samples.vision.ultralytics_yolo.runtime.python.detect import YoloDetect, YoloDetectConfig
        return YoloDetect, YoloDetectConfig
    if task == 'cls':
        from samples.vision.ultralytics_yolo.runtime.python.classify import YoloCls, YoloClsConfig
        return YoloCls, YoloClsConfig
    if task == 'seg':
        if family == 'yolo26':
            from samples.vision.ultralytics_yolo.runtime.python.segment import YOLO26Seg, YOLO26SegConfig
            return YOLO26Seg, YOLO26SegConfig
        from samples.vision.ultralytics_yolo.runtime.python.segment import YoloSeg, YoloSegConfig
        return YoloSeg, YoloSegConfig
    if task == 'pose':
        if family == 'yolo26':
            from samples.vision.ultralytics_yolo.runtime.python.pose import YOLO26Pose, YOLO26PoseConfig
            return YOLO26Pose, YOLO26PoseConfig
        from samples.vision.ultralytics_yolo.runtime.python.pose import YoloPose, YoloPoseConfig
        return YoloPose, YoloPoseConfig
    from samples.vision.ultralytics_yolo.runtime.python.obb import YOLO26OBB, YOLO26OBBConfig
    return YOLO26OBB, YOLO26OBBConfig


def prepare_runtime_model(profile, args):
    """Resolve the model class and build its configuration without loading SDKs.

    Args:
        profile: Resolved platform profile.
        args: Parsed command-line arguments from ``yolo_cli.build_parser``.

    Returns:
        Tuple of the model class and its configuration instance. The caller
        constructs the model with ``Model(config)``.

    Raises:
        UnsupportedAssetError: If the family/task combination is not published.
        ValueError: If DFL-only overrides are requested for a YOLO26 model.
    """
    if getattr(args, 'bundle_info', None):
        from samples.vision.ultralytics_yolo.runtime.python.rdk_bundle import RdkBundleConfig, RdkBundleModel

        return RdkBundleModel, RdkBundleConfig(
            args.bundle_info, profile, resize_type=args.resize_type,
            score_thres=args.score_thres, topk=args.topk, nkpt=args.nkpt,
            nms_thres=profile.nms_thres if args.nms_thres is None else args.nms_thres)
    Model, Config = get_task_types(profile, args.family, args.task)
    kw = dict(model_path=args.model_path, platform=profile, input_shape=args.input_shape,
              resize_type=args.resize_type if args.resize_type is not None else runtime_resize(profile, args.family, args.task))
    if args.task == 'cls':
        kw['topk'] = args.topk
    else:
        kw.update(score_thres=args.score_thres, strides=args.strides)
        if not is_nms_free(profile, args.family):
            kw['nms_thres'] = args.nms_thres if args.nms_thres is not None else default_nms_thres(profile, args.task)
        if args.classes_num is not None and args.task in ('detect', 'seg', 'obb'):
            kw['classes_num'] = args.classes_num
        if args.family != 'yolo26':
            kw['reg'] = args.reg
            if args.task == 'pose':
                kw['nkpt'] = args.nkpt
            if args.task == 'seg':
                kw['mces_num'] = args.mc
        elif args.reg != 16 or args.nkpt != 17 or args.mc != 32:
            raise ValueError('YOLO26 uses direct LTRB, 17 pose points and 32 mask coefficients; DFL overrides do not apply.')
        if args.task == 'obb':
            kw.update(angle_sign=args.angle_sign, angle_offset=args.angle_offset, regularize=bool(args.regularize))
    if getattr(args, 'direct_ltrb', False):
        kw['contract'] = LTRBSegmentationContract(classes=80)
    return Model, Config(**kw)

# ====================================================================
# Parser, listing/dry-run, model preparation, labels and rendering.
# ====================================================================

_SAMPLE_DIR = SAMPLE_DIR
_TEST_DATA_DIR = os.path.join(SAMPLE_DIR, "test_data")


_DEFAULT_IMAGE = os.path.join(_TEST_DATA_DIR, "bus.jpg")


_COCO_LABELS = os.path.join(_TEST_DATA_DIR, "coco_classes.names")


_IMAGENET_LABELS = os.path.join(_TEST_DATA_DIR, "imagenet_classes.names")


_OBB_LABELS = os.path.join(_TEST_DATA_DIR, "ultralytics_dota_classes.names")


class _TrackExplicitTaskAction(argparse.Action):
    """Distinguish an explicit task, including detect, from the parser default."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._task_explicit = True


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The configured `argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Ultralytics YOLO unified inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--platform', '--target', type=str, default=None,
                        choices=['auto', *available_platforms()],
                        help='Target platform. When omitted, the board is '
                             'detected from /sys/class/boardinfo. Preparation '
                             'may select any target; inference requires matching '
                             'local board identity.')
    parser.set_defaults(_task_explicit=False)
    parser.add_argument('--task', type=str, default=DEFAULT_TASK, action=_TrackExplicitTaskAction,
                        choices=list(SUPPORTED_TASKS),
                        help='Task type. RDK bundles infer it from metadata.yaml when omitted.')
    parser.add_argument('--family', type=str, default=None,
                        help='Model family, for example yolo11, yolov8, '
                             'yolov10 or yolov5u.')
    parser.add_argument('--model-size', type=str, default=None,
                        help='Model scale, for example n, s, m, l, x. '
                             'Defaults to the family default of the platform.')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Compiled model, X5 RDK export directory or metadata.yaml. Overrides the resolved '
                             'default path and is never downloaded.')
    parser.add_argument('--direct-ltrb', action='store_true',
                        help='Use a published 640x640 YOLOv9c/e direct segmentation model or a compatible --model-path.')
    parser.add_argument('--asset-id', default=None,
                        help='Exact existing manifest reference group:sample:filename; '
                             'use --list-models to inspect references.')
    parser.add_argument('--input-shape', type=_input_shape, default=None,
                        help='Explicit model input geometry as HxW, used only '
                             'when the runtime does not report it.')
    parser.add_argument('--test-img', type=str, default=_DEFAULT_IMAGE,
                        help='Path to the test image.')
    parser.add_argument('--label-file', type=str, default=None,
                        help='Path to a label file. Official default models '
                             'use the sample COCO labels (detect/seg), a '
                             'single person label (pose), ImageNet (cls) or '
                             'DOTA (obb); an explicit --model-path is treated '
                             'as a custom model that shows class IDs unless '
                             'this option is given.')
    parser.add_argument('--img-save-path', type=str, default='result.jpg',
                        help='Path to save the rendered result image.')
    parser.add_argument('--score-thres', type=float, default=0.25,
                        help='Confidence score threshold.')
    parser.add_argument('--nms-thres', type=float, default=None,
                        help='IoU threshold for NMS. Defaults to the value the '
                             'selected platform documents.')
    parser.add_argument('--resize-type', type=int, default=None, choices=[0, 1],
                        help='Resize policy: 0 stretch, 1 letterbox. Defaults '
                             'to the value the selected platform documents.')
    parser.add_argument('--classes-num', type=int, default=None)
    parser.add_argument('--strides', type=lambda v: [int(x) for x in v.split(',')], default=[8,16,32])
    parser.add_argument('--mc', type=int, default=32)
    parser.add_argument('--angle-sign', type=float, default=1.0)
    parser.add_argument('--angle-offset', type=float, default=0.0, help='OBB offset in degrees')
    parser.add_argument('--regularize', type=int, choices=[0,1], default=1)
    parser.add_argument('--reg', type=int, default=16,
                        help='Number of DFL regression bins.')
    parser.add_argument('--nkpt', type=int, default=17,
                        help='[Pose] Number of keypoints.')
    parser.add_argument('--topk', type=int, default=5,
                        help='[Cls] Top-K classification results.')
    parser.add_argument('--kpt-conf-thres', type=float, default=0.50,
                        help='[Pose] Keypoint visibility threshold.')
    parser.add_argument('--priority', type=int, default=0,
                        help='Model priority (0~255). 0 is lowest, 255 highest.')
    parser.add_argument('--bpu-cores', nargs='+', type=int, default=[0],
                        help='BPU core indexes to run inference on.')
    parser.add_argument('--list-models', action='store_true',
                        help='List the model assets the selected platform '
                             'publishes, then exit. Needs no board runtime.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the resolved model path and download URL, '
                             'then exit without downloading or running. Needs '
                             'no board runtime.')
    parser.add_argument('--download', action='store_true',
                        help='Download the resolved model if it is missing, '
                             'then exit without running inference.')
    return parser


def _input_shape(value):
    """Parse an `HxW` input geometry override.

    Args:
        value: The raw `--input-shape` value, or `None`.

    Returns:
        A `(height, width)` tuple, or `None` when no override was given.

    Raises:
        argparse.ArgumentTypeError: If the value is not `HxW` with positive
            integers.
    """
    if value is None:
        return None
    parts = str(value).lower().replace('*', 'x').split('x')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--input-shape must be HxW, got {value!r}.")
    try:
        height, width = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--input-shape must be HxW with integers, got {value!r}.") from exc
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError(
            f"--input-shape must be positive, got {value!r}.")
    return height, width


def print_model_listing(profile: PlatformProfile) -> None:
    """Print the model assets a platform publishes.

    Args:
        profile: Platform to describe.

    Returns:
        None.
    """
    print(f"Platform: {profile.key}")
    print(f"  artifact format : {profile.model_format}")
    print(f"  compiler march  : {profile.march}")
    print(f"  filename suffix : {profile.model_suffix}")
    print(f"  artifact dir    : "
          f"{os.path.join('model', profile.model_subdir) if profile.model_subdir else 'model'}")
    print(f"  NV12 input      : {profile.input_protocol}")
    print(f"  default NMS IoU : {profile.nms_thres}")
    print("  C++ sources     : detect/classify/pose/segment; board verification separate")
    print("  direct-ltrb seg : yolov9 seg(c/e) --direct-ltrb (download via model/download.py --direct-ltrb)")
    for size in ('c', 'e'):
        record = direct_ltrb_manifest_asset(profile, size)
        print(f'      --direct-ltrb --model-size {size}: {record.reference}')
    print("  published assets:")
    for entry in family_listing(profile):
        tasks = ", ".join(
            f"{task}({'/'.join(sizes)})"
            for task, sizes in entry["tasks"].items())
        note = f"  # {entry['notes']}" if entry["notes"] else ""
        print(f"    {entry['family']:<9} default size {entry['default_size']}"
              f"  ->  {tasks}{note}")
        for task, sizes in entry['tasks'].items():
            for size in sizes:
                record = manifest_asset(profile, entry['family'], task, size)
                print(f'      {task}: {record.reference} (asset available; validation is separate)')


def print_dry_run(profile: PlatformProfile, args, plan: dict) -> None:
    """Print the resolved plan without touching the network or the board.

    Args:
        profile: Selected platform.
        args: Parsed command-line arguments.
        plan: The dictionary returned by `describe_plan`.

    Returns:
        None.
    """
    print("[dry-run] No model is downloaded and no inference is run.")
    print(f"  platform        : {profile.key} ({profile.march})")
    print(f"  task            : {args.task}")
    if plan.get('bundle'):
        info = plan['bundle']
        mode = 'N/A' if info.task == 'cls' else ('NMS-free' if info.nms is False else 'raw')
        print(f"  .bin            : {info.bin_path}")
        print(f"  tail.onnx       : {info.tail_path or 'absent'}")
        print(f"  metadata.yaml   : task={info.source_task} imgsz={info.imgsz} classes={info.classes}")
        print(f"  decode mode     : {mode}")
        print(f"  resize policy   : {args.resize_type}")
        return
    print(f"  family          : {args.family}")
    if getattr(args, 'direct_ltrb', False):
        source = "manual" if plan["explicit"] else "published"
        print(f"  box encoding    : direct LTRB ({source}, COCO 80)")
    print(f"  model file      : {plan['filename']}")
    if plan.get('asset_reference'):
        print(f"  asset reference : {plan['asset_reference']}")
    print(f"  resolved path   : {plan['path']}")
    print(f"  already present : {'yes' if plan['present'] else 'no'}")
    if plan['explicit']:
        print("  download url    : (not applicable, --model-path was given)")
    else:
        print(f"  download url    : {plan['url']}")
    print(f"  NV12 protocol   : {profile.input_protocol}")
    print(f"  resize policy   : "
          f"{args.resize_type if args.resize_type is not None else runtime_resize(profile, args.family, args.task)}")
    if args.task != 'cls':
        print(f"  NMS IoU         : "
              f"{args.nms_thres if args.nms_thres is not None else profile.nms_thres}")
    if profile.model_subdir:
        print(f"  artifact dir    : model/{profile.model_subdir}/")


def ensure_model(plan: dict) -> None:
    """Download the resolved model when it is missing.

    Args:
        plan: The dictionary returned by `describe_plan`.

    Returns:
        None.

    Raises:
        FileNotFoundError: If an explicit model path does not exist, or if no
            download URL is available for a missing default asset.
    """
    from pathlib import Path

    from utils.py_utils.assets import resolve_asset, verify_asset_file, download_asset
    asset = resolve_asset(plan['asset_reference']) if plan.get('asset_reference') else None
    if plan['present']:
        if asset is not None:
            verify_asset_file(asset, Path(plan['path']))
        return
    if plan['explicit'] or not plan['url']:
        raise FileNotFoundError(f"Model file not found: {plan['path']}")
    print(f"[Download] {plan['url']}")
    if asset is None:
        raise ValueError('Default model download requires a manifest asset reference.')
    download_asset(asset, Path(plan['path']))


def load_labels(args, task: str, *, custom_model: bool = False) -> list:
    """Load the label names a task renders with.

    Args:
        args: Parsed command-line arguments.
        task: Task name.
        custom_model: True when the run uses an explicit local model path.
            Custom models never inherit the official COCO/ImageNet/DOTA
            label sets: without ``--label-file`` the caller renders class
            IDs (spec §6 — no default label guessing for self-trained
            models).

    Returns:
        A list of label names, empty when no label file is available.

    Raises:
        FileNotFoundError: If an explicit `--label-file` does not exist.
    """
    from utils.py_utils import file_io  # noqa: PLC0415 - keeps imports lazy

    if args.label_file:
        if not os.path.exists(args.label_file):
            raise FileNotFoundError(f"Label file not found: {args.label_file}")
        return _load_explicit_label_file(args.label_file)
    if custom_model:
        return []
    if task == 'pose':
        # Published pose models are single-class person. The old default
        # applied the 80-class COCO file (accidentally correct only because
        # COCO id 0 is "person"); the exact single label is returned now.
        return ['person']
    if task == 'obb':
        return file_io.load_class_names(_OBB_LABELS)
    default = _IMAGENET_LABELS if task == 'cls' else _COCO_LABELS
    if os.path.exists(default):
        return file_io.load_class_names(default)
    return []


class _IdFallbackLabels:
    """Label sequence rendering any class index as its ID string.

    Custom models without a label file must show class IDs on every
    presentation path; ``visualize.draw_boxes`` indexes
    ``class_names[cls_id]`` directly, so an empty list would crash. A zero
    length keeps guard-style consumers (``print_detections``) on their own
    ID fallback.
    """

    def __len__(self):
        return 0

    def __getitem__(self, index):
        return str(int(index))


def _render_labels(labels):
    """Return a label sequence that never IndexErrors on unknown IDs."""
    return labels if labels else _IdFallbackLabels()


def _load_explicit_label_file(path: str) -> list:
    """Load one explicit ``--label-file`` preserving the legacy formats.

    The historical presentation path read cls label files through
    ``file_io.load_labels``, which accepts json dicts, json lists and
    line-per-name files; keep those working. The result must be a
    contiguous 0..N-1 mapping so the count validation and the render
    sequences stay meaningful; sparse mappings fail with a clear error
    instead of silently renumbering classes.
    """
    from utils.py_utils import file_io  # noqa: PLC0415 - keeps imports lazy

    mapping = file_io.load_labels(path)
    if not mapping:
        raise ValueError(
            f"Label file is empty or unreadable: {path}")
    if set(mapping) != set(range(len(mapping))):
        raise ValueError(
            f"Label file must map contiguous class IDs 0..{len(mapping) - 1} "
            f"found sparse keys {sorted(mapping)}: {path}")
    return [mapping[index] for index in range(len(mapping))]


def validate_label_count(labels, model) -> None:
    """Reject explicit labels whose count disagrees with the bound model.

    The class count comes from the model's bound contract (``contract.classes``
    exists for every dispatched task, including the 1000-class classification
    contract and the single-class pose contracts); ``--classes-num`` alone is
    not trusted. A model that does not expose an integer class count is an
    error, not a silent skip: real task models always expose one, and injected
    host doubles must declare their actual class count instead of leaving the
    count to be guessed from output protocols.
    """

    if not labels:
        return
    count = getattr(getattr(model, "contract", None), "classes", None)
    if not isinstance(count, int) or isinstance(count, bool):
        raise ValueError(
            "Cannot validate labels: the constructed model does not expose "
            "an integer contract.classes. Real task models always do; "
            "injected test doubles must declare their actual class count.")
    if len(labels) != count:
        raise ValueError(
            f"{len(labels)} labels do not match the bound model's "
            f"{count} classes; check --label-file / --classes-num against "
            "the compiled model.")


def present_result(args, image, result, labels: list) -> None:
    """Render and save one finished prediction (presentation only).

    Args:
        args: Parsed command-line arguments.
        image: The BGR input image the prediction ran on.
        result: The task result returned by ``model.predict``.
        labels: Label names for rendering.

    Returns:
        None.
    """
    import cv2

    from utils.py_utils import file_io, visualize

    result_img = None
    render_labels = _render_labels(labels)
    if args.task == 'detect':
        boxes, scores, ids = result
        visualize.print_detections(boxes, scores, ids, render_labels)
        result_img = visualize.draw_boxes(image, boxes, ids, scores, render_labels, visualize.rdk_colors)
    elif args.task == 'seg':
        boxes, scores, ids, masks = result
        visualize.draw_masks(image, boxes, masks, ids, visualize.rdk_colors)
        result_img = visualize.draw_boxes(image, boxes, ids, scores, render_labels, visualize.rdk_colors)
    elif args.task == 'pose':
        boxes, scores, ids, xy, confidence = result
        kpts = np.concatenate([xy, confidence], axis=-1)
        result_img = visualize.draw_pose(image, boxes, kpts, kpt_conf_thres=args.kpt_conf_thres, scores=scores, class_ids=ids, colors=visualize.rdk_colors)
    elif args.task == 'obb':
        result_img = image.copy()
        for item in result:
            cx, cy, w, h, angle = item['rrect']
            points = cv2.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(np.degrees(angle)))).astype(np.int32)
            color = tuple(int(v) for v in visualize.rdk_colors[int(item['id']) % len(visualize.rdk_colors)])
            cv2.polylines(result_img, [points], True, color, 2)
            label = labels[item['id']] if 0 <= item['id'] < len(labels) else str(item['id'])
            cv2.putText(result_img, f"{label} {item['score']:.2f}", tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    else:
        # Use the caller's validated labels; without labels render class
        # IDs. The default ImageNet file is never re-read here (custom
        # models must not fall back to official label sets).
        idx2label = {index: str(name) for index, name in enumerate(labels)} if labels \
            else {int(class_id): str(class_id) for class_id, _ in result}
        visualize.print_classification_results(result, idx2label)
    if result_img is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.img_save_path)), exist_ok=True)
        if not cv2.imwrite(args.img_save_path, result_img):
            raise OSError(f'Could not write image: {args.img_save_path}')
        print(f'[Saved] Result saved to: {args.img_save_path}')

__all__ = [
    "DEFAULT_FAMILY",
    "DEFAULT_TASK",
    "FamilySpec",
    "PlatformProfile",
    "SUPPORTED_TASKS",
    "UnsupportedAssetError",
    "UnsupportedPlatformError",
    "available_families",
    "available_platforms",
    "build_parser",
    "default_nms_thres",
    "default_resize_type",
    "describe_plan",
    "ensure_model",
    "family_from_filename",
    "family_listing",
    "family_registry",
    "get_task_types",
    "is_nms_free",
    "load_labels",
    "manifest_asset",
    "model_filename",
    "model_path",
    "model_url",
    "prepare_runtime_model",
    "present_result",
    "print_dry_run",
    "print_model_listing",
    "resolve_model_path",
    "resolve_platform",
    "select_manifest_reference",
    "validate_label_count",
]
