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

"""Board profiles, manifest selection and logical head contracts for YOLO.

This module also validates local RDK bundle metadata. Asset discovery and
model selection work on hosts without numerical libraries or a board SDK.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from utils.py_utils.assets import Asset

SAMPLE_DIR = str(Path(__file__).resolve().parents[2])
_MODEL_DIR = os.path.join(SAMPLE_DIR, "model")

# ====================================================================
# Deployment platforms.
# ====================================================================

SOC_NAME_PATH = "/sys/class/boardinfo/soc_name"


BOARD_TYPE_PATH = "/sys/class/boardinfo/board_type"


INPUT_PROTOCOL_PACKED = "packed"


INPUT_PROTOCOL_SPLIT = "split"


MODEL_FORMAT_BIN = ".bin"


MODEL_FORMAT_HBM = ".hbm"


class UnsupportedPlatformError(ValueError):
    """Raised when a requested or detected platform is not supported."""


@dataclass(frozen=True)
class PlatformProfile:
    """Describe one deployment platform.

    Attributes:
        key: Canonical platform name accepted on the command line.
        family: Broad platform family, `"x5"` or `"s"`.
        soc_names: SoC names that map onto this platform during host detection.
        march: BPU architecture name used by the compiler toolchain.
        model_suffix: Suffix embedded in published model filenames.
        model_format: Published artifact file extension.
        model_subdir: Sub-directory that holds the artifacts, relative to the
            sample `model/` directory. Empty when artifacts are stored flat.
        url_soc_dir: SoC directory segment of the download URL.
        url_base: Toolchain image segment of the download URL.
        input_protocol: NV12 tensor protocol, `"packed"` or `"split"`.
        default_input_hw: Input resolution assumed when the runtime reports a
            tensor shape that does not encode height and width separately.
        detect_nms_thres: Default IoU threshold for the detection tasks. The
            two published sample trees document different defaults, so the
            platform supplies it instead of the wrapper hard-coding one.
        cls_resize_type: Classification CLI resize default: X5 letterbox (1), S stretch (0).
        supports_cpp: Whether this sample ships a C++ runtime for the platform.
    """

    key: str
    family: str
    soc_names: Tuple[str, ...]
    march: str
    model_suffix: str
    model_format: str
    model_subdir: str
    url_soc_dir: str
    url_base: str
    input_protocol: str
    default_input_hw: Tuple[int, int]
    detect_nms_thres: float
    cls_resize_type: int
    supports_cpp: bool

    @property
    def nms_thres(self) -> float:
        """Return the documented default IoU threshold for detection."""
        return self.detect_nms_thres

    @property
    def is_packed_input(self) -> bool:
        """Return True when NV12 is bound as a single packed tensor."""
        return self.input_protocol == INPUT_PROTOCOL_PACKED


_ARCHIVE_ROOT = "https://archive.d-robotics.cc/downloads/rdk_model_zoo"


PLATFORMS: Dict[str, PlatformProfile] = {
    "x5": PlatformProfile(
        key="x5",
        family="x5",
        soc_names=("x5",),
        march="bayes-e",
        model_suffix="bayese",
        model_format=MODEL_FORMAT_BIN,
        model_subdir="",
        url_soc_dir="rdk_x5",
        url_base="ultralytics_YOLO",
        input_protocol=INPUT_PROTOCOL_PACKED,
        default_input_hw=(640, 640),
        detect_nms_thres=0.70,
        cls_resize_type=1,
        supports_cpp=True,
    ),
    "s100": PlatformProfile(
        key="s100",
        family="s",
        soc_names=("s100",),
        march="nash-e",
        model_suffix="nashe",
        model_format=MODEL_FORMAT_HBM,
        model_subdir="nash-e",
        url_soc_dir="rdk_s100",
        url_base="Ultralytics_YOLO_OE_3.7.0",
        input_protocol=INPUT_PROTOCOL_SPLIT,
        default_input_hw=(640, 640),
        detect_nms_thres=0.45,
        cls_resize_type=0,
        supports_cpp=False,
    ),
    "s100p": PlatformProfile(
        key="s100p",
        family="s",
        soc_names=("s100p",),
        march="nash-m",
        model_suffix="nashm",
        model_format=MODEL_FORMAT_HBM,
        model_subdir="nash-m",
        url_soc_dir="rdk_s100",
        url_base="Ultralytics_YOLO_OE_3.7.0",
        input_protocol=INPUT_PROTOCOL_SPLIT,
        default_input_hw=(640, 640),
        detect_nms_thres=0.45,
        cls_resize_type=0,
        supports_cpp=False,
    ),
    "s600": PlatformProfile(
        key="s600",
        family="s",
        soc_names=("s600",),
        march="nash-p",
        model_suffix="nashp",
        model_format=MODEL_FORMAT_HBM,
        model_subdir="nash-p",
        url_soc_dir="rdk_s600",
        url_base="Ultralytics_YOLO_OE_3.7.0",
        input_protocol=INPUT_PROTOCOL_SPLIT,
        default_input_hw=(640, 640),
        detect_nms_thres=0.45,
        cls_resize_type=0,
        supports_cpp=False,
    ),
}


def available_platforms() -> Tuple[str, ...]:
    """Return the canonical platform names, in display order.

    Returns:
        A tuple of accepted `--platform` values.
    """
    return tuple(PLATFORMS)


def model_base_url(profile: PlatformProfile) -> str:
    """Build the download base URL of a platform.

    Args:
        profile: Platform whose artifact directory is requested.

    Returns:
        The base URL that published model filenames are appended to.
    """
    if profile.family == "x5":
        return "/".join((_ARCHIVE_ROOT, profile.url_soc_dir, profile.url_base))
    return "/".join((
        _ARCHIVE_ROOT, profile.url_soc_dir, profile.url_base, profile.march))


def read_board_info(path: str) -> Optional[str]:
    """Read a single-line board information file.

    Args:
        path: Absolute path of the board information file.

    Returns:
        The stripped file contents, or `None` when the file is absent or
        empty. A missing file is a normal condition on a development host.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = handle.read().strip()
    except OSError:
        return None
    return value or None


def detect_host_platform() -> Optional[str]:
    """Detect the platform of the board this process runs on.

    The SoC name is authoritative. RDK S boards additionally publish a board
    type that distinguishes the `p` variants when the SoC name alone does not.

    Returns:
        A canonical platform name, or `None` when no supported board is
        detected. An unknown SoC returns `None` and never a fallback.
    """
    from utils.py_utils.platforms import detect_target
    return detect_target()


def match_platform(soc_name: str, board_type: Optional[str] = None) -> Optional[str]:
    """Map a reported SoC name onto a supported platform.

    Args:
        soc_name: Lower-cased SoC name as reported by the board.
        board_type: Optional board variant string. It is only consulted when
            the SoC name does not already identify a platform, and it only
            ever selects the `p` (performance) variant of the same SoC.

    Returns:
        A canonical platform name, or `None` when the SoC is not supported.
    """
    from utils.py_utils.platforms import match_target
    return match_target(soc_name, board_type)


def resolve_platform(platform: Optional[str] = None,
                     soc_name: Optional[str] = None,
                     board_type: Optional[str] = None) -> PlatformProfile:
    """Select a platform profile, preferring an explicit request.

    Args:
        platform: Explicit platform name. When given it is validated and
            returned as-is; host information is not consulted.
        soc_name: SoC name to use instead of reading the board. Only used when
            `platform` is not given.
        board_type: Board variant used to refine `soc_name`.

    Returns:
        The selected `PlatformProfile`.

    Raises:
        UnsupportedPlatformError: If the explicit platform is unknown, or if
            no explicit platform was given and the host cannot be identified.
    """
    if platform is not None:
        key = platform.strip().lower()
        profile = PLATFORMS.get(key)
        if profile is None:
            raise UnsupportedPlatformError(
                f"Unsupported platform {platform!r}. Supported platforms: "
                f"{', '.join(available_platforms())}.")
        return profile

    if soc_name is not None:
        detected = match_platform(soc_name, board_type)
    else:
        detected = detect_host_platform()
    if detected is None:
        reported = read_board_info(SOC_NAME_PATH)
        detail = f"detected SoC {reported!r}" if reported else "no board detected"
        raise UnsupportedPlatformError(
            f"Cannot select a platform automatically ({detail}). Pass "
            f"--platform explicitly. Supported platforms: "
            f"{', '.join(available_platforms())}.")
    return PLATFORMS[detected]


def model_directory(model_root: str, profile: PlatformProfile) -> str:
    """Return the directory that holds a platform's model artifacts.

    Args:
        model_root: The sample `model/` directory.
        profile: Platform whose artifacts are requested.

    Returns:
        The artifact directory. Platforms that store artifacts flat return
        `model_root` unchanged.
    """
    if not profile.model_subdir:
        return model_root
    return os.path.join(model_root, profile.model_subdir)

# ====================================================================
# Published asset registry: families, tasks, sizes, filenames and URLs.
# ====================================================================

TASK_DETECT = "detect"


TASK_SEG = "seg"


TASK_POSE = "pose"


TASK_CLS = "cls"


SUPPORTED_TASKS: Tuple[str, ...] = (TASK_DETECT, TASK_SEG, TASK_POSE, TASK_CLS, "obb")


DEFAULT_FAMILY = "yolo11"


DEFAULT_TASK = TASK_DETECT


TASK_TOKENS: Dict[str, str] = {
    "obb": "obb",
    TASK_DETECT: "detect",
    TASK_SEG: "seg",
    TASK_POSE: "pose",
    TASK_CLS: "cls",
}


class UnsupportedAssetError(ValueError):
    """Raised when a platform does not publish the requested model asset."""


@dataclass(frozen=True)
class FamilySpec:
    """Describe the assets published for one model family on one platform.

    Attributes:
        family: Canonical family name, for example `"yolov8"`.
        token: Prefix of the published filename, for example `"yolov5nu"`.
        tasks: Tasks the platform publishes for this family.
        sizes: Model scales the platform publishes for this family.
        default_size: Scale used when none is requested.
        task_sizes: Per-task scale restrictions that narrow `sizes`.
        size_platforms: Per-scale platform restrictions. A scale listed here is
            only published on the named platform keys.
        notes: Human-readable caveats surfaced in documentation.
    """

    family: str
    token: str
    tasks: Tuple[str, ...]
    sizes: Tuple[str, ...]
    default_size: str
    task_sizes: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    size_platforms: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    notes: str = ""


def _spec(family: str,
          tasks: Tuple[str, ...],
          sizes: Tuple[str, ...],
          default_size: str,
          task_sizes: Optional[Dict[str, Tuple[str, ...]]] = None,
          size_platforms: Optional[Dict[str, Tuple[str, ...]]] = None,
          notes: str = "") -> FamilySpec:
    """Build a `FamilySpec`, deriving the published filename token.

    Args:
        family: Canonical family name.
        tasks: Tasks the platform publishes for this family.
        sizes: Model scales the platform publishes for this family.
        default_size: Scale used when none is requested.
        task_sizes: Optional per-task scale restrictions.
        size_platforms: Optional per-scale platform restrictions.
        notes: Optional human-readable caveat.

    Returns:
        The constructed `FamilySpec`.
    """
    # YOLOv5u publishes a `u` suffix directly after the scale letter, so it is
    # part of the filename token rather than a separate segment.
    token = "yolov5" if family == "yolov5u" else family
    return FamilySpec(
        family=family,
        token=token,
        tasks=tasks,
        sizes=sizes,
        default_size=default_size,
        task_sizes=task_sizes or {},
        size_platforms=size_platforms or {},
        notes=notes,
    )


_COMMON_SMALL_TO_LARGE = ("n", "s", "m", "l", "x")


_YOLOV9_SIZES = ("t", "s", "m", "c", "e")


X5_FAMILIES: Dict[str, FamilySpec] = {
    "yolo26": _spec("yolo26", SUPPORTED_TASKS, _COMMON_SMALL_TO_LARGE, "n"),
    "yolov5u": _spec("yolov5u", (TASK_DETECT,), _COMMON_SMALL_TO_LARGE, "n"),
    "yolov8": _spec("yolov8", (TASK_DETECT, TASK_SEG, TASK_POSE, TASK_CLS),
                    _COMMON_SMALL_TO_LARGE, "n"),
    "yolov9": _spec("yolov9", (TASK_DETECT, TASK_SEG), _YOLOV9_SIZES, "t",
                    task_sizes={TASK_SEG: ("c", "e")}),
    "yolov10": _spec("yolov10", (TASK_DETECT,), ("n", "s", "m", "b", "l", "x"), "n",
                     notes="X5 retains DFL + NMS."),
    "yolo11": _spec("yolo11", (TASK_DETECT, TASK_SEG, TASK_POSE, TASK_CLS),
                    _COMMON_SMALL_TO_LARGE, "n"),
    "yolo12": _spec("yolo12", (TASK_DETECT,), _COMMON_SMALL_TO_LARGE, "n"),
    "yolov13": _spec("yolov13", (TASK_DETECT,), ("n", "s", "l", "x"), "n"),
}


S_FAMILIES: Dict[str, FamilySpec] = {
    "yolo26": _spec("yolo26", SUPPORTED_TASKS, _COMMON_SMALL_TO_LARGE, "n"),
    "yolov5u": _spec("yolov5u", (TASK_DETECT,), _COMMON_SMALL_TO_LARGE, "n"),
    "yolov8": _spec("yolov8", (TASK_DETECT, TASK_SEG, TASK_POSE, TASK_CLS),
                    _COMMON_SMALL_TO_LARGE, "n"),
    "yolov9": _spec("yolov9", (TASK_DETECT, TASK_SEG), _YOLOV9_SIZES, "s",
                    task_sizes={TASK_SEG: ("c", "e")},
                    size_platforms={"t": ("s100", "s100p")},
                    notes="YOLOv9 DFL segmentation is available on S100/S100P. Direct LTRB also supports S600."),
    "yolov10": _spec("yolov10", (TASK_DETECT,), ("n", "s", "m", "b", "l", "x"), "n",
                     notes="YOLOv10 is NMS-free."),
    "yolo11": _spec("yolo11", (TASK_DETECT, TASK_SEG, TASK_POSE, TASK_CLS),
                    _COMMON_SMALL_TO_LARGE, "n"),
    "yolo12": _spec("yolo12", (TASK_DETECT,), _COMMON_SMALL_TO_LARGE, "n"),
}


CLASSIFICATION_LOW_RESOLUTION_FAMILIES = frozenset({"yolo26"})


CLASSIFICATION_LOW_RESOLUTION_TARGETS = frozenset({"s600"})


DEFAULT_RESOLUTION = "640x640"


def family_registry(profile: PlatformProfile) -> Dict[str, FamilySpec]:
    """Return the family registry of a platform.

    Args:
        profile: Platform whose published families are requested.

    Returns:
        A mapping of canonical family name to `FamilySpec`.
    """
    return X5_FAMILIES if profile.family == "x5" else S_FAMILIES


def available_families(profile: PlatformProfile) -> Tuple[str, ...]:
    """Return the family names a platform publishes.

    Args:
        profile: Platform whose families are requested.

    Returns:
        A tuple of canonical family names, in display order.
    """
    return tuple(family_registry(profile))


def classification_resolution(profile: PlatformProfile, family: str) -> str:
    """Return the compatibility filename resolution token of one family.

    Args:
        profile: Platform that publishes the classification artifacts.
        family: Model family name.

    Returns:
        A resolution string such as `"640x640"` or `"224x224"`.
    """
    if family in CLASSIFICATION_LOW_RESOLUTION_FAMILIES or profile.key in CLASSIFICATION_LOW_RESOLUTION_TARGETS:
        return "224x224"
    return DEFAULT_RESOLUTION


def asset_resolution(profile: PlatformProfile, family: str, task: str) -> str:
    """Return the filename resolution token, not observed runtime geometry.

    Args:
        profile: Platform that publishes the asset.
        family: Model family name.
        task: Task name.

    Returns:
        A resolution string embedded in the published filename.
    """
    if task == TASK_CLS:
        return classification_resolution(profile, family)
    return DEFAULT_RESOLUTION


def resolve_size(profile: PlatformProfile,
                 family: str,
                 task: str,
                 size: Optional[str] = None) -> str:
    """Validate and default the model scale of an asset.

    Args:
        profile: Platform that publishes the asset.
        family: Model family name.
        task: Task name.
        size: Requested model scale, or `None` to use the family default.

    Returns:
        The validated model scale.

    Raises:
        UnsupportedAssetError: If the family, task or scale is not published
            by the platform.
    """
    spec = _require_family(profile, family)
    if task not in spec.tasks:
        raise UnsupportedAssetError(
            f"{profile.key} does not publish {family} for task {task!r}. "
            f"Published tasks: {', '.join(spec.tasks)}.")
    if profile.key == "s600" and family == "yolov9" and task == TASK_SEG:
        raise UnsupportedAssetError(
            "S600 publishes no legacy DFL YOLOv9 segmentation asset; "
            "use --direct-ltrb for the published YOLOv9c/e segmentation models.")
    allowed = spec.task_sizes.get(task, spec.sizes)
    chosen = (size or (spec.default_size if spec.default_size in allowed else allowed[0])).strip().lower()
    if chosen not in allowed:
        raise UnsupportedAssetError(
            f"{profile.key} does not publish {family} size {chosen!r} for task "
            f"{task!r}. Published sizes: {', '.join(allowed)}.")
    restricted = spec.size_platforms.get(chosen)
    if restricted is not None and profile.key not in restricted:
        raise UnsupportedAssetError(
            f"{profile.key} does not publish {family} size {chosen!r}. "
            f"Published on: {', '.join(restricted)}.")
    return chosen


def _require_family(profile: PlatformProfile, family: str) -> FamilySpec:
    """Look up a family in a platform registry.

    Args:
        profile: Platform that publishes the family.
        family: Requested family name.

    Returns:
        The matching `FamilySpec`.

    Raises:
        UnsupportedAssetError: If the platform publishes no such family.
    """
    registry = family_registry(profile)
    spec = registry.get((family or "").strip().lower())
    if spec is None:
        raise UnsupportedAssetError(
            f"{profile.key} publishes no {family!r} family. Published families: "
            f"{', '.join(registry)}.")
    return spec


def model_filename(profile: PlatformProfile,
                   family: str,
                   task: str,
                   size: Optional[str] = None) -> str:
    """Build the existing manifest filename, including compatibility identities.

    Args:
        profile: Platform that publishes the asset.
        family: Model family name.
        task: Task name.
        size: Model scale, or `None` to use the family default.

    Returns:
        The published filename, for example
        `yolo11n_detect_bayese_640x640_nv12.bin`.

    Raises:
        UnsupportedAssetError: If the platform publishes no such asset.
    """
    spec = _require_family(profile, family)
    scale = resolve_size(profile, family, task, size)
    token = f"{spec.token}{scale}u" if spec.family == "yolov5u" else f"{spec.token}{scale}"
    resolution = asset_resolution(profile, family, task)
    return (f"{token}_{TASK_TOKENS[task]}_{profile.model_suffix}_"
            f"{resolution}_nv12{profile.model_format}")


def model_url(profile: PlatformProfile,
              family: str,
              task: str,
              size: Optional[str] = None) -> str:
    """Build the download URL of a model asset.

    Args:
        profile: Platform that publishes the asset.
        family: Model family name.
        task: Task name.
        size: Model scale, or `None` to use the family default.

    Returns:
        The absolute download URL.

    Raises:
        UnsupportedAssetError: If the platform publishes no such asset.
    """
    asset = manifest_asset(profile, family, task, size)
    if not asset.url:
        raise UnsupportedAssetError(f'No download URL recorded for {asset.reference}.')
    return asset.url


def direct_ltrb_manifest_asset(profile: PlatformProfile,
                               size: Optional[str] = None):
    """Resolve a published direct-LTRB YOLOv9c/e segmentation manifest asset."""
    from utils.py_utils.assets import resolve_asset
    chosen = (size or "c").strip().lower()
    if chosen not in ("c", "e"):
        raise UnsupportedAssetError(
            f"Direct-LTRB YOLOv9 segmentation supports sizes c and e, got {chosen!r}.")
    filename = f"{profile.key}/yolov9{chosen}-seg{profile.model_format}"
    try:
        return resolve_asset(f"{profile.family}:ultralytics_yolo:{filename}")
    except ValueError as exc:
        raise UnsupportedAssetError(str(exc)) from exc


def direct_ltrb_model_path(model_root: str,
                           profile: PlatformProfile,
                           size: Optional[str] = None) -> str:
    """Return the canonical local path for a direct-LTRB YOLOv9c/e segmentation model."""
    chosen = (size or "c").strip().lower()
    if chosen not in ("c", "e"):
        raise UnsupportedAssetError(
            f"Direct-LTRB YOLOv9 segmentation supports sizes c and e, got {chosen!r}.")
    return os.path.join(model_root, profile.key, f"yolov9{chosen}-seg{profile.model_format}")


def manifest_asset(profile: PlatformProfile, family: str, task: str,
                   size: Optional[str] = None):
    """Read the published record selected by the existing finite family policy.

    Filenames remain compatibility selections; URLs and publisher hashes have
    one authority in the existing platform manifest.
    """
    from utils.py_utils.assets import resolve_asset
    filename = model_filename(profile, family, task, size)
    if profile.model_subdir:
        filename = profile.model_subdir + '/' + filename
    sample = 'ultralytics_yolo26' if family == 'yolo26' else 'ultralytics_yolo'
    try:
        return resolve_asset(f'{profile.family}:{sample}:{filename}')
    except ValueError as exc:
        raise UnsupportedAssetError(str(exc)) from exc


def model_path(model_root: str,
               profile: PlatformProfile,
               family: str,
               task: str,
               size: Optional[str] = None) -> str:
    """Build the local filesystem path of a model asset.

    Args:
        model_root: The sample `model/` directory.
        profile: Platform that publishes the asset.
        family: Model family name.
        task: Task name.
        size: Model scale, or `None` to use the family default.

    Returns:
        The absolute or relative path the asset is stored at.

    Raises:
        UnsupportedAssetError: If the platform publishes no such asset.
    """

    filename = model_filename(profile, family, task, size)
    return os.path.join(model_directory(model_root, profile), filename)


def is_nms_free(profile: PlatformProfile, family: str) -> bool:
    """Report whether a family uses the NMS-free detection head.

    Args:
        profile: Platform that publishes the family.
        family: Model family name.

    Returns:
        True for S-series YOLOv10 only; X5 retains its NMS decoder.

    Raises:
        UnsupportedAssetError: If the platform publishes no such family.
    """
    return profile.family == "s" and _require_family(profile, family).family == "yolov10"


def family_from_filename(profile: PlatformProfile,
                         filename: str) -> Optional[str]:
    """Identify the model family a published asset filename belongs to.

    Published asset names start with the family token followed by the model
    scale, for example `yolo11n_detect_bayese_640x640_nv12.bin`. The token is
    matched against the registry of the selected platform, longest token first
    so that `yolov10` is not mistaken for `yolov1`.

    Args:
        profile: Platform whose published names are matched.
        filename: File name, with or without a directory part.

    Returns:
        The canonical family name, or `None` when the name matches no family
        the platform publishes.
    """

    base = os.path.basename(filename or "").lower()
    for family, spec in sorted(family_registry(profile).items(),
                               key=lambda item: len(item[1].token),
                               reverse=True):
        if base.startswith(spec.token):
            return family
    return None


def family_listing(profile: PlatformProfile) -> List[Dict[str, object]]:
    """Summarise every asset a platform publishes.

    Args:
        profile: Platform whose assets are summarised.

    Returns:
        A list of dictionaries, one per published family, containing the
        family name, published tasks, published per-task sizes, the default
        size, and any caveat. Used by `--list-models` and by the tests.
    """
    listing: List[Dict[str, object]] = []
    for name, spec in family_registry(profile).items():
        tasks = {}
        for task in spec.tasks:
            sizes = []
            for size in spec.task_sizes.get(task, spec.sizes):
                try:
                    resolve_size(profile, name, task, size)
                except UnsupportedAssetError:
                    continue
                sizes.append(size)
            if sizes:
                tasks[task] = sizes
        listing.append({
            "family": name,
            "tasks": tasks,
            "default_size": spec.default_size,
            "default_task": TASK_DETECT if TASK_DETECT in spec.tasks else spec.tasks[0],
            "notes": spec.notes,
        })
    return listing


#: Alias for :func:`model_path` used by plan resolution.
resolve_model_path = model_path


def _validate_task(profile, family, task):
    """Check registry support without importing inference dependencies."""
    spec = family_registry(profile).get(family)
    if spec is None or task not in spec.tasks:
        raise UnsupportedAssetError(f'{profile.key}/{family} does not support task {task}.')


def runtime_resize(profile, family, task):
    """Return the documented default resize policy for one family/task."""
    return 0 if family == 'yolo26' and task == 'cls' else default_resize_type(profile, task)


# ====================================================================
# Documented per-platform defaults.
# ====================================================================

def default_resize_type(profile: PlatformProfile, task: str) -> int:
    """Return the platform's documented default resize policy for a task.

    The two published trees resized classification inputs differently: the X5
    tree ran classification with letterbox resizing, the S tree with a direct
    stretch. Detection, segmentation and pose used letterbox resizing on both.

    Args:
        profile: Platform supplying the default.
        task: Task name.

    Returns:
        `0` for stretch resize, `1` for letterbox resize.
    """
    return profile.cls_resize_type if task == TASK_CLS else 1


def default_nms_thres(profile: PlatformProfile, task: str) -> Optional[float]:
    """Return the platform's documented default NMS threshold for a task.

    Args:
        profile: Platform supplying the default.
        task: Task name.

    Returns:
        The IoU threshold, or `None` for tasks that do not run NMS.
    """
    if task == TASK_CLS:
        return None
    return profile.nms_thres


def list_available_assets(profile: PlatformProfile) -> List[Asset]:
    """List registered task variants and direct-LTRB segmentation for a board.

    Args:
        profile: Target board whose family and size policy selects the assets.

    Returns:
        Manifest records in listing order, including the two YOLOv9 variants.
    """
    records = [direct_ltrb_manifest_asset(profile, size) for size in ("c", "e")]
    for entry in family_listing(profile):
        for task, sizes in entry["tasks"].items():
            records.extend(manifest_asset(profile, entry["family"], task, size) for size in sizes)
    return records


# Bundle metadata is sufficient to choose a task before runtime construction.
_TASKS = {'detect': 'detect', 'segment': 'seg', 'pose': 'pose', 'obb': 'obb', 'classify': 'cls'}


@dataclass(frozen=True)
class RdkBundleInfo:
    """Validated export metadata and local paths, independent of the board SDK."""

    bin_path: Path
    tail_path: Optional[Path]
    source_task: str
    imgsz: Tuple[int, int]
    names: Tuple[str, ...]
    nms: Optional[bool]
    kpt_shape: Optional[Tuple[int, int]]

    @property
    def task(self) -> str:
        """Return the corresponding sample task."""
        return _TASKS[self.source_task]

    @property
    def classes(self) -> int:
        """Return the class count used for label validation and raw decoding."""
        return len(self.names)


def is_rdk_bundle_path(path) -> bool:
    """Recognize a bundle candidate, including incomplete export directories.

    Args:
        path: CLI model path or None.

    Returns:
        Whether to validate this path as an export before native model dispatch.
    """
    if not path:
        return False
    path = Path(path)
    return (path.name == 'metadata.yaml' or path.name.endswith('_rdk_model')
            or (path.suffix == '.bin' and (path.parent / 'metadata.yaml').is_file())
            or (path.is_dir() and (path / 'metadata.yaml').is_file()))


def _pair(value, key):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int or v <= 0 for v in value)):
        raise UnsupportedAssetError(f'Expected two positive integers for {key}.')
    return tuple(value)


def inspect_rdk_bundle(path) -> RdkBundleInfo:
    """Validate local export files without constructing either runtime.

    Args:
        path: Bundle directory, its metadata.yaml or a specific .bin inside it.

    Returns:
        Ordered class names, geometry, task and decoding mode.

    Raises:
        UnsupportedAssetError: For missing files or ambiguous export contracts.
    """
    path = Path(path)
    explicit_bin = path.suffix == '.bin' and not path.is_dir()
    root = path.parent if explicit_bin or path.name == 'metadata.yaml' else path
    if explicit_bin and not path.is_file():
        raise UnsupportedAssetError(f'Missing .bin file: {path}')
    try:
        import yaml
    except ImportError as exc:
        raise UnsupportedAssetError('Install PyYAML to read metadata.yaml.') from exc
    try:
        data = yaml.safe_load((root / 'metadata.yaml').read_text(encoding='utf-8'))
        bins = [path] if explicit_bin else [p for p in root.glob('*.bin') if p.is_file()]
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise UnsupportedAssetError(f'Cannot read metadata.yaml: {exc}') from exc
    if not isinstance(data, dict):
        raise UnsupportedAssetError('Expected a mapping in metadata.yaml.')
    task = data.get('task')
    if not isinstance(task, str) or task not in _TASKS:
        raise UnsupportedAssetError(f'Unsupported Ultralytics RDK task: {task!r}')
    if len(bins) != 1:
        raise UnsupportedAssetError(f'Expected exactly one .bin in {root}.')
    tail = root / 'tail.onnx'
    if task != 'classify' and not tail.is_file():
        raise UnsupportedAssetError(f'Missing tail.onnx for {task}: {tail}')
    if task == 'classify' and tail.exists():
        raise UnsupportedAssetError('Classification requires a standalone .bin without tail.onnx.')
    size = data.get('imgsz')
    size = _pair([size, size] if type(size) is int else size, 'imgsz')
    if any(v % 2 for v in size):
        raise UnsupportedAssetError('NV12 requires even imgsz dimensions.')
    names = data.get('names')
    if isinstance(names, dict):
        if any(type(k) is not int for k in names) or set(names) != set(range(len(names))):
            raise UnsupportedAssetError('metadata.yaml names must have contiguous IDs from 0.')
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise UnsupportedAssetError('metadata.yaml requires nonempty class names.')
    args = data.get('args', {})
    if not isinstance(args, dict) or (args.get('nms') is not None and args['nms'] is not False):
        raise UnsupportedAssetError('Expected args.nms to be null (raw) or false (NMS-free).')
    # Recent RDK exports record the decode mode only at the top level.
    nms = args.get('nms')
    if 'end2end' in data:
        end2end = data['end2end']
        if type(end2end) is not bool:
            raise UnsupportedAssetError('Expected a boolean end2end in metadata.yaml.')
        if 'nms' in args and (nms is False) != end2end and task != 'classify':
            raise UnsupportedAssetError('Conflicting end2end and args.nms in metadata.yaml.')
        nms = False if end2end else None
    shape = None
    if task == 'pose' and 'kpt_shape' in data:
        shape = _pair(data['kpt_shape'], 'kpt_shape')
        if shape[1] not in (2, 3):
            raise UnsupportedAssetError('kpt_shape must use 2 or 3 coordinates.')
    return RdkBundleInfo(bins[0], None if task == 'classify' else tail, task, size,
                         tuple(names), nms, shape)


def select_manifest_reference(profile: PlatformProfile, args) -> None:
    """Resolve an official reference using the sample's finite task/size policy."""
    from utils.py_utils.assets import resolve_asset
    try:
        record = resolve_asset(args.asset_id)
    except ValueError as exc:
        raise UnsupportedAssetError(str(exc)) from exc
    if record.group != profile.family or record.sample_id not in ('ultralytics_yolo', 'ultralytics_yolo26'):
        raise UnsupportedAssetError('Asset reference does not belong to this target and Sample.')
    candidates = []
    for entry in family_listing(profile):
        for size in entry['tasks'].get(args.task, ()):
            candidate = manifest_asset(profile, entry['family'], args.task, size)
            if candidate.reference == record.reference:
                candidates.append((entry['family'], size))
    if len(candidates) != 1:
        raise UnsupportedAssetError('Asset reference is not registered for the selected target/task.')
    family, size = candidates[0]
    if (args.family and args.family != family) or (args.model_size and args.model_size != size):
        raise UnsupportedAssetError('Asset reference conflicts with family or model size.')
    args.family, args.model_size = family, size


def describe_plan(profile: PlatformProfile, args) -> dict:
    """Resolve the model asset a set of arguments selects.

    Args:
        profile: Selected platform.
        args: Parsed command-line arguments.

    Returns:
        A dictionary with the resolved filename, local path, download URL and
        whether the artifact is already present. When `--model-path` was given
        the URL is `None`, because an explicit path is never downloaded.

    Raises:
        UnsupportedAssetError: If the platform publishes no such asset.
    """
    bundle_path = False
    if args.model_path:
        bundle_path = is_rdk_bundle_path(args.model_path)
        if os.path.isdir(args.model_path) and not bundle_path:
            raise UnsupportedAssetError('Expected metadata.yaml in the RDK bundle directory.')

    if bundle_path:
        if profile.key != 'x5':
            raise UnsupportedAssetError('Ultralytics format="rdk" supports RDK X5 only.')
        if args.direct_ltrb or args.asset_id:
            raise UnsupportedAssetError('RDK bundles conflict with --direct-ltrb and --asset-id.')
        info = inspect_rdk_bundle(args.model_path)
        if not getattr(args, '_task_explicit', True):
            args.task = info.task
        elif args.task != info.task:
            raise UnsupportedAssetError(f'Bundle task {info.source_task} requires --task {info.task}.')
        if args.input_shape not in (None, info.imgsz) or args.classes_num not in (None, info.classes):
            raise UnsupportedAssetError('--input-shape or --classes-num conflicts with metadata.yaml.')
        args.bundle_info = info
        if args.resize_type is None:
            args.resize_type = default_resize_type(profile, args.task)
        return dict(bundle=info, filename=info.bin_path.name, path=str(info.bin_path),
                    explicit=True, present=True, url=None, asset_reference=None)
    if getattr(args, 'direct_ltrb', False):
        if (args.family != 'yolov9' or args.task != 'seg'
                or args.asset_id or args.download or args.model_size not in (None, 'c', 'e')):
            raise UnsupportedAssetError(
                "--direct-ltrb requires --family yolov9 --task seg (size c or e) without --asset-id or --download")
        if (args.input_shape not in (None, (640, 640)) or args.classes_num not in (None, 80)
                or args.mc != 32 or args.reg != 16 or args.strides != [8, 16, 32]
                or args.resize_type not in (None, 1)):
            raise UnsupportedAssetError("YOLOv9 direct segmentation requires 640x640 COCO letterbox and 32 coefficients")
        args.input_shape = (640, 640)
        args.resize_type = 1
        if args.nms_thres is None:
            args.nms_thres = 0.7
        if not args.model_path:
            size = args.model_size or 'c'
            asset = direct_ltrb_manifest_asset(profile, size)
            path = direct_ltrb_model_path(_MODEL_DIR, profile, size)
            return {
                "asset_reference": asset.reference,
                "filename": os.path.basename(path),
                "path": path,
                "url": asset.url,
                "present": os.path.exists(path),
                "explicit": False,
            }
    if args.asset_id:
        select_manifest_reference(profile, args)
    inferred = family_from_filename(profile, args.model_path) if args.model_path else None
    if args.family and inferred and args.family != inferred:
        raise UnsupportedAssetError("--family conflicts with --model-path filename.")
    args.family = args.family or inferred or DEFAULT_FAMILY
    _validate_task(profile, args.family, args.task)
    if args.model_path:
        return {
            "asset_reference": args.asset_id,
            "filename": os.path.basename(args.model_path),
            "path": args.model_path,
            "url": None,
            "present": os.path.exists(args.model_path),
            "explicit": True,
        }
    filename = model_filename(
        profile, args.family, args.task, args.model_size)
    path = resolve_model_path(
        _MODEL_DIR, profile, args.family, args.task, args.model_size)
    return {
        "asset_reference": manifest_asset(profile, args.family, args.task, args.model_size).reference,
        "filename": filename,
        "path": path,
        "url": model_url(profile, args.family, args.task, args.model_size),
        "present": os.path.exists(path),
        "explicit": False,
    }


# Logical roles describe outputs independently of physical SDK tensors.
class BindingError(ValueError):
    """Raised when an artifact cannot be safely bound to the task."""


def _role_key(kind: str, stride: int) -> str:
    return f"{str(kind).lower()}_{int(stride)}"


def _normalise_roles(roles: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Copy the reviewed flat semantic-role map without guessing spellings."""
    if not roles:
        return {}
    result: Dict[str, str] = {}
    for key, value in roles.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise BindingError("Detection output_roles must map string roles to string tensor names.")
        result[key] = value
    return result


@dataclass(frozen=True, init=False)
class DFLDetectionContract:
    """Logical DFL detection semantics for the source-supported YOLO heads.

    ``output_roles`` maps semantic role names such as ``cls_8`` and ``box_8``
    to physical runtime names.  Role names are intentionally exact: an alias
    or nested shorthand is rejected instead of being interpreted as a new
    protocol.
    """

    task: str
    classes: int
    reg_bins: int
    strides: Tuple[int, ...]
    classification: str
    box_distribution: str
    nms: str
    input_roles: Mapping[str, str]
    output_roles: Mapping[str, str]
    output_layouts: Mapping[str, str]

    def __init__(self,
                 classes: int = 80,
                 reg_bins: int = 16,
                 strides: Sequence[int] = (8, 16, 32),
                 classification: str = "logits",
                 box_distribution: str = "logits",
                 nms: str = "classwise",
                 input_roles: Optional[Mapping[str, str]] = None,
                 output_roles: Optional[Mapping[str, str]] = None,
                 output_layouts: Optional[Mapping[str, str]] = None,
                 task: str = "detect") -> None:
        """Validate the class and box distributions for each DFL scale.

        Args:
            classes: Number of class channels per anchor.
            reg_bins: Distribution bins for each box edge.
            strides: Feature strides in input pixels, one per scale.
            classification: Representation of the class scores.
            box_distribution: Representation of the per-edge DFL bins.
            nms: Suppression policy applied after decoding.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
            task: Task that consumes the bound heads.
        """
        classes = int(classes)
        reg_bins = int(reg_bins)
        strides = tuple(int(stride) for stride in strides)
        if classes <= 0:
            raise BindingError("DFL contract classes must be positive.")
        if reg_bins <= 0:
            raise BindingError("DFL contract reg_bins must be positive.")
        if not strides or any(stride <= 0 for stride in strides) or len(set(strides)) != len(strides):
            raise BindingError("DFL contract strides must be distinct positive values.")
        classification = str(classification).lower()
        box_distribution = str(box_distribution).lower()
        nms = str(nms).lower()
        if classification not in {"logits", "probabilities"}:
            raise BindingError("classification must be 'logits' or 'probabilities'.")
        if box_distribution not in {"logits", "probabilities"}:
            raise BindingError("box_distribution must be 'logits' or 'probabilities'.")
        if nms not in {"none", "classwise", "agnostic"}:
            raise BindingError("nms must be 'none', 'classwise', or 'agnostic'.")
        object.__setattr__(self, "task", str(task))
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "reg_bins", reg_bins)
        object.__setattr__(self, "strides", strides)
        object.__setattr__(self, "classification", classification)
        object.__setattr__(self, "box_distribution", box_distribution)
        object.__setattr__(self, "nms", nms)
        object.__setattr__(self, "input_roles", {
            str(key): str(value) for key, value in (input_roles or {}).items()
        })
        object.__setattr__(self, "output_roles", _normalise_roles(output_roles))
        layouts = output_layouts or {
            _role_key(kind, stride): "NHWC"
            for stride in strides
            for kind in ("cls", "box")
        }
        object.__setattr__(self, "output_layouts", {
            str(key): str(value) for key, value in layouts.items()
        })

    @property
    def required_roles(self) -> Tuple[str, ...]:
        return tuple(role for stride in self.strides
                     for role in (_role_key("cls", stride), _role_key("box", stride)))


@dataclass(frozen=True, init=False)
class DFLPoseContract(DFLDetectionContract):
    """Single-person-class DFL pose heads with 17 COCO (x,y,logit) triplets."""

    nkpt: int

    def __init__(self, reg_bins=16, strides=(8, 16, 32), nkpt=17,
                 input_roles=None, output_roles=None, output_layouts=None):
        """Bind the three COCO pose scales to 17 keypoints per person.

        Args:
            reg_bins: Distribution bins for each box edge.
            strides: Feature strides in input pixels, one per scale.
            nkpt: Number of COCO keypoints, fixed at 17.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
        """
        if int(reg_bins) != 16 or tuple(strides) != (8, 16, 32) or int(nkpt) != 17:
            raise BindingError("DFL pose requires 16 bins, strides 8/16/32 and 17 COCO keypoints.")
        super().__init__(classes=1, reg_bins=reg_bins, strides=strides, task="pose",
                         input_roles=input_roles, output_roles=output_roles,
                         output_layouts=output_layouts)
        object.__setattr__(self, "nkpt", int(nkpt))

    @property
    def required_roles(self):
        return tuple(_role_key(kind, stride) for stride in self.strides
                     for kind in ("cls", "box", "kpts"))


@dataclass(frozen=True, init=False)
class DFLSegmentationContract(DFLDetectionContract):
    """Source YOLOv8/9/11 DFL heads plus 32 mask coefficients and stride-4 prototypes.

    Head tensors are NHWC. Prototypes may be NHWC or NCHW; quantization
    is not implemented here: outputs must already be floating. Ambiguous shapes need an
    explicit reviewed output_roles map, never runtime enumeration order.
    """

    mces_num: int

    def __init__(self, classes=80, reg_bins=16, strides=(8, 16, 32),
                 mces_num=32, input_roles=None, output_roles=None,
                 output_layouts=None):
        """Validate the DFL pyramid and 32 mask coefficients per anchor.

        Args:
            classes: Number of class channels per anchor.
            reg_bins: Distribution bins for each box edge.
            strides: Feature strides in input pixels, one per scale.
            mces_num: Mask coefficients per anchor, fixed at 32.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
        """
        if int(reg_bins) != 16 or tuple(strides) != (8, 16, 32) or int(mces_num) != 32:
            raise BindingError("DFL segmentation requires 16 bins, strides 8/16/32 and 32 mask coefficients.")
        super().__init__(classes=classes, reg_bins=reg_bins, strides=strides,
                         task="segment", input_roles=input_roles, output_roles=output_roles,
                         output_layouts=output_layouts)
        object.__setattr__(self, "mces_num", int(mces_num))

    @property
    def required_roles(self):
        return tuple(_role_key(kind, stride) for stride in self.strides
                     for kind in ("cls", "box", "mces")) + ("protos",)


@dataclass(frozen=True, init=False)
class LTRBDetectionContract:
    """Logical direct-offset semantics for the reviewed YOLO26 detect head.

    YOLO26 exposes one class-logit tensor and one four-channel LTRB tensor at
    each stride.  The contract intentionally has no DFL-bin or quantization
    setting: the observed artifacts are floating point tensors whose box
    values are already direct grid-cell distances.
    """

    task: str
    classes: int
    strides: Tuple[int, ...]
    classification: str
    box_encoding: str
    nms: str
    input_roles: Mapping[str, str]
    output_roles: Mapping[str, str]
    output_layouts: Mapping[str, str]

    def __init__(self,
                 classes: int = 80,
                 strides: Sequence[int] = (8, 16, 32),
                 classification: str = "logits",
                 box_encoding: str = "ltrb",
                 nms: str = "classwise",
                 input_roles: Optional[Mapping[str, str]] = None,
                 output_roles: Optional[Mapping[str, str]] = None,
                 output_layouts: Optional[Mapping[str, str]] = None,
                 task: str = "detect") -> None:
        """Define the direct box distances and class logits for YOLO26.

        Args:
            classes: Number of class channels per anchor.
            strides: Feature strides in input pixels, one per scale.
            classification: Representation of the class scores.
            box_encoding: Distance order, fixed to left, top, right, bottom.
            nms: Suppression policy applied after decoding.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
            task: Task that consumes the bound heads.
        """
        classes = int(classes)
        strides = tuple(int(stride) for stride in strides)
        classification = str(classification).lower()
        box_encoding = str(box_encoding).lower()
        nms = str(nms).lower()
        task = str(task).lower()
        if classes <= 0:
            raise BindingError("LTRB contract classes must be positive.")
        if not strides or any(stride <= 0 for stride in strides) or len(set(strides)) != len(strides):
            raise BindingError("LTRB contract strides must be distinct positive values.")
        if strides != (8, 16, 32) and (
                type(self) is not LTRBDetectionContract or
                strides not in ((16, 32), (8, 16, 32, 64))):
            raise BindingError("Unsupported LTRB stride pyramid.")
        if classification != "logits":
            raise BindingError("LTRB classification must be 'logits'.")
        if box_encoding != "ltrb":
            raise BindingError("LTRB box_encoding must be 'ltrb'.")
        if nms != "classwise":
            raise BindingError("LTRB NMS must be 'classwise'.")
        if task != "detect":
            raise BindingError("LTRB contract task must be 'detect'.")
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "strides", strides)
        object.__setattr__(self, "classification", classification)
        object.__setattr__(self, "box_encoding", box_encoding)
        object.__setattr__(self, "nms", nms)
        object.__setattr__(self, "input_roles", {
            str(key): str(value) for key, value in (input_roles or {}).items()
        })
        object.__setattr__(self, "output_roles", _normalise_roles(output_roles))
        layouts = output_layouts or {
            _role_key(kind, stride): "NHWC"
            for stride in strides
            for kind in ("cls", "box")
        }
        object.__setattr__(self, "output_layouts", {
            str(key): str(value) for key, value in layouts.items()
        })

    @property
    def box_channels(self) -> int:
        return 4

    @property
    def protocol(self) -> str:
        return "LTRB"

    @property
    def required_roles(self) -> Tuple[str, ...]:
        return tuple(role for stride in self.strides
                     for role in (_role_key("cls", stride), _role_key("box", stride)))


@dataclass(frozen=True, init=False)
class LTRBPoseContract(LTRBDetectionContract):
    """YOLO26: direct LTRB distances and COCO-17 grid-relative (x,y,logit)."""

    nkpt: int

    def __init__(self, strides=(8, 16, 32), input_roles=None,
                 output_roles=None, output_layouts=None):
        """Extend direct box regression with 17 keypoint triplets.

        Args:
            strides: Feature strides in input pixels, one per scale.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
        """
        super().__init__(classes=1, strides=strides, input_roles=input_roles,
                         output_roles=output_roles, output_layouts=output_layouts)
        object.__setattr__(self, "task", "pose")
        object.__setattr__(self, "nkpt", 17)

    @property
    def required_roles(self):
        return tuple(_role_key(kind, stride) for stride in self.strides
                     for kind in ("cls", "box", "kpts"))


@dataclass(frozen=True, init=False)
class LTRBSegmentationContract(LTRBDetectionContract):
    """YOLO26 direct LTRB heads with 32 coefficients and stride-4 prototypes."""

    mces_num: int

    def __init__(self, classes=80, strides=(8, 16, 32), input_roles=None,
                 output_roles=None, output_layouts=None):
        """Pair direct boxes with 32 mask coefficients and prototypes.

        Args:
            classes: Number of class channels per anchor.
            strides: Feature strides in input pixels, one per scale.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
        """
        super().__init__(classes=classes, strides=strides, input_roles=input_roles,
                         output_roles=output_roles, output_layouts=output_layouts)
        object.__setattr__(self, "task", "segment")
        object.__setattr__(self, "mces_num", 32)

    @property
    def required_roles(self):
        return tuple(_role_key(kind, stride) for stride in self.strides
                     for kind in ("cls", "box", "mces")) + ("protos",)


@dataclass(frozen=True, init=False)
class LTRBOBBContract(LTRBDetectionContract):
    """YOLO26 direct rotated distances plus one angle in radians per anchor."""

    def __init__(self, classes=15, strides=(8, 16, 32), input_roles=None,
                 output_roles=None, output_layouts=None):
        """Pair direct box distances with one angle per anchor.

        Args:
            classes: Number of class channels per anchor.
            strides: Feature strides in input pixels, one per scale.
            input_roles: Optional mapping of input roles to tensor names.
            output_roles: Optional mapping of semantic roles to output names.
            output_layouts: Optional tensor layout overrides keyed by role.
        """
        super().__init__(classes=classes, strides=strides, input_roles=input_roles,
                         output_roles=output_roles, output_layouts=output_layouts)
        object.__setattr__(self, "task", "obb")

    @property
    def required_roles(self):
        return tuple(_role_key(kind, stride) for stride in self.strides
                     for kind in ("cls", "box", "angle"))


@dataclass(frozen=True)
class ClassificationContract:
    """One floating logit vector; singleton physical axes carry no extra samples."""

    classes: int = 1000
    task: str = "classify"
    input_roles: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.classes, bool) or not isinstance(self.classes, int) or self.classes < 2:
            raise BindingError("Classification classes must be an integer greater than one.")
        if self.task != "classify":
            raise BindingError("ClassificationContract task must be 'classify'.")


@dataclass(frozen=True)
class ModelSelection:
    """Read-only selection passed from an entrypoint to the runner factory."""

    model_path: str
    target: Optional[str] = None
    task: str = "detect"
    contract: Optional[Any] = None
    input_shape: Optional[Tuple[int, int]] = None
    family: Optional[str] = None
    artifact_id: Optional[str] = None
    platform: Any = None

    def __post_init__(self) -> None:
        if not self.model_path:
            raise BindingError("model_path is required for a model selection.")
        if self.input_shape is not None:
            if len(self.input_shape) != 2 or any(int(value) <= 0 for value in self.input_shape):
                raise BindingError("input_shape must contain positive (height, width).")
            object.__setattr__(self, "input_shape", (int(self.input_shape[0]),
                                                       int(self.input_shape[1])))
        if self.contract is not None:
            if getattr(self.contract, "task", None) == "classify":
                if not all(hasattr(self.contract, name) for name in ("classes", "input_roles")):
                    raise BindingError("Classification contract requires classes and input_roles.")
                return
            required = ("classes", "strides", "required_roles")
            if getattr(self.contract, "box_encoding", None) == "ltrb":
                required += ("box_channels",)
            else:
                required += ("reg_bins",)
            if not all(hasattr(self.contract, name) for name in required):
                raise BindingError(
                    "selection.contract does not expose the selected detection protocol fields.")

    @property
    def profile(self) -> Any:
        return self.platform if self.platform is not None else self.target


def default_dfl_contract(classes: int = 80,
                         reg_bins: int = 16,
                         strides: Sequence[int] = (8, 16, 32)) -> DFLDetectionContract:
    """Return source-supported DFL semantics without fabricating asset names."""
    return DFLDetectionContract(classes=classes, reg_bins=reg_bins, strides=strides)


def resolve_selection(model_path: str,
                      target: Optional[str] = None,
                      task: str = "detect",
                      contract: Optional[Any] = None,
                      input_shape: Optional[Sequence[int]] = None,
                      family: Optional[str] = None,
                      artifact_id: Optional[str] = None,
                      platform: Any = None) -> ModelSelection:
    """Resolve a local model selection without importing the SDK or networking."""
    if contract is None and task == "detect":
        contract = default_dfl_contract()
    shape = None if input_shape is None else (int(input_shape[0]), int(input_shape[1]))
    return ModelSelection(model_path=model_path, target=target, task=task,
                          contract=contract, input_shape=shape, family=family,
                          artifact_id=artifact_id, platform=platform)
