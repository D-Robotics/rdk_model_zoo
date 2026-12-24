# Copyright (c) 2025 D-Robotics Corporation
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

"""X5 Ultralytics RDK bundles with a packed NV12 graph and optional CPU tail."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .cli import PlatformProfile
    from .detect import PreparedDetection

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
    from .cli import UnsupportedAssetError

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
    from .cli import UnsupportedAssetError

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


@dataclass(frozen=True)
class RdkBundleConfig:
    """Configure one X5 bundle for single-image inference.

    Attributes:
        info (RdkBundleInfo): Required validated metadata and export paths.
        platform (PlatformProfile): Required profile with key "x5".
        resize_type (int): 1 for letterbox (default for all tasks), 0 for stretch.
        score_thres (float): Inclusive spatial score cutoff in [0, 1], default 0.25.
        nms_thres (float): Raw spatial NMS IoU threshold in [0, 1], default 0.70.
        topk (int): Positive maximum number of ranked classes, default 5.
        nkpt (int): Positive pose point count when kpt_shape is absent, default 17.

    Raises:
        UnsupportedAssetError: The platform is incompatible with X5 exports.
        ValueError: A resize mode, count or threshold is out of range.
    """

    info: RdkBundleInfo
    platform: PlatformProfile
    resize_type: int = 1
    score_thres: float = .25
    nms_thres: float = .70
    topk: int = 5
    nkpt: int = 17

    def __post_init__(self):
        from .cli import UnsupportedAssetError

        if self.platform.key != 'x5':
            raise UnsupportedAssetError('Ultralytics format="rdk" supports RDK X5 only.')
        if self.resize_type not in (0, 1) or self.topk <= 0 or self.nkpt <= 0:
            raise ValueError('Expected resize_type 0 or 1 and positive topk and nkpt.')
        if not (0 <= self.score_thres <= 1 and 0 <= self.nms_thres <= 1):
            raise ValueError('Score and NMS thresholds must be in [0, 1].')


def _load_tail(path):
    from .backend import BoardRuntimeUnavailableError

    try:
        import onnxruntime
    except ImportError as exc:
        raise BoardRuntimeUnavailableError('Install onnxruntime to execute tail.onnx.') from exc
    try:
        return onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    except Exception as exc:
        raise ValueError(f'Cannot load {path}: {exc}') from exc


def _resize(image, size, mode):
    import cv2
    from .detect import ImageTransform, resize_with_transform

    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not min(image.shape[:2])):
        raise ValueError('Expected a nonempty HxWx3 uint8 BGR image.')
    if mode == 0:
        return resize_with_transform(image, size, mode, interpolation=cv2.INTER_LINEAR)
    # Ultralytics rounds the unpadded extent. Native sample models truncate it.
    h, w = image.shape[:2]
    gain = min(size[0] / h, size[1] / w)
    rh, rw = max(1, round(h * gain)), max(1, round(w * gain))
    dh, dw = size[0] - rh, size[1] - rw
    left, top = dw // 2, dh // 2
    padding = (left, top, dw - left, dh - top)
    transform = ImageTransform((h, w), size, (rh, rw), padding, rw / w, rh / h)
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(resized, top, dh - top, left, dw - left,
                              cv2.BORDER_CONSTANT, value=(114,) * 3), transform


def _restore_mask_boxes(boxes, transform):
    """Restore xyxy coordinates once for both ROI slicing and drawing."""
    points = boxes.astype(np.float64).reshape(-1, 2)
    points -= transform.padding[:2]
    # Multiply before dividing so full content edges map exactly to image edges.
    extent = transform.original_size[::-1]
    points *= extent
    points /= transform.resized_size[::-1]
    points += transform.crop_offset
    return np.clip(points, 0, extent).reshape(-1, 4).astype(np.float32)


def _decode_masks(proto, coefficients, boxes, restored, transform):
    """Crop prototype probabilities before interpolation and return original-image ROIs."""
    import cv2
    from utils.py_utils import postprocess
    from .segment import _mask_probabilities

    _, mh, mw = proto.shape
    ih, iw = transform.model_size
    left, top, right, bottom = transform.padding
    mask_boxes = boxes * np.array([mw / iw, mh / ih] * 2, np.float32)
    probabilities = _mask_probabilities(proto.transpose(1, 2, 0), coefficients)
    masks = []
    for probability, box, roi in zip(probabilities, mask_boxes, restored):
        cropped = postprocess.crop_mask(probability[None], box[None])[0]
        pixels = cv2.resize(cropped, (iw, ih), interpolation=cv2.INTER_LINEAR)
        content = pixels[top:ih - bottom, left:iw - right]
        original = cv2.resize(content, transform.original_size[::-1], interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = map(int, roi)
        masks.append(original[y1:y2, x1:x2] > .5)
    return masks


class RdkBundleModel:
    """Run a single-image X5 export and return the native sample task result."""

    def __init__(self, config: RdkBundleConfig, runner=None, tail=None):
        """Bind the packed SDK input and optional CPU graph.

        Args:
            config: Inspected bundle and inference options.
            runner: Optional SDK-compatible runtime owned by this model.
            tail: Optional injected ONNX session for spatial tasks.
        """
        from utils.py_utils.runtime import RuntimeSession, RuntimeUnavailableError
        from .backend import BoardRuntimeUnavailableError, RuntimeMetadata, bind_nv12_inputs

        self.config = config
        self.contract = info = config.info
        self.model = runner
        self.tail = tail
        try:
            if self.model is None:
                session = RuntimeSession(str(info.bin_path), target=config.platform.key)
                session.load()
                self.model = session.runtime
            meta = RuntimeMetadata.from_runtime(self.model)
            self._name = meta.model_name
            self._input = bind_nv12_inputs(
                config.platform, self._name, meta.input_names, meta.input_shapes,
                meta.input_dtypes, input_shape_override=info.imgsz, allow_packed_nhwc=True)
            if info.tail_path and tail is None:
                self.tail = _load_tail(info.tail_path)
        except RuntimeUnavailableError as exc:
            self.close()
            raise BoardRuntimeUnavailableError(str(exc)) from exc
        except Exception:
            self.close()
            raise

    def set_scheduling_params(self, priority=None, bpu_cores=None):
        """Apply explicit per-model scheduling options.

        Args:
            priority: Optional BPU scheduling priority.
            bpu_cores: Optional core selection.
        """
        options = dict(priority=priority, bpu_cores=bpu_cores)
        params = {k: {self._name: v} for k, v in options.items() if v is not None}
        if params:
            self.model.set_scheduling_params(**params)

    def preprocess(self, image) -> PreparedDetection:
        """Pack a BGR image while retaining the inverse transform.

        Args:
            image: Nonempty HWC uint8 BGR array (H, W, 3) in [0, 255].

        Returns:
            PreparedDetection with model/input names mapping to contiguous
            uint8 NV12 (Y then interleaved UV, 3*h*w/2 bytes for model size
            h by w) and the actual per-axis scales and padding for this image.

        Raises:
            ValueError: The image or NV12 plane sizes violate the input contract.
        """
        from utils.py_utils import preprocess
        from .detect import PreparedDetection

        pixels, transform = _resize(image, self.contract.imgsz, self.config.resize_type)
        return PreparedDetection(self._input.build(*preprocess.bgr_to_nv12_planes(pixels)), transform)

    def infer(self, prepared):
        """Run the BPU and bind its outputs to CPU inputs by exact name.

        Args:
            prepared: PreparedDetection containing named uint8 NV12 tensors.

        Returns:
            Ordered float32 arrays for C classes. Classification in either mode
            returns probabilities (1, C) or (1, C, 1, 1). For N candidates,
            raw spatial predictions (1, 4+C+E, N) store center xywh in model
            pixels, C class probabilities and E extra channels. NMS-free
            predictions (1, N, 6+E) store xyxy (center xywh for OBB), score,
            zero-based class ID and extras. Detection has E=0, OBB one angle
            in radians, pose K flattened (x, y[, confidence]) points, and
            segmentation E mask coefficients plus a second NCHW prototype
            array (1, E, Hm, Wm). Scores and probabilities are in [0, 1].

        Raises:
            ValueError: The model is closed, a runtime fails, BPU outputs are
                invalid or a named tail input lacks a matching static shape.
        """
        if self.model is None:
            raise ValueError('RDK bundle model is closed.')
        try:
            outputs = self.model.run(prepared.tensors)
        except Exception as exc:
            raise ValueError(f'BPU inference failed: {exc}') from exc
        if isinstance(outputs.get(self._name), Mapping):
            outputs = outputs[self._name]
        if not outputs or any(np.asarray(v).dtype != np.float32 for v in outputs.values()):
            raise ValueError('Expected float32 .bin outputs.')
        if self.contract.task == 'cls':
            return [np.array(value, copy=True) for value in outputs.values()]
        feed = {}
        for spec in self.tail.get_inputs():
            if spec.name not in outputs:
                raise ValueError(f'Missing tail.onnx input {spec.name!r}.')
            value = np.asarray(outputs[spec.name])
            shape = getattr(spec, 'shape', None)
            if (not isinstance(shape, (list, tuple)) or not shape
                    or any(type(d) is not int or d <= 0 for d in shape)):
                raise ValueError(f'Invalid tail.onnx input {spec.name!r} shape: {shape!r}.')
            expected_shape = tuple(shape)
            if value.ndim == 1 and value.size == math.prod(expected_shape):
                value = value.reshape(expected_shape)
            elif value.shape != expected_shape:
                raise ValueError(f'tail.onnx input {spec.name!r}: expected {expected_shape}, '
                                 f'got {value.shape}.')
            feed[spec.name] = value
        try:
            result = self.tail.run(None, feed)
            # ORT can forward a mask prototype without retaining its BPU buffer.
            if self.contract.task == 'seg' and len(result) == 2:
                proto = result[1]
                if any(np.shares_memory(proto, value) for value in feed.values()):
                    return [result[0], proto.copy()]
            return result
        except Exception as exc:
            raise ValueError(f'tail.onnx inference failed: {exc}') from exc

    def postprocess(self, outputs, transform):
        """Decode probabilities and restore original image coordinates.

        Args:
            outputs: Float32 arrays in the raw or NMS-free layout from infer.
            transform: ImageTransform from the corresponding preprocess call.

        Returns:
            Classification ranks (class ID, probability) pairs without softmax.
            Detection returns original-pixel float32 xyxy boxes (M, 4), scores
            (M,) and zero-based int64 IDs (M,) for M retained predictions.
            Only raw spatial predictions undergo NMS. Segmentation appends
            one boolean ROI per box, indexed [y1:y2, x1:x2] at integer bounds
            with True for mask probability above 0.5. Pose appends original
            pixel coordinates (M, K, 2) and confidence (M, K, 1), defaulting
            to one when absent. OBB returns dictionaries with id, score and
            rrect (cx, cy, width, height, angle) in original pixels and radians.

        Raises:
            ValueError: Output count, shape, finite values or retained class IDs
                conflict with the export contract.
        """
        info = self.contract
        if len(outputs) != (2 if info.task == 'seg' else 1):
            raise ValueError(f'Unexpected output count for {info.task}.')
        pred = np.asarray(outputs[0])
        if not np.isfinite(pred).all():
            raise ValueError('Predictions must be finite.')
        if info.task == 'cls':
            if pred.shape not in ((1, info.classes), (1, info.classes, 1, 1)):
                raise ValueError('Classification shape conflicts with metadata.yaml names.')
            scores = pred.reshape(-1)
            return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:self.config.topk]]
        if pred.ndim != 3 or pred.shape[0] != 1:
            raise ValueError('Expected batch-one rank-three predictions.')
        raw = info.nms is None
        rows = pred[0].T if raw else pred[0]
        offset = 4 + info.classes if raw else 6
        extra = rows.shape[1] - offset
        if info.task == 'seg':
            proto = outputs[1]
            if (proto.ndim != 4 or proto.shape[:2] != (1, extra) or min(proto.shape) <= 0
                    or not np.isfinite(proto).all()):
                raise ValueError('Invalid segmentation prototypes or coefficient count.')
        elif info.task == 'pose':
            count, dim = info.kpt_shape or (self.config.nkpt, extra // self.config.nkpt)
            if dim not in (2, 3) or count * dim != extra:
                raise ValueError('Pose channels conflict with kpt_shape or --nkpt.')
        elif extra != (1 if info.task == 'obb' else 0):
            raise ValueError(f'Invalid {info.task} prediction width for metadata.yaml names.')

        if raw:
            probs = rows[:, 4:offset]
            ids = probs.argmax(axis=1)
            scores = probs.max(axis=1)
        else:
            scores, ids = rows[:, 4], rows[:, 5]
        keep = scores >= self.config.score_thres
        rows, scores, ids = rows[keep], scores[keep], ids[keep]
        if np.any((ids < 0) | (ids >= info.classes) | (ids != np.floor(ids))):
            raise ValueError('Invalid predicted class ID.')
        ids = ids.astype(np.int64)
        if info.task == 'obb':
            from .obb import _restore_rrect, _rotated_nms

            rects = rows[:, [0, 1, 2, 3, -1]]
            indices = range(len(rows))
            if raw:
                indices = _rotated_nms(rects, scores, ids, self.config.score_thres,
                                       self.config.nms_thres, self.config.platform.key)
            return [dict(rrect=_restore_rrect(rects[i], transform, self.config.platform.key),
                         score=float(scores[i]), id=int(ids[i])) for i in indices]

        from .detect import inverse_boxes, inverse_points

        boxes = rows[:, :4]
        if raw:
            from utils.py_utils import postprocess

            boxes = postprocess.xywh_to_xyxy(boxes)
            indices = postprocess.NMS(boxes, scores, ids, self.config.nms_thres, stable=True)
            boxes, scores, ids, rows = boxes[indices], scores[indices], ids[indices], rows[indices]
        if info.task == 'seg':
            restored = _restore_mask_boxes(boxes, transform)
        else:
            restored = inverse_boxes(boxes, transform)
        result = (restored, scores, ids)
        if info.task == 'seg':
            masks = _decode_masks(proto[0], rows[:, offset:], boxes, restored, transform)
            return (*result, masks)
        if info.task == 'pose':
            points = rows[:, offset:].reshape(len(rows), count, dim)
            conf = points[..., 2:] if dim == 3 else np.ones_like(points[..., :1])
            return (*result, inverse_points(points[..., :2], transform), conf)
        return result

    def predict(self, image):
        """Run one complete prediction.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3) in [0, 255].

        Returns:
            The postprocess result for this image, with ranked classification
            probabilities or spatial predictions in original image coordinates.

        Raises:
            ValueError: Input validation, inference or output decoding fails.
        """
        prepared = self.preprocess(image)
        return self.postprocess(self.infer(prepared), prepared.transform)

    def close(self):
        """Release owned sessions once, including after partial initialization."""
        tail, model = self.tail, self.model
        self.tail = self.model = None
        try:
            if hasattr(tail, 'close'):
                tail.close()
        finally:
            if hasattr(model, 'close'):
                model.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
