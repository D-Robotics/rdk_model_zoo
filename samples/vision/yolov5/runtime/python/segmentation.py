# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv5 v7 instance segmentation with three packed anchor levels."""

from collections.abc import Mapping
from numbers import Integral, Real
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from samples.vision.yolov5.runtime.python.spec import ANCHORS, STRIDES
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import resolve_target
from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
from utils.py_utils.runtime_meta import RuntimeMetadata

OUTPUT_SHAPES = tuple((1, 640 // s, 640 // s, 351) for s in STRIDES) + ((1, 160, 160, 32),)


class SegmentationResult(NamedTuple):
    """Owned F32 XYXY boxes (N,4), F32 scores (N,), integer COCO IDs (N,).

    Masks are a list of owned uint8 ROI arrays containing 0 or 1, aligned to
    the integer-truncated original-image boxes. Empty predictions have N=0.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: list


@dataclass(frozen=True)
class PreparedSegmentationInput:
    """Owned named uint8 NV12 tensors and immutable per-image letterbox geometry."""

    tensors: dict
    context: tuple


def _validate_options(score, nms, max_det):
    for name, value in (("score", score), ("nms", nms)):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a ratio in [0, 1]")
    if isinstance(max_det, bool) or not isinstance(max_det, Integral) or max_det <= 0:
        raise ValueError("max_det must be a positive integer")


def _nv12_names(target, meta):
    """Validate the 640-square input descriptors and return names in plane order."""
    names = meta.input_names
    if any(meta.input_dtypes.get(name) not in ("uint8", "nv12") for name in names):
        raise ValueError("Segmentation inputs require uint8 NV12 data")
    if target == "x5":
        # The NCHW descriptor describes pixels, while the SDK consumes packed bytes.
        if len(names) != 1 or meta.input_shapes.get(names[0]) != (1, 3, 640, 640):
            raise ValueError("Expected one packed NV12 input with shape (1, 3, 640, 640)")
        return names

    # S-series runtimes can enumerate the chroma plane before luma.
    for y, uv in (("images_y", "images_uv"), ("y", "uv")):
        if len(names) == 2 and set(names) == {y, uv}:
            if meta.input_shapes.get(y) != (1, 640, 640, 1) or meta.input_shapes.get(uv) != (
                1,
                320,
                320,
                2,
            ):
                raise ValueError("Expected 640x640 Y and 320x320 interleaved UV")
            return y, uv
    raise ValueError("Expected split NV12 inputs named images_y/images_uv or y/uv")


def letterbox(frame):
    """Resize a BGR frame without changing its aspect ratio.

    Args:
        frame: Nonempty uint8 image in HWC order.

    Returns:
        A padded 640-square image and (left, top, width, height, source_w, source_h).
    """
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or not frame.size
    ):
        raise ValueError("Expected a nonempty uint8 BGR frame")
    h, w = frame.shape[:2]
    ratio = 640 / max(h, w)
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (640 - width) // 2, (640 - height) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top : top + height, left : left + width] = cv2.resize(frame, (width, height))
    return canvas, (left, top, width, height, w, h)


def sigmoid(values):
    """Map logits to probabilities with bounded float32 exponentials."""
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def bind(outputs):
    """Bind the three anchor heads and prototype by unique NHWC shape.

    Args:
        outputs: Mapping of runtime output names to float32 arrays.

    Returns:
        Unbatched heads in stride order followed by the prototype.
    """
    if not isinstance(outputs, Mapping) or not all(
        isinstance(v, np.ndarray) for v in outputs.values()
    ):
        raise ValueError("Expected a mapping of output tensors")
    expected = OUTPUT_SHAPES
    if len(outputs) != len(expected):
        raise ValueError("Expected three anchor heads and one prototype")
    result = []
    for shape in expected:
        matches = [v for v in outputs.values() if v.shape == shape]
        if len(matches) != 1 or matches[0].dtype != np.float32 or not np.isfinite(matches[0]).all():
            raise ValueError(f"Expected one finite float32 NHWC tensor of shape {shape}")
        result.append(matches[0][0])
    return result


def _keep_instances(pred, valid, threshold, max_det):
    """Rank by score, class and source anchor order, then suppress classwise IoU."""
    order = np.lexsort((pred[:, 5], -pred[:, 4]))
    boxes = pred[:, :4]
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    kept_by_class = {}
    result = []
    for index in order:
        class_id = int(pred[index, 5])
        kept = kept_by_class.setdefault(class_id, [])
        if kept:
            intersection = np.prod(
                np.maximum(
                    np.minimum(boxes[kept, 2:], boxes[index, 2:])
                    - np.maximum(boxes[kept, :2], boxes[index, :2]),
                    0,
                ),
                axis=1,
            )
            iou = intersection / (areas[kept] + areas[index] - intersection + 1e-9)
            if np.any(iou >= threshold):
                continue
        kept.append(index)
        if valid[index]:
            result.append(index)
            if len(result) == max_det:
                break
    return np.asarray(result, dtype=int)


def decode(outputs, geometry, score=0.001, nms=0.6, max_det=100):
    """Decode a single COCO frame without performing inference or file I/O.

    Args:
        outputs: Three packed anchor heads and a prototype as accepted by bind.
        geometry: Six integer coordinates and dimensions returned by letterbox.
        score: Confidence threshold in [0, 1].
        nms: Class-wise IoU threshold in [0, 1].
        max_det: Positive maximum number of ranked instances.

    Returns:
        Original-image xyxy boxes, confidences, class IDs and binary ROI masks.
    """
    _validate_options(score, nms, max_det)
    if (
        not isinstance(geometry, (tuple, list))
        or len(geometry) != 6
        or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in geometry)
    ):
        raise ValueError("Expected six integer letterbox parameters")
    left, top, width, height, w, h = geometry
    if (
        min(width, height, w, h) <= 0
        or min(left, top) < 0
        or left + width > 640
        or top + height > 640
    ):
        raise ValueError("Invalid letterbox dimensions or padding")
    *heads, proto = bind(outputs)
    anchors = np.asarray(ANCHORS, np.float32).reshape(3, 3, 2)
    rows = []
    for stride, level, sizes in zip(STRIDES, heads, anchors):
        raw = level.reshape(*level.shape[:2], 3, 117).transpose(2, 0, 1, 3)
        a, y, x = np.where(sigmoid(raw[..., 4]) > score)
        pred = raw[a, y, x]
        ids = pred[:, 5:85].argmax(1)
        obj = sigmoid(pred[:, 4])
        conf = obj * sigmoid(pred[np.arange(len(ids)), ids + 5])
        xy = (sigmoid(pred[:, :2]) * 2 - 0.5 + np.stack((x, y), 1).astype(np.float32)) * stride
        half = (sigmoid(pred[:, 2:4]) * 2) ** 2 * sizes[a] / 2
        # YOLOv5 v7.0 NMS scales all channels after objectness, including mask coefficients.
        rows.append(np.column_stack((xy - half, xy + half, conf, ids, pred[:, 85:] * obj[:, None])))
    pred = np.concatenate(rows).astype(np.float32)
    pred = pred[pred[:, 4] > score]
    boxes = pred[:, :4].copy()
    boxes[:, ::2] = np.clip((boxes[:, ::2] - left) * w / width, 0, w)
    boxes[:, 1::2] = np.clip((boxes[:, 1::2] - top) * h / height, 0, h)
    valid = (boxes[:, 2:].astype(int) > boxes[:, :2].astype(int)).all(axis=1)
    keep = _keep_instances(pred, valid, nms, max_det)
    det, boxes = pred[keep], boxes[keep]
    masks = []
    for row, box in zip(det, boxes):
        x1, y1, x2, y2 = box.astype(int)
        # Sample the prototype at original image pixel centres within each ROI.
        xs = ((np.arange(x1, x2, dtype=np.float32) + 0.5) * width / w + left) / 4 - 0.5
        ys = ((np.arange(y1, y2, dtype=np.float32) + 0.5) * height / h + top) / 4 - 0.5
        # Match OpenCV 4 remap on the boards. OpenCV 5 can interpolate at
        # unrounded positions, changing pixels near the mask threshold.
        xs = np.rint(xs * 32) / 32
        ys = np.rint(ys * 32) / 32
        prob = sigmoid(proto @ row[6:])
        roi = cv2.remap(
            prob, *np.meshgrid(xs, ys), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        masks.append((roi > 0.5).astype(np.uint8))
    return SegmentationResult(boxes, det[:, 4].copy(), det[:, 5].astype(np.int32), masks)


class YOLOv5Segmentation:
    """Standalone YOLOv5 v7.0 COCO segmentation using 640-square NV12 input.

    Construction validates the board, single-model metadata, input protocol
    and all four outputs by unique logical NHWC shape. Integer output is
    accepted only with validated SCALE metadata. The session is reusable
    for sequential images; prediction results are independently owned.
    """

    def __init__(self, model_path, *, target="auto", score_thres=0.25, nms_thres=0.45, max_det=100):
        """Load one segmentation model and validate its input and output bindings.

        Args:
            model_path: Path to the compiled target-specific artifact.
            target: Recognized board identity or auto.
            score_thres: Confidence threshold in [0, 1].
            nms_thres: Classwise IoU threshold in [0, 1].
            max_det: Positive maximum number of returned instances.

        Raises:
            ValueError: Invalid options, unknown target, or incompatible metadata.
            RuntimeError: Board session cannot load the model.
        """
        from utils.py_utils.runtime import RuntimeSession

        _validate_options(score_thres, nms_thres, max_det)
        self.score_thres, self.nms_thres, self.max_det = score_thres, nms_thres, max_det
        self.target = resolve_target(target)
        self.session = RuntimeSession(model_path, target=self.target)
        self.session.load()
        runtime = self.session.runtime
        if len(getattr(runtime, "model_names", ()) or ()) != 1:
            raise ValueError("Expected a standalone segmentation model")
        self.meta = RuntimeMetadata.from_runtime(runtime)
        meta = self.meta
        self._input_names = _nv12_names(self.target, meta)
        if len(meta.output_names) != 4 or len(set(meta.output_names)) != 4:
            raise ValueError("Expected four distinct segmentation outputs")
        self.outputs = {}
        for shape in OUTPUT_SHAPES:
            names = []
            for name in meta.output_names:
                physical = meta.output_shapes.get(name, ())
                # X5 may expose one or more extra singleton axes. The non-singleton
                # axes must still appear in HWC order, with a leading batch axis.
                singleton_layout = (
                    self.target == "x5"
                    and len(physical) >= 4
                    and physical[0] == 1
                    and tuple(d for d in physical if d != 1) == shape[1:]
                )
                if physical == shape or singleton_layout:
                    names.append(name)
            if len(names) != 1:
                raise ValueError(f"Expected a unique segmentation output of shape {shape}")
            name = names[0]
            dtype = meta.output_dtypes.get(name)
            if dtype not in ("float32", "int8", "uint8", "int16", "int32"):
                raise ValueError(f"Unsupported segmentation dtype for {name}: {dtype}")
            if dtype != "float32":
                validate_scale_quantization(meta.output_quants.get(name), meta.output_shapes[name])
            self.outputs[name] = shape

    def preprocess(self, image):
        """Prepare owned uint8 NV12 input from nonempty HWC BGR uint8 (0..255).

        Args:
            image: Original BGR image of shape (H,W,3), unchanged by this call.

        Returns:
            PreparedSegmentationInput with named tensors (packed flat 614400
            bytes or split Y/UV NHWC planes) and immutable letterbox geometry.

        Raises:
            ValueError: Invalid image.
        """
        canvas, geometry = letterbox(image)
        y, uv = bgr_to_nv12_planes(canvas)
        if self.target == "x5":
            tensors = {self._input_names[0]: np.concatenate((y.ravel(), uv.ravel()))}
        else:
            tensors = {self._input_names[0]: y, self._input_names[1]: uv}
        return PreparedSegmentationInput(tensors, geometry)

    def infer(self, tensors):
        """Run one native input mapping, returning owned native output arrays.

        Args:
            tensors: Named uint8 NV12 arrays returned by preprocess.

        Returns:
            Native named arrays with their declared physical shape and dtype.
            Integer values retain their quantization until postprocess.

        Raises:
            ValueError: Tensor names, shapes, or dtypes disagree with metadata.
        """
        meta = self.meta
        if not isinstance(tensors, Mapping) or set(tensors) != set(meta.input_names):
            raise ValueError("Input tensor names disagree with segmentation binding")
        for name, value in tensors.items():
            shape = (614400,) if self.target == "x5" else meta.input_shapes[name]
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.uint8:
                raise ValueError(f"Invalid NV12 tensor {name}")
        result = self.session.run({meta.model_name: tensors})
        if not isinstance(result, Mapping) or set(result) != {meta.model_name}:
            raise ValueError("Expected one segmentation model output container")
        outputs = result[meta.model_name]
        self._validate_outputs(outputs)
        return {name: value.copy() for name, value in outputs.items()}

    def _validate_outputs(self, outputs):
        if not isinstance(outputs, Mapping) or set(outputs) != set(self.outputs):
            raise ValueError("Output tensor names disagree with segmentation binding")
        for name, value in outputs.items():
            if (
                not isinstance(value, np.ndarray)
                or value.shape != self.meta.output_shapes[name]
                or value.dtype != np.dtype(self.meta.output_dtypes[name])
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid native segmentation output {name}")

    def postprocess(self, outputs, context):
        """Decode native logits to independently owned source-space instances.

        Args:
            outputs: Native named arrays as returned by infer.
            context: (left, top, resized_w, resized_h, source_w, source_h)
                retained from the matching preprocess call.

        Returns:
            SegmentationResult, with F32 XYXY and scores, I32 COCO IDs and
            uint8 binary masks cropped to each integer-truncated source box.

        Raises:
            ValueError: Incompatible native outputs or invalid geometry.
        """
        self._validate_outputs(outputs)
        values = {}
        for name, shape in self.outputs.items():
            value = outputs[name]
            if value.dtype != np.float32:
                value = dequantize_tensor(value, self.meta.output_quants[name]).astype(np.float32)
            values[name] = value.reshape(shape)
        return decode(values, context, self.score_thres, self.nms_thres, self.max_det)

    def predict(self, image):
        """Segment one image using its own letterbox geometry.

        Args:
            image: Nonempty uint8 BGR array shaped (H, W, 3).

        Returns:
            Owned float32 source-pixel XYXY boxes (N, 4), float32 scores (N,),
            int32 COCO IDs (N,) and N binary uint8 masks cropped to each box.

        Raises:
            ValueError: Invalid image, tensors or geometry.
            RuntimeError: The session could not execute the model.
        """
        prepared = self.preprocess(image)
        outputs = self.infer(prepared.tensors)
        return self.postprocess(outputs, prepared.context)

    def set_scheduling_params(self, *, priority=0, bpu_cores=None):
        """Set native model priority (0..255) and nonnegative core indexes."""
        if type(priority) is not int or not 0 <= priority <= 255:
            raise ValueError("Invalid scheduling priority")
        kwargs = {"priority": {self.meta.model_name: priority}}
        if bpu_cores is not None:
            if not bpu_cores or any(type(core) is not int or core < 0 for core in bpu_cores):
                raise ValueError("Invalid BPU core indexes")
            kwargs["bpu_cores"] = {self.meta.model_name: list(bpu_cores)}
        self.session.runtime.set_scheduling_params(**kwargs)
