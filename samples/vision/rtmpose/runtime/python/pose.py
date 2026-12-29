# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Estimate one pose per box using RTMPose on RDK X5 and S-series boards.

Warp the source region, submit NV12 to the BPU and decode the two SimCC
axes in source pixels. The FP32 evaluator shares the crop and decoder.
"""

from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import require_execution_target
from utils.py_utils.quantization import validate_scale_quantization, dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from utils.py_utils.runtime_meta import RuntimeMetadata
from .cli import PROFILES, box, check_path

NAMES = ("simcc_x", "simcc_y")


def crop_roi(image, bbox, variant):
    """Sample a padded region at the model aspect ratio.

    Args:
        image: Nonempty uint8 BGR frame of shape (height, width, 3).
        bbox: Source pixel (x1, y1, x2, y2), or None for the full frame.
        variant: Profile defining model width W and height H.

    Returns:
        A uint8 (H, W, 3) BGR crop and (scale, left, top) in source pixels.

    Raises:
        ValueError: The frame or box is invalid.
        KeyError: The profile is unknown.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("Expected nonempty uint8 HWC BGR")
    w, h, _ = PROFILES[variant]
    a, b, c, d = box((0, 0, image.shape[1], image.shape[0]) if bbox is None else bbox)
    # Fit both axes with a common scale, then add 25% context about the center.
    scale = 1.25 * max((c - a) / w, (d - b) / h)
    x = (a + c - w * scale) * 0.5
    y = (b + d - h * scale) * 0.5
    # Map crop pixels to source pixels. OpenCV fills out-of-frame samples with black.
    matrix = np.array([[scale, 0, x], [0, scale, y]], np.float64)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ), (scale, x, y)


def normalized(crop):
    """Normalize the reference input for ONNX inference and S calibration.

    Args:
        crop: Model-sized uint8 BGR image of shape (H, W, 3).

    Returns:
        An independent float32 RGB tensor of shape (1, 3, H, W).

    Raises:
        ValueError: The channels cannot broadcast against the RGB constants.
    """
    # Reverse BGR before applying the channel-specific RGB mean and standard deviation.
    rgb = crop[:, :, ::-1].astype(np.float32)
    rgb -= np.array([123.675, 116.28, 103.53], np.float32)
    rgb /= np.array([58.395, 57.12, 57.375], np.float32)
    return rgb.transpose(2, 0, 1)[None].copy()


def decode(outputs, context, variant):
    """Decode independent SimCC axes for one region.

    Args:
        outputs: Float32 x and y logits shaped (1, K, 2W) and (1, K, 2H).
        context: Source pixels per crop pixel and the crop origin (scale, x, y).
        variant: Profile defining crop dimensions W, H and keypoint count K.

    Returns:
        A float32 (K, 3) array of source x, y and the smaller peak logit.

    Raises:
        ValueError: Invalid geometry, logit shape, dtype or finite-value check.
        KeyError: The profile is unknown.
    """
    w, h, k = PROFILES[variant]
    scale, x, y = context
    if not np.isfinite(context).all() or scale <= 0:
        raise ValueError("Invalid affine context")
    if len(outputs) != 2:
        raise ValueError("Expected two logits")
    result = np.empty((k, 3), np.float32)
    peaks = []
    for i, (a, n, offset) in enumerate(zip(outputs, (w, h), (x, y))):
        if (
            a.dtype != np.float32
            or a.shape != (1, k, 2 * n)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid SimCC logits")
        # The first peak wins ties. Convert half-pixel bins to crop pixels,
        # then undo the warp in float64 before storing the float32 coordinate.
        result[:, i] = np.argmax(a[0], axis=1).astype(np.float64) * 0.5 * scale + offset
        peaks.append(a[0].max(axis=1))
    # Keep the weaker axis score without a softmax or visibility threshold.
    result[:, 2] = np.minimum(*peaks)
    return result


def bind(m, target, variant):
    """Match the graph to the selected NV12 layout and SimCC heads.

    Args:
        m: RuntimeMetadata from a loaded graph.
        target: Board identifier for packed X5 or split S-series inputs.
        variant: Profile specifying crop size and keypoint count.

    Returns:
        Input names in plane order and output quantization by head name.

    Raises:
        ValueError: Tensor names, shapes, dtypes or scales are incompatible.
        KeyError: The profile is unknown.
    """
    w, h, k = PROFILES[variant]
    if target == "x5":
        # X5 may describe a packed NV12 buffer using the logical image shape.
        names = ["image"]
        if m.input_shapes.get("image") not in (
            (1, 3, h, w),
            (1, h, w, 3),
            (1, 1, h * 3 // 2, w),
            (1, h * 3 // 2, w, 1),
            (h * 3 // 2, w),
        ) or m.input_dtypes.get("image") not in ("uint8", "nv12"):
            raise ValueError("Expected packed NV12")
    else:
        names = []
        # Bind Y then UV by name even when the SDK enumerates planes in reverse.
        for suffix, shape in [("y", (1, h, w, 1)), ("uv", (1, h // 2, w // 2, 2))]:
            hits = [
                n
                for n in m.input_names
                if n.lower() in ("image" + suffix, "image_" + suffix)
            ]
            if (
                len(hits) != 1
                or m.input_shapes.get(hits[0]) != shape
                or m.input_dtypes.get(hits[0]) != "uint8"
            ):
                raise ValueError("Expected split NV12 " + suffix)
            names.extend(hits)
    if sorted(m.input_names) != sorted(names) or sorted(m.output_names) != sorted(
        NAMES
    ):
        raise ValueError("Invalid graph names")
    for n in names:
        q = m.input_quants.get(n)
        kind = (
            q.get("quant_type")
            if isinstance(q, dict)
            else getattr(q, "quant_type", None)
        )
        if str(getattr(kind, "name", kind)) not in ("None", "NONE", "0"):
            raise ValueError("Unexpected NV12 quantization")
    quants = {}
    # Each axis has two bins per pixel and may have its own quantization.
    for n, size in zip(NAMES, (w, h)):
        dtype = m.output_dtypes.get(n)
        shape = (1, k, 2 * size)
        if m.output_shapes.get(n) not in (
            (shape, shape + (1,)) if target == "x5" else (shape,)
        ) or dtype not in ("float32", "int16", "int32"):
            raise ValueError("Invalid SimCC shape or dtype")
        q = m.output_quants.get(n)
        if isinstance(q, dict):
            q = SimpleNamespace(**q)
        if dtype == "float32":
            kind = getattr(q, "quant_type", None)
            if str(getattr(kind, "name", kind)) not in ("None", "NONE", "0"):
                raise ValueError("Unexpected float quantization")
            quants[n] = None
        else:
            validate_scale_quantization(q, shape)
            scale = np.array(q.scale, np.float32).reshape(-1)
            if scale.size > 1 and q.axis != 1:
                raise ValueError("Expected per-keypoint scales")
            quants[n] = SimpleNamespace(
                quant_type="SCALE",
                axis=1,
                scale=scale,
                zero_point=np.array(getattr(q, "zero_point", []), np.float32).reshape(
                    -1
                ),
            )
    return names, quants


def _valid(raw, m, name):
    a = np.asarray(raw)
    shape = m.output_shapes[name]
    if a.dtype != np.dtype(m.output_dtypes[name]):
        raise ValueError("Output dtype mismatch")
    if len(shape) == 4 and a.shape == shape[:3]:
        # Some X5 bindings already remove the terminal singleton.
        return a[..., None]
    if a.shape == shape:
        return a
    strides = m.output_strides.get(name)
    if strides and a.flags.c_contiguous:
        # Check the last reachable byte before viewing an aligned SDK buffer.
        span = a.itemsize
        if len(strides) != len(shape):
            raise ValueError("Invalid stride rank")
        for s, n in reversed(list(zip(strides, shape))):
            if s < span or s % a.itemsize:
                raise ValueError("Invalid output stride")
            span += (n - 1) * s
        if span <= a.nbytes:
            return np.ndarray(shape, dtype=a.dtype, buffer=a, strides=strides)
    elif (
        a.ndim == len(shape) and a.shape[:-1] == shape[:-1] and a.shape[-1] >= shape[-1]
    ):
        return a[tuple(slice(n) for n in shape)]
    raise ValueError("Output shape or capacity mismatch")


class RTMPose:
    """Estimate one pose at a time with a reusable, synchronous BPU session.

    Use one instance per worker. Stage outputs own their storage and remain
    valid after the next prediction and after close().

    Args:
        model_path: Compiled X5 BIN or S-series HBM file.
        target: Local board ID or "auto" for hardware detection.
        variant: "body-17", "hand-21" or "wholebody-133".

    Returns:
        A session whose predict method returns float32 (K, 3) source pixel
        coordinates and signed peak scores, one row per keypoint.

    Raises:
        FileNotFoundError: The compiled model is missing.
        ValueError: The board, profile or graph metadata does not match.
        RuntimeError: The SDK cannot load the model.
    """

    def __init__(self, model_path, target="auto", variant="body-17"):
        """Load and bind a single graph to a recognized local board.

        Args:
            model_path: Local compiled BIN or HBM graph.
            target: Explicit board ID or auto for hardware detection.
            variant: Profile defining the input size and landmark count.

        Raises:
            ValueError: Board, suffix or tensor metadata mismatch.
            FileNotFoundError: The graph does not exist.
            RuntimeError: The board SDK is unavailable or fails to load.
        """
        self.variant = variant
        target = require_execution_target(target)
        check_path(model_path, target)
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        if variant not in PROFILES:
            raise ValueError("Unknown variant")
        self.session = RuntimeSession(str(model_path), target=target)
        try:
            self.session.load()
            self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
            self.names, self.quants = bind(self.meta, target, variant)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release the board handle once, including after partial construction."""
        session, self.session = self.session, None
        if session and session.loaded:
            close = getattr(session.runtime, "close", None)
            if close:
                close()

    def preprocess(self, image, bbox=None):
        """Prepare named uint8 NV12 arrays and inverse affine context.

        Args:
            image: Nonempty uint8 BGR array of shape (height, width, 3).
            bbox: Source (x1, y1, x2, y2) in pixels, or None for the full image.

        Returns:
            A pair (tensors, context). Named uint8 tensors hold 3HW/2 packed
            bytes on X5 or Y (1, H, W, 1) and UV (1, H/2, W/2, 2) on S.
            Context holds (scale, left, top) for mapping crop pixels back.

        Raises:
            ValueError: Empty image, unsupported image format or invalid box.
            cv2.error: OpenCV cannot warp the crop or convert its colors.
        """
        crop, context = crop_roi(image, bbox, self.variant)
        y, uv = bgr_to_nv12_planes(crop)
        # S-series graphs accept separate luma and interleaved chroma planes.
        if len(self.names) == 2:
            return dict(zip(self.names, (y.copy(), uv.copy()))), context
        # X5 consumes Y followed by UV. Reshape only if the metadata counts bytes.
        data = np.concatenate((y.ravel(), uv.ravel()))
        shape = self.meta.input_shapes["image"]
        if np.prod(shape) == data.size:
            data.shape = shape
        return {"image": data}, context

    def infer(self, tensors):
        """Run named physical inputs and copy dequantized float32 logits.

        Args:
            tensors: Named contiguous uint8 NV12 arrays from preprocess.

        Returns:
            Independent float32 x and y logits shaped (1, K, 2W) and
            (1, K, 2H), with two bins per crop pixel for each keypoint.

        Raises:
            ValueError: Unexpected tensor names, types or storage.
            RuntimeError: Closed session or execution failure.
        """
        if self.session is None:
            raise RuntimeError("Closed RTMPose")
        w, h, _ = PROFILES[self.variant]
        if set(tensors) != set(self.names):
            raise ValueError("Invalid inputs")
        for name, a in tensors.items():
            shape = self.meta.input_shapes[name]
            if len(self.names) == 1 and np.prod(shape) != w * h * 3 // 2:
                shape = (w * h * 3 // 2,)
            if a.dtype != np.uint8 or a.shape != shape or not a.flags.c_contiguous:
                raise ValueError("Invalid NV12 input")
        name = self.meta.model_name
        result = self.session.run({name: tensors})
        if set(result) != {name} or set(result[name]) != set(NAMES):
            raise ValueError("Unexpected inference outputs")
        # Remove padding before dequantization and detach both heads from SDK storage.
        return tuple(
            dequantize_tensor(_valid(result[name][n], self.meta, n), self.quants[n])
            .reshape(1, PROFILES[self.variant][2], -1)
            .copy()
            for n in NAMES
        )

    def postprocess(self, outputs, context):
        """Map SimCC logits to continuous image coordinates.

        Args:
            outputs: Float32 x (1, K, 2W) and y (1, K, 2H) logits from infer.
            context: Inverse affine scale and origin for this ROI.

        Returns:
            Owned float32 (K, 3) array of unclipped source pixel coordinates
            (x, y) and the lesser of the two raw peak logits.

        Raises:
            ValueError: Nonfinite logits or incompatible geometry.
        """
        return decode(outputs, context, self.variant)

    def predict(self, image, bbox=None):
        """Estimate one pose and keep every keypoint in dataset order.

        Args:
            image: Nonempty uint8 BGR frame of shape (height, width, 3).
            bbox: Optional (x1, y1, x2, y2) in source pixels. None selects
                the full frame.

        Returns:
            An owned float32 (K, 3) array for K = 17, 21 or 133. Each row
            holds unclipped source x and y in pixels and the smaller of the
            two raw SimCC peak logits. Scores can be negative or exceed 1.

        Raises:
            ValueError: Invalid frame, box, tensors or nonfinite logits.
            RuntimeError: The session is closed or BPU inference fails.
            cv2.error: OpenCV cannot sample or convert the image.
        """
        # Keep the inverse transform paired with this crop across the BPU call.
        tensors, context = self.preprocess(image, bbox)
        outputs = self.infer(tensors)
        return self.postprocess(outputs, context)
