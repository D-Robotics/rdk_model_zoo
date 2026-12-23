# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Top-down SimCC on packed X5 and split UCP NV12."""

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
    """Warp BGR uint8 to model resolution, returning inverse scale and origin."""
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
    scale = 1.25 * max((c - a) / w, (d - b) / h)
    x = (a + c - w * scale) * 0.5
    y = (b + d - h * scale) * 0.5
    matrix = np.array([[scale, 0, x], [0, scale, y]], np.float64)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ), (scale, x, y)


def normalized(crop):
    """Convert a BGR crop to owned normalized RGB float32 NCHW for ONNX/PTQ."""
    rgb = crop[:, :, ::-1].astype(np.float32)
    rgb -= np.array([123.675, 116.28, 103.53], np.float32)
    rgb /= np.array([58.395, 57.12, 57.375], np.float32)
    return rgb.transpose(2, 0, 1)[None].copy()


def decode(outputs, context, variant):
    """Map the first maximum in each axis to pixels, retaining signed scores."""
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
        result[:, i] = np.argmax(a[0], axis=1).astype(np.float64) * 0.5 * scale + offset
        peaks.append(a[0].max(axis=1))
    result[:, 2] = np.minimum(*peaks)
    return result


def bind(m, target, variant):
    """Validate graph names, geometry and scale descriptors before inference."""
    w, h, k = PROFILES[variant]
    if target == "x5":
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
    """One synchronous session per worker. Stage outputs survive close()."""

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
            image: HWC BGR uint8 source frame.
            bbox: Optional xyxy in continuous image coordinates.

        Returns:
            Owned packed bytes or Y and UV arrays, and (scale, left, top).
        """
        crop, context = crop_roi(image, bbox, self.variant)
        y, uv = bgr_to_nv12_planes(crop)
        if len(self.names) == 2:
            return dict(zip(self.names, (y.copy(), uv.copy()))), context
        data = np.concatenate((y.ravel(), uv.ravel()))
        shape = self.meta.input_shapes["image"]
        if np.prod(shape) == data.size:
            data.shape = shape
        return {"image": data}, context

    def infer(self, tensors):
        """Run named physical inputs and copy dequantized float32 logits.

        Args:
            tensors: Contiguous uint8 arrays from preprocess.

        Returns:
            Owned x and y arrays of shape (1,K,2W) and (1,K,2H).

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
        return tuple(
            dequantize_tensor(_valid(result[name][n], self.meta, n), self.quants[n])
            .reshape(1, PROFILES[self.variant][2], -1)
            .copy()
            for n in NAMES
        )

    def postprocess(self, outputs, context):
        """Map SimCC logits to continuous image coordinates.

        Args:
            outputs: The float32 x and y arrays returned by infer.
            context: Inverse affine scale and origin for this ROI.

        Returns:
            Owned K×3 float32 array of x, y and minimum peak logits.

        Raises:
            ValueError: Nonfinite logits or incompatible geometry.
        """
        return decode(outputs, context, self.variant)

    def predict(self, image, bbox=None):
        """Estimate one ROI, retaining all keypoints in dataset order."""
        tensors, context = self.preprocess(image, bbox)
        outputs = self.infer(tensors)
        return self.postprocess(outputs, context)
