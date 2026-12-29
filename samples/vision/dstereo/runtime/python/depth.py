# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""DStereo stereo depth estimation runtime for RDK X5, S100, and S600.

Key Features:
    - Loads precompiled X5 (``.bin``) and S100/S600 (``.hbm``) stereo models via
      the shared ``RuntimeSession``.
    - Handles both packed NV12 inputs (X5) and split Y/UV inputs (S100/S600).
    - Supports both 9-channel convex upsampling (``v2.4`` / ``v2.7``) and
      direct disparity prediction (``v3.1``).
    - Exposes the standard ``preprocess -> infer -> postprocess -> predict``
      interface returning source-resolution disparity and optional metric depth.
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import require_execution_target
from utils.py_utils.preprocess import resized_image
from utils.py_utils.quantization import dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from utils.py_utils.runtime_meta import RuntimeMetadata
from .variants import select_model


def _quant(info, channels):
    """Validate and normalize SDK SCALE quantization metadata for one output head."""
    if isinstance(info, dict):
        info = SimpleNamespace(**info)
    kind = getattr(info, "quant_type", None)
    if getattr(kind, "name", str(kind)) in ("None", "NONE", "0"):
        return None

    # Validate per-tensor (size 1) or per-channel (axis=1) positive finite scales.
    scale = np.asarray(getattr(info, "scale", []), np.float32).reshape(-1)
    zero_point = np.asarray(getattr(info, "zero_point", []), np.float32).reshape(-1)
    if (
        getattr(kind, "name", str(kind)) not in ("SCALE", "1")
        or scale.size not in (1, channels)
        or zero_point.size not in (0, 1, scale.size)
        or not np.isfinite(zero_point).all()
        or not np.all(np.isfinite(scale) & (scale > 0))
        or (scale.size > 1 and getattr(info, "axis", None) != 1)
    ):
        raise ValueError("Invalid channel quantization")
    return SimpleNamespace(
        quant_type="SCALE", axis=1, scale=scale, zero_point=zero_point
    )


def fuse(disp, spx):
    """Fuse 9 coarse disparity candidates with 4x full-resolution weights (v2.4/v2.7).

    Args:
        disp: Quarter-resolution candidates, float32 NCHW ``(1, 9, H/4, W/4)``.
        spx: Full-resolution pixel weights, float32 NCHW ``(1, 9, H, W)``.

    Returns:
        Fused float32 disparity plane with shape ``(H, W)`` in model pixels.

    Raises:
        ValueError: If tensor shapes do not form a 9-channel 4x upsampling pyramid.
    """
    _, _, coarse_h, coarse_w = disp.shape
    if disp.shape != (1, 9, coarse_h, coarse_w) or spx.shape != (
        1,
        9,
        coarse_h * 4,
        coarse_w * 4,
    ):
        raise ValueError("Invalid stereo pyramid")

    # Apply weighted convex upsampling over each 4x4 block via einsum.
    weights_blocks = spx.reshape(9, coarse_h, 4, coarse_w, 4)
    return np.einsum("cij,ciajb->iajb", disp[0], weights_blocks).reshape(
        coarse_h * 4, coarse_w * 4
    )


def validate_calibration(fx, baseline):
    """Ensure ``fx`` and ``baseline`` are either both omitted or both finite positive.

    Args:
        fx: Optional focal length in original pixels.
        baseline: Optional stereo camera baseline in metres.

    Raises:
        ValueError: If only one value is given or either is non-finite/non-positive.
    """
    if (fx is None) != (baseline is None) or (
        fx is not None
        and not all(np.isfinite(val) and val > 0 for val in (fx, baseline))
    ):
        raise ValueError("Provide finite positive fx and baseline together")


def restore(plane, size, fx=None, baseline=None):
    """Restore model-space disparity to source resolution and optional metric depth.

    Args:
        plane: Float32 disparity plane in model output pixel units ``(Hm, Wm)``.
        size: Original rectified image size as ``(width, height)``.
        fx: Optional focal length in original source pixels.
        baseline: Optional stereo baseline in metres.

    Returns:
        Tuple ``(disparity, depth)`` of float32 arrays with shape ``(H, W)``;
        ``depth`` is ``None`` when calibration is omitted.

    Raises:
        ValueError: If input values are non-finite or scaling overflows.
    """
    validate_calibration(fx, baseline)
    if not np.isfinite(plane).all():
        raise ValueError("Nonfinite disparity")

    # Clamp negative disparity estimates to 0 (invalid pixels).
    disparity = np.maximum(plane, 0).astype(np.float32)

    # Resize disparity to source size and scale pixel values by width ratio.
    if disparity.shape[::-1] != size:
        width_scale = size[0] / disparity.shape[1]
        disparity = (
            cv2.resize(disparity, size, interpolation=cv2.INTER_LINEAR) * width_scale
        )

    # Convert positive disparities to metric depth via pinhole geometry: Z = fx * B / d.
    depth = None
    if fx is not None:
        depth = np.divide(
            fx * baseline, disparity, out=np.zeros_like(disparity), where=disparity > 0
        )

    if not np.isfinite(disparity).all() or (
        depth is not None and not np.isfinite(depth).all()
    ):
        raise ValueError("Overflow restoring disparity or depth")
    return disparity, depth


def _bind(spec, meta):
    """Validate compiled graph I/O metadata and resolve physical input tensor names."""
    input_w, input_h = spec["input_size"]
    output_w, output_h = spec["output_size"]
    is_v2_convex = spec["postprocess_type"] == "v2_convex"

    # Step 1: Verify required semantic output names, shapes, and quantization types.
    expected_outputs = (
        {"disp": (1, 9, output_h // 4, output_w // 4), "spx": (1, 9, output_h, output_w)}
        if is_v2_convex
        else {"disp_pred": (1, output_h, output_w)}
    )
    if (
        len(set(meta.output_names)) != len(meta.output_names)
        or (not is_v2_convex and len(meta.output_names) != 1)
        or any(
            name not in meta.output_names or meta.output_shapes.get(name) != shape
            for name, shape in expected_outputs.items()
        )
    ):
        raise ValueError("Unexpected output names or shapes")

    for out_name in expected_outputs:
        dtype = meta.output_dtypes.get(out_name)
        quant = _quant(meta.output_quants.get(out_name), 9 if is_v2_convex else 1)
        if dtype not in ("float32", "int16", "int32") or (dtype == "float32") != (
            quant is None
        ):
            raise ValueError("Invalid output dtype or missing quantization")

    # Step 2: Verify NV12 input layout (2 packed inputs on X5, 4 split Y/UV on S-series).
    split_yuv = len(meta.input_names) == 4
    if spec["input_format"] != "nv12":
        raise ValueError("Expected NV12")
    if len(meta.input_names) != (2 if spec["target"] == "x5" else 4):
        raise ValueError("Expected packed X5 or split S NV12 inputs")

    # Match left/right physical input tensor names for v2 (infra1/2) or v3 (img1/2).
    bindings = []
    view_prefixes = ("infra1", "infra2") if is_v2_convex else ("img1", "img2")
    for base in view_prefixes:
        view_tensors = []
        for suffix in ("y", "uv") if split_yuv else ("",):
            matches = [
                name
                for name in meta.input_names
                if name == base + suffix
                or (suffix and name.lower() == f"{base}_{suffix}")
            ]
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous input " + base + suffix)
            tensor_name = matches[0]
            shape = meta.input_shapes.get(tensor_name)
            dtype = meta.input_dtypes.get(tensor_name)

            if split_yuv:
                expected_shape = (
                    (1, input_h, input_w, 1)
                    if suffix == "y"
                    else (1, input_h // 2, input_w // 2, 2)
                )
                valid = shape == expected_shape and dtype == "uint8"
            else:
                valid = dtype in ("nv12", "uint8") and shape in (
                    (1, 3, input_h, input_w),
                    (1, input_h, input_w, 3),
                    (1, input_h * 3 // 2, input_w, 1),
                    (1, 1, input_h * 3 // 2, input_w),
                    (input_h * 3 // 2, input_w),
                )
            if not valid:
                raise ValueError("Invalid input " + tensor_name)
            view_tensors.append(tensor_name)
        bindings.append(view_tensors)

    if len(meta.input_names) != sum(map(len, bindings)):
        raise ValueError("Unexpected input count")
    return bindings


def _valid(raw, meta, name):
    """Extract the valid unpadded view from a raw SDK output tensor."""
    array = np.asarray(raw)
    shape = meta.output_shapes[name]
    if array.dtype != np.dtype(meta.output_dtypes[name]):
        raise ValueError("Output dtype mismatch")
    if array.shape == shape:
        return array

    # Handle BPU stride-aligned buffers using explicit byte strides when present.
    strides = meta.output_strides.get(name)
    if strides and array.flags.c_contiguous:
        span = array.itemsize
        if len(strides) != len(shape):
            raise ValueError("Invalid stride rank")
        for stride_bytes, dim_size in reversed(list(zip(strides, shape))):
            if stride_bytes < span or stride_bytes % array.itemsize:
                raise ValueError("Invalid output stride")
            span += (dim_size - 1) * stride_bytes
        if span <= array.nbytes:
            return np.ndarray(shape, dtype=array.dtype, buffer=array, strides=strides)
    elif (
        array.ndim == len(shape)
        and array.shape[:-1] == shape[:-1]
        and array.shape[-1] >= shape[-1]
    ):
        return array[tuple(slice(dim_size) for dim_size in shape)]
    raise ValueError("Output shape or capacity mismatch")


class DStereoEstimator:
    """BPU stereo depth estimator exposing ``preprocess -> infer -> postprocess``."""

    def __init__(self, model, target="auto", variant="auto"):
        """Load a compiled DStereo graph and validate its tensor bindings.

        Args:
            model: Path to a compiled ``.bin`` (X5) or ``.hbm`` (S100/S600) model.
            target: Board identifier (``auto``, ``x5``, ``s100``, ``s600``).
            variant: Graph version (``auto``, ``v2.4``, ``v2.7``, ``v3.1``).

        Raises:
            FileNotFoundError: If ``model`` does not exist on disk.
            ValueError: If target/variant selection or graph metadata is invalid.
            RuntimeError: If the board runtime fails to load the model.
        """
        # Resolve variant specification and verify local board identity.
        self.spec = select_model(target, variant, model)
        resolved_target = require_execution_target(self.spec["target"])
        if not Path(model).is_file():
            raise FileNotFoundError(model)

        # Open SDK session and validate all input/output tensor contracts.
        self.session = RuntimeSession(model, target=resolved_target)
        self.session.load()
        try:
            self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
            self.bindings = _bind(self.spec, self.meta)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release underlying board SDK resources safely (idempotent)."""
        session, self.session = self.session, None
        if session and session.loaded:
            close_fn = getattr(session.runtime, "close", None)
            if close_fn:
                close_fn()

    def preprocess(self, left, right):
        """Resize a rectified BGR stereo pair and encode physical NV12 tensors.

        Args:
            left: Rectified left BGR image, uint8 ``(H, W, 3)``.
            right: Matching rectified right BGR image, uint8 ``(H, W, 3)``.

        Returns:
            Tuple ``(tensors, original_size)`` where ``tensors`` maps physical
            input names to uint8 NV12 arrays and ``original_size`` is ``(W, H)``.

        Raises:
            ValueError: If frames are empty, mismatched in shape, or not uint8 BGR.
        """
        if (
            left.shape != right.shape
            or left.ndim != 3
            or left.shape[2] != 3
            or min(left.shape) <= 0
            or left.dtype != np.uint8
            or right.dtype != np.uint8
        ):
            raise ValueError("Expected matching nonempty uint8 BGR images")

        tensors = {}
        input_w, input_h = self.spec["input_size"]
        for image, tensor_names in zip((left, right), self.bindings):
            # Direct bilinear resize to model input geometry, then convert to NV12.
            resized_bgr = resized_image(
                image,
                input_w,
                input_h,
                resize_type=0,
                interpolation=cv2.INTER_LINEAR,
            )
            y_plane, uv_plane = bgr_to_nv12_planes(resized_bgr)

            if len(tensor_names) == 2:
                # S100/S600 split inputs: separate Y and interleaved UV tensors.
                tensors[tensor_names[0]] = y_plane
                tensors[tensor_names[1]] = uv_plane
            else:
                # X5 packed input: contiguous Y followed by interleaved UV bytes.
                packed = np.concatenate((y_plane.ravel(), uv_plane.ravel()))
                expected_shape = self.meta.input_shapes[tensor_names[0]]
                tensors[tensor_names[0]] = (
                    packed.reshape(expected_shape)
                    if np.prod(expected_shape) == packed.size
                    else packed
                )
        return tensors, left.shape[1::-1]

    def infer(self, tensors):
        """Run one BPU forward pass and return owned semantic output tensors.

        Args:
            tensors: Physical input tensor dict produced by :meth:`preprocess`.

        Returns:
            Dict of owned raw NumPy arrays keyed by semantic output name
            (``disp``/``spx`` for ``v2.4``/``v2.7``; ``disp_pred`` for ``v3.1``).

        Raises:
            ValueError: If returned model/output keys or tensor strides are invalid.
            RuntimeError: If BPU execution fails.
        """
        model_name = self.meta.model_name
        raw_result = self.session.run({model_name: tensors})
        if set(raw_result) != {model_name} or set(raw_result[model_name]) != set(
            self.meta.output_names
        ):
            raise ValueError("Unexpected inference outputs")

        # Copy valid semantic output views so callers own independent buffers.
        return {
            head_name: _valid(raw_result[model_name][head_name], self.meta, head_name).copy()
            for head_name in self._heads()
        }

    def _heads(self):
        """Return semantic output head names, ignoring unused auxiliary outputs."""
        return ("disp", "spx") if "disp" in self.meta.output_names else ("disp_pred",)

    def postprocess(self, outputs, size, fx=None, baseline=None):
        """Dequantize, fuse, and restore disparity and optional metric depth.

        Args:
            outputs: Raw semantic output dict returned by :meth:`infer`.
            size: Original rectified image size ``(width, height)``.
            fx: Optional focal length in original pixels (pair with ``baseline``).
            baseline: Optional stereo baseline in metres (pair with ``fx``).

        Returns:
            Tuple ``(disparity, depth)`` of float32 arrays with shape ``(H, W)``;
            ``depth`` is ``None`` when calibration is omitted.

        Raises:
            ValueError: If outputs, quantization metadata, or calibration fail checks.
        """
        if set(outputs) != set(self._heads()):
            raise ValueError("Unexpected outputs")

        # Dequantize integer heads using validated SCALE parameters; float32 passes through.
        decoded = {}
        for head_name, raw_array in outputs.items():
            channels = 9 if head_name != "disp_pred" else 1
            quant = _quant(self.meta.output_quants.get(head_name), channels)
            decoded[head_name] = dequantize_tensor(
                _valid(raw_array, self.meta, head_name), quant
            )

        # v3.1 outputs a direct disparity map; v2.4/v2.7 use 9-channel convex upsampling.
        plane = (
            decoded["disp_pred"][0]
            if "disp_pred" in decoded
            else fuse(decoded["disp"], decoded["spx"])
        )
        return restore(plane, size, fx, baseline)

    def predict(self, left, right, fx=None, baseline=None):
        """Run the full ``preprocess -> infer -> postprocess`` stereo pipeline.

        Args:
            left: Rectified left BGR image, uint8 ``(H, W, 3)``.
            right: Matching rectified right BGR image, uint8 ``(H, W, 3)``.
            fx: Optional focal length in original pixels (pair with ``baseline``).
            baseline: Optional stereo baseline in metres (pair with ``fx``).

        Returns:
            Tuple ``(disparity, depth)`` of float32 arrays with shape ``(H, W)``;
            ``depth`` is ``None`` when calibration is omitted.

        Raises:
            ValueError: If calibration, input frames, or output decoding fail.
            RuntimeError: If BPU inference fails.
        """
        validate_calibration(fx, baseline)
        tensors, original_size = self.preprocess(left, right)
        raw_outputs = self.infer(tensors)
        return self.postprocess(raw_outputs, original_size, fx, baseline)
