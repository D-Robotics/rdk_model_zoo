# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Rectified stereo inference using named SDK tensors and original pixel units."""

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
from .cli import select_model


def _quant(info, channels):
    if isinstance(info, dict):
        info = SimpleNamespace(**info)
    kind = getattr(info, "quant_type", None)
    if getattr(kind, "name", str(kind)) in ("None", "NONE", "0"):
        return None
    scale = np.asarray(getattr(info, "scale", []), np.float32).reshape(-1)
    zero = np.asarray(getattr(info, "zero_point", []), np.float32).reshape(-1)
    if (
        getattr(kind, "name", str(kind)) not in ("SCALE", "1")
        or scale.size not in (1, channels)
        or zero.size not in (0, 1, scale.size)
        or not np.isfinite(zero).all()
        or not np.all(np.isfinite(scale) & (scale > 0))
        or (scale.size > 1 and getattr(info, "axis", None) != 1)
    ):
        raise ValueError("Invalid channel quantization")
    return SimpleNamespace(quant_type="SCALE", axis=1, scale=scale, zero_point=zero)


def fuse(disp, spx):
    """Combine nine coarse candidates with their graph-provided pixel weights.

    Args:
        disp: NCHW quarter-resolution candidates in output pixels.
        spx: NCHW full-resolution weights.

    Returns:
        A float32 disparity plane without additional normalization.
    """
    _, _, h, w = disp.shape
    if disp.shape != (1, 9, h, w) or spx.shape != (1, 9, h * 4, w * 4):
        raise ValueError("Invalid stereo pyramid")
    return np.einsum("cij,ciajb->iajb", disp[0], spx.reshape(9, h, 4, w, 4)).reshape(
        h * 4, w * 4
    )


def validate_calibration(fx, baseline):
    """Require a complete, positive calibration pair when depth is requested."""
    if (fx is None) != (baseline is None) or (
        fx is not None and not all(np.isfinite(x) and x > 0 for x in (fx, baseline))
    ):
        raise ValueError("Provide finite positive fx and baseline together")


def restore(plane, size, fx=None, baseline=None):
    """Restore disparity and optional metric depth to rectified source geometry.

    Args:
        plane: Model disparity in output pixels.
        size: Original (width, height).
        fx: Rectified focal length in original pixels.
        baseline: Camera separation in metres.

    Returns:
        Disparity and optional depth arrays with zero for invalid pixels.
    """
    validate_calibration(fx, baseline)
    if not np.isfinite(plane).all():
        raise ValueError("Nonfinite disparity")
    d = np.maximum(plane, 0).astype(np.float32)
    if d.shape[::-1] != size:
        d = cv2.resize(d, size, interpolation=cv2.INTER_LINEAR) * (size[0] / d.shape[1])
    depth = None
    if fx is not None:
        depth = np.divide(fx * baseline, d, out=np.zeros_like(d), where=d > 0)
    if not np.isfinite(d).all() or (depth is not None and not np.isfinite(depth).all()):
        raise ValueError("Overflow restoring disparity or depth")
    return d, depth


def _bind(spec, m):
    w, h = spec["input_size"]
    ow, oh = spec["output_size"]
    v2 = spec["postprocess_type"] == "v2_convex"
    outputs = (
        {"disp": (1, 9, oh // 4, ow // 4), "spx": (1, 9, oh, ow)}
        if v2
        else {"disp_pred": (1, oh, ow)}
    )
    if (
        len(set(m.output_names)) != len(m.output_names)
        or (not v2 and len(m.output_names) != 1)
        or any(
            n not in m.output_names or m.output_shapes.get(n) != shape
            for n, shape in outputs.items()
        )
    ):
        raise ValueError("Unexpected output names or shapes")
    for name in outputs:
        dtype = m.output_dtypes.get(name)
        q = _quant(m.output_quants.get(name), 9 if v2 else 1)
        if dtype not in ("float32", "int16", "int32") or (dtype == "float32") != (
            q is None
        ):
            raise ValueError("Invalid output dtype or missing quantization")
    split = len(m.input_names) == 4
    if spec["input_format"] != "nv12":
        raise ValueError("Expected NV12")
    if len(m.input_names) != (2 if spec["target"] == "x5" else 4):
        raise ValueError("Expected packed X5 or split S NV12 inputs")
    bindings = []
    for base in ("infra1", "infra2") if v2 else ("img1", "img2"):
        names = []
        for suffix in ("y", "uv") if split else ("",):
            candidates = [
                n
                for n in m.input_names
                if n == base + suffix or (suffix and n.lower() == base + "_" + suffix)
            ]
            if len(candidates) != 1:
                raise ValueError("Missing or ambiguous input " + base + suffix)
            n = candidates[0]
            shape = m.input_shapes.get(n)
            dtype = m.input_dtypes.get(n)
            if split:
                valid = (
                    shape == ((1, h, w, 1) if suffix == "y" else (1, h // 2, w // 2, 2))
                    and dtype == "uint8"
                )
            else:
                valid = dtype in ("nv12", "uint8") and shape in (
                    (1, 3, h, w),
                    (1, h, w, 3),
                    (1, h * 3 // 2, w, 1),
                    (1, 1, h * 3 // 2, w),
                    (h * 3 // 2, w),
                )
            if not valid:
                raise ValueError("Invalid input " + n)
            names.append(n)
        bindings.append(names)
    if len(m.input_names) != sum(map(len, bindings)):
        raise ValueError("Unexpected input count")
    return bindings


def _valid(raw, m, name):
    a = np.asarray(raw)
    shape = m.output_shapes[name]
    if a.dtype != np.dtype(m.output_dtypes[name]):
        raise ValueError("Output dtype mismatch")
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


class DStereoEstimator:
    """Own one validated SDK session for a fixed stereo variant."""

    def __init__(self, model, target="auto", variant="auto"):
        """Load the selected graph after checking board and file compatibility.

        Resolves the requested target/variant against ``variants.json``,
        requires a recognized local board matching that target, verifies the
        artifact path exists, constructs the board runtime session, validates
        every input/output tensor against the selected variant metadata and
        binds the physical input names. The constructor never sets or mutates
        ``HB_DNN_USER_DEFINED_L2M_SIZES``.

        Args:
            model: Local compiled artifact path (``.bin`` for X5, ``.hbm`` for
                S100/S600) whose suffix matches the selected matrix row.
            target: Board identifier ``x5``, ``s100``, ``s600`` or ``auto``.
            variant: Graph version ``v2.4``, ``v2.7``, ``v3.1`` or ``auto``;
                ``auto`` resolves to ``v2.7`` on X5 and ``v3.1`` on
                S100/S600.

        Raises:
            FileNotFoundError: If ``model`` is not an existing file.
            ValueError: If the target/variant pair or model suffix is
                unsupported, the local board identity is missing or does not
                match the requested target, or the graph metadata is
                incompatible with the selected variant.
            RuntimeError: If the board runtime (``hbm_runtime``) is
                unavailable or the SDK fails to construct or query the graph.
        """
        self.spec = select_model(target, variant, model)
        target = require_execution_target(self.spec["target"])
        if not Path(model).is_file():
            raise FileNotFoundError(model)
        self.session = RuntimeSession(model, target=target)
        self.session.load()
        try:
            self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
            self.bindings = _bind(self.spec, self.meta)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release SDK references, including on partial metadata failure."""
        session, self.session = self.session, None
        if session and session.loaded:
            close = getattr(session.runtime, "close", None)
            if close:
                close()

    def preprocess(self, left, right):
        """Prepare both views as physical NV12 input tensors.

        Matching non-empty uint8 BGR frames are stretched with OpenCV
        ``INTER_LINEAR`` to the matrix ``input_size`` (direct resize, no
        letterbox or padding) and converted to NV12 uint8 planes. For X5
        ``v2.7`` the two packed per-view tensors are named ``infra1`` and
        ``infra2``. For S100/S600 ``v2.4`` the four split tensors are
        ``infra1_y``, ``infra1_uv``, ``infra2_y`` and ``infra2_uv``; for
        ``v3.1`` they are ``img1_y``, ``img1_uv``, ``img2_y`` and
        ``img2_uv``. Split inputs use uint8 Y ``(1, H, W, 1)`` and interleaved
        UV ``(1, H/2, W/2, 2)`` layouts; packed inputs carry Y followed by
        interleaved UV bytes shaped to the SDK input metadata. Source frames
        are not modified.

        Args:
            left: Rectified uint8 BGR left frame with shape ``(H, W, 3)``.
            right: Matching rectified uint8 BGR right frame with identical
                shape and dtype.

        Returns:
            A tuple ``(tensors, size)`` where ``tensors`` maps physical input
            tensor names to uint8 NumPy arrays ready for :meth:`infer` and
            ``size`` is the original source ``(width, height)``.

        Raises:
            ValueError: If the frames are empty, differ in shape, are not
                three-channel uint8 arrays, or NV12 conversion fails.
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
        for image, names in zip((left, right), self.bindings):
            bgr = resized_image(
                image,
                *self.spec["input_size"],
                resize_type=0,
                interpolation=cv2.INTER_LINEAR,
            )
            n = names[0]
            y, uv = bgr_to_nv12_planes(bgr)
            if len(names) == 2:
                tensors[n], tensors[names[1]] = y, uv
            else:
                packed = np.concatenate((y.ravel(), uv.ravel()))
                shape = self.meta.input_shapes[n]
                tensors[n] = (
                    packed.reshape(shape) if np.prod(shape) == packed.size else packed
                )
        return tensors, left.shape[1::-1]

    def infer(self, tensors):
        """Run one inference and return owned raw semantic output arrays.

        Executes the SDK session with the named physical inputs, verifies the
        returned model and output-name sets, validates each semantic output's
        dtype, declared shape, strides and buffer capacity against the graph
        metadata, and copies the valid views into owned arrays. Message
        conversion and dequantization are not applied here: integer outputs
        (X5 ``v2.7`` ``disp`` int32 with per-channel SCALE metadata and
        ``spx`` int16 with SCALE metadata) remain raw quantized values, while
        float32 outputs (S100/S600 ``v2.4`` ``disp``/``spx`` and ``v3.1``
        ``disp_pred``) are already unquantized. Auxiliary graph outputs that
        are not semantic heads (for example S100 ``v2.4`` ``initdisp`` and
        ``initspx``) are ignored.

        Args:
            tensors: Mapping of physical input tensor names to uint8 arrays as
                returned by :meth:`preprocess`.

        Returns:
            A dict keyed by semantic output name: ``disp`` shaped
            ``(1, 9, output_h // 4, output_w // 4)`` and ``spx`` shaped
            ``(1, 9, output_h, output_w)`` for ``v2.4``/``v2.7``, or
            ``disp_pred`` shaped ``(1, output_h, output_w)`` for ``v3.1``.
            Concrete shapes are ``(1, 9, 88, 160)``/``(1, 9, 352, 640)`` on
            X5 ``v2.7``, ``(1, 9, 104, 160)``/``(1, 9, 416, 640)`` on
            S100/S600 ``v2.4``, ``(1, 320, 576)`` on S100 ``v3.1`` and
            ``(1, 352, 640)`` on S600 ``v3.1``.

        Raises:
            ValueError: If the SDK result mapping is unexpected or an output
                dtype, shape, stride or capacity disagrees with the metadata.
            RuntimeError: If the board runtime is unavailable or execution
                fails.
        """
        name = self.meta.model_name
        result = self.session.run({name: tensors})
        if set(result) != {name} or set(result[name]) != set(self.meta.output_names):
            raise ValueError("Unexpected inference outputs")
        return {n: _valid(result[name][n], self.meta, n).copy() for n in self._heads()}

    def _heads(self):
        return ("disp", "spx") if "disp" in self.meta.output_names else ("disp_pred",)

    def postprocess(self, outputs, size, fx=None, baseline=None):
        """Decode raw semantic outputs to source-resolution disparity/depth.

        Dequantizes integer heads with their validated SCALE metadata using
        ``(raw - zero_point) * scale`` (per-channel along axis 1 for the nine
        heads, or per-tensor when a single scale is provided); float32 heads
        pass through. For ``v2.4`` and ``v2.7`` the nine ``disp`` candidates
        and full-resolution ``spx`` weights are fused by nine-channel weighted
        convex upsampling (``numpy.einsum``) into one disparity plane;
        ``v3.1`` uses the single ``disp_pred`` plane. Negative disparity is
        clamped to zero; if the plane size differs from ``size`` it is resized
        linearly to ``size`` and scaled by ``source_width / plane_width`` so
        values are in source pixels. When calibration is supplied, depth is
        ``fx * baseline / disparity`` for positive disparity and ``0``
        elsewhere.

        Args:
            outputs: Mapping of semantic output names (``disp``/``spx`` or
                ``disp_pred``) to raw NumPy arrays as returned by
                :meth:`infer`.
            size: Original source ``(width, height)``.
            fx: Optional rectified focal length in source pixels; must be
                finite and positive and supplied together with ``baseline``.
            baseline: Optional stereo baseline in metres; must be finite and
                positive and supplied together with ``fx``.

        Returns:
            A tuple ``(disparity, depth)`` of float32 NumPy arrays with shape
            ``(height, width)``; ``depth`` in metres is ``None`` when
            calibration is omitted.

        Raises:
            ValueError: If the output keys are unexpected, quantization
                metadata or output buffers are invalid, the calibration pair
                is incomplete/non-positive/non-finite, or fusion or
                restoration produces non-finite values or overflow.
        """
        if set(outputs) != set(self._heads()):
            raise ValueError("Unexpected outputs")
        decoded = {}
        for n, a in outputs.items():
            q = _quant(self.meta.output_quants.get(n), 9 if n != "disp_pred" else 1)
            decoded[n] = dequantize_tensor(_valid(a, self.meta, n), q)
        plane = (
            decoded["disp_pred"][0]
            if "disp_pred" in decoded
            else fuse(decoded["disp"], decoded["spx"])
        )
        return restore(plane, size, fx, baseline)

    def predict(self, left, right, fx=None, baseline=None):
        """Estimate source-pixel disparity and optional depth for one pair.

        Validates the calibration pair, then composes :meth:`preprocess`,
        :meth:`infer` and :meth:`postprocess` once. The stereo frames are not
        modified and no result files are written.

        Args:
            left: Rectified uint8 BGR left frame with shape ``(H, W, 3)``.
            right: Matching rectified uint8 BGR right frame.
            fx: Optional rectified focal length in source pixels; must be
                finite and positive and supplied together with ``baseline``.
            baseline: Optional stereo baseline in metres; must be finite and
                positive and supplied together with ``fx``.

        Returns:
            A tuple ``(disparity, depth)`` of float32 arrays with shape
            ``(H, W)`` in source pixels and metres respectively; ``depth`` is
            ``None`` when calibration is omitted.

        Raises:
            ValueError: If calibration, frame validation, output metadata,
                fusion or restoration checks fail.
            RuntimeError: If the board runtime is unavailable or inference
                execution fails.
        """
        validate_calibration(fx, baseline)
        tensors, size = self.preprocess(left, right)
        outputs = self.infer(tensors)
        return self.postprocess(outputs, size, fx, baseline)
