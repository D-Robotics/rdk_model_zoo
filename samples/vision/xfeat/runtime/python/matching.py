# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""XFeat CNN on packed X5 and split UCP NV12."""

from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import require_execution_target
from utils.py_utils.quantization import validate_scale_quantization, dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from utils.py_utils.runtime_meta import RuntimeMetadata
from .cli import check_path
from .preprocessing import encode

NAMES = ("feats", "keypoints", "reliability")
CHANNELS = (64, 65, 1)


def sample(grid, x, y):
    """Bilinearly sample CHW at model pixel centers with border replication."""
    u = np.clip((x + 0.5) / 8 - 0.5, 0, 79)
    v = np.clip((y + 0.5) / 8 - 0.5, 0, 59)
    i, j = u.astype(int), v.astype(int)
    r, b = np.minimum(i + 1, 79), np.minimum(j + 1, 59)
    dx, dy = u - i, v - j
    return (
        (grid[:, j, i] * (1 - dx) + grid[:, j, r] * dx) * (1 - dy)
        + (grid[:, b, i] * (1 - dx) + grid[:, b, r] * dx) * dy
    ).T


def decode(outputs, context, max_kpts=1024):
    """Decode three float32 NCHW heads into owned source-space features."""
    w, h = context
    if min(w, h) <= 0 or len(outputs) != 3 or not 1 <= max_kpts <= 307200:
        raise ValueError("Invalid geometry, count or heads")
    for a, c in zip(outputs, CHANNELS):
        if (
            a.dtype != np.float32
            or a.shape != (1, c, 60, 80)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid CNN output")
    feats, k, rel = (a[0] for a in outputs)
    logits = k.astype(np.float64)
    prob = np.exp(logits - logits.max(0))
    prob /= prob.sum(0)
    heat = prob[:64].reshape(8, 8, 60, 80).transpose(2, 0, 3, 1).reshape(480, 640)
    y, x = np.nonzero(
        (heat >= 0.05) & (heat == cv2.dilate(heat, np.ones((3, 3), np.uint8)))
    )
    scores = (heat[y, x] * sample(rel, x, y)[:, 0]).astype(np.float32)
    order = np.argsort(-scores, kind="stable")[:max_kpts]
    x, y = x[order], y[order]
    d = sample(feats, x, y)
    norms = np.sqrt(np.cumsum(d * d, axis=1)[:, -1:])
    desc = (d / np.maximum(norms, 1e-12)).astype(np.float32)
    return dict(
        keypoints=np.column_stack((x * w / 640, y * h / 480)).astype(np.float32),
        scores=scores[order],
        descriptors=desc,
    )


def mnn(a, b, min_cossim):
    """Compute mutual dot-product maxima in bounded tiles. First index wins ties."""
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not -1 <= min_cossim <= 1
    ):
        raise ValueError("Invalid descriptor shapes or cosine limit")
    rows, cols = np.flatnonzero(a.any(1)), np.flatnonzero(b.any(1))
    a, b = a[rows].astype(np.float64), b[cols].astype(np.float64)
    left, right = np.full(len(a), -np.inf), np.full(len(b), -np.inf)
    li, ri = np.zeros(len(a), int), np.zeros(len(b), int)
    for i in range(0, len(a), 512):
        for j in range(0, len(b), 512):
            x, y = a[i : i + 512], b[j : j + 512]
            dots = x @ y.T
            # BLAS can reorder additions. Rescore all possible row and column
            # winners in channel order before comparing ties or the threshold.
            # For unit vectors the dot-product error is <= gamma_d by Cauchy-Schwarz.
            scale = max(
                1.0, np.linalg.norm(x, axis=1).max() * np.linalg.norm(y, axis=1).max()
            )
            margin = 4 * x.shape[1] * np.finfo(np.float64).eps * scale
            u, v = np.nonzero(
                (dots >= dots.max(axis=1, keepdims=True) - margin)
                | (dots >= dots.max(axis=0, keepdims=True) - margin)
            )
            for start in range(0, len(u), 4096):
                r, c = u[start : start + 4096], v[start : start + 4096]
                dots[r, c] = np.cumsum(x[r] * y[c], axis=1)[:, -1]
            for matrix, start, offset, values, indices in (
                (dots, i, j, left, li),
                (dots.T, j, i, right, ri),
            ):
                best = matrix.argmax(1)
                idx = np.arange(len(best))
                score = matrix[idx, best]
                keep = score > values[start + idx]
                values[start + idx[keep]] = score[keep]
                indices[start + idx[keep]] = offset + best[keep]
    i = np.flatnonzero(left >= min_cossim)
    i = i[ri[li[i]] == i]
    return np.column_stack((rows[i], cols[li[i]])), left[i]


def match(first, second, min_cossim=0.82, ransac_thresh=3.0):
    """Estimate image0 to image1 homography, retaining failed pairs."""
    if not 0 < ransac_thresh < np.inf:
        raise ValueError("Invalid RANSAC threshold")
    idx, cos = mnn(first["descriptors"], second["descriptors"], min_cossim)
    p, q = first["keypoints"][idx[:, 0]], second["keypoints"][idx[:, 1]]
    H = None
    mask = np.zeros(len(idx), bool)
    if len(idx) >= 4:
        candidate, m = cv2.findHomography(p, q, cv2.RANSAC, ransac_thresh)
        if candidate is not None and np.isfinite(candidate).all() and m.sum() >= 4:
            H, mask = candidate, m.ravel().astype(bool)
    return dict(
        match_count=len(idx),
        inlier_count=int(mask.sum()),
        homography=H,
        indices=idx,
        cosines=cos,
        points0=p,
        points1=q,
        inliers=mask,
    )


def bind(m, target):
    """Validate graph names, geometry and scale descriptors before inference."""
    w, h = 640, 480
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
    for n, c in zip(NAMES, CHANNELS):
        dtype = m.output_dtypes.get(n)
        shape = (1, c, 60, 80)
        if m.output_shapes.get(n) != shape or dtype not in (
            "float32",
            "int8",
            "int16",
            "int32",
        ):
            raise ValueError("Invalid output shape or dtype")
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
                raise ValueError("Expected per-channel scales")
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


class XFeat:
    """One synchronous session per worker. Stage outputs survive close()."""

    def __init__(self, model_path, target="auto", max_kpts=1024):
        """Load and bind a single graph to a recognized local board.

        Args:
            model_path: Local compiled BIN or HBM graph.
            target: Explicit board ID or auto for hardware detection.
            max_kpts: Upper bound on sparse features.

        Raises:
            ValueError: Board, suffix or tensor metadata mismatch.
            FileNotFoundError: The graph does not exist.
            RuntimeError: The board SDK is unavailable or fails to load.
        """
        self.max_kpts = max_kpts
        target = require_execution_target(target)
        check_path(model_path, target)
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        if not 1 <= max_kpts <= 307200:
            raise ValueError("Invalid max_kpts")
        self.session = RuntimeSession(str(model_path), target=target)
        try:
            self.session.load()
            if len(self.session.runtime.model_names) != 1:
                raise ValueError("Expected exactly one XFeat model")
            self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
            self.names, self.quants = bind(self.meta, target)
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

    def preprocess(self, image):
        """Prepare named uint8 NV12 arrays and source size context.

        Args:
            image: HWC BGR uint8 source frame.

        Returns:
            Owned packed bytes or Y and UV arrays, and (width, height).
        """
        crop, context = encode(image), image.shape[1::-1]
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
            Owned NCHW float32 feats, keypoints and reliability.

        Raises:
            ValueError: Unexpected tensor names, types or storage.
            RuntimeError: Closed session or execution failure.
        """
        if self.session is None:
            raise RuntimeError("Closed XFeat")
        w, h = 640, 480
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
            dequantize_tensor(
                _valid(result[name][n], self.meta, n), self.quants[n]
            ).copy()
            for n in NAMES
        )

    def postprocess(self, outputs, context):
        """Decode sparse features.

        Args:
            outputs: Owned NCHW arrays from infer.
            context: Source width and height from preprocess.

        Returns:
            Float32 keypoints (N,2), scores (N,) and descriptors (N,64).
        """
        return decode(outputs, context, self.max_kpts)

    def predict(self, image):
        """Extract one independent feature set from a BGR frame."""
        tensors, context = self.preprocess(image)
        outputs = self.infer(tensors)
        return self.postprocess(outputs, context)
