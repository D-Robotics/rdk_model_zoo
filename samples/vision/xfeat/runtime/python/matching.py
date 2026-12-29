# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract sparse XFeat features from NV12 and match original-image keypoints."""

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
    """Interpolate a stride-8 grid at model pixel centers.

    Args:
        grid: Float32 descriptor or reliability map (C, 60, 80).
        x: Horizontal model pixel positions (N,).
        y: Vertical model pixel positions (N,).

    Returns:
        Samples (N, C) with replicated borders, float64 for integer coordinates.
    """
    # Align pixel centers before clamping to the first and last grid cells.
    u = np.clip((x + 0.5) / 8 - 0.5, 0, 79)
    v = np.clip((y + 0.5) / 8 - 0.5, 0, 59)
    i, j = u.astype(int), v.astype(int)
    r, b = np.minimum(i + 1, 79), np.minimum(j + 1, 59)
    # Blend left and right neighbors in each row, then interpolate between rows.
    dx, dy = u - i, v - j
    return (
        (grid[:, j, i] * (1 - dx) + grid[:, j, r] * dx) * (1 - dy)
        + (grid[:, b, i] * (1 - dx) + grid[:, b, r] * dx) * dy
    ).T


def decode(outputs, context, max_kpts=1024):
    """Recover sparse keypoints and aligned descriptor rows from three CNN heads.

    Args:
        outputs: Float32 NCHW (1, C, 60, 80) feature, keypoint and reliability
            tensors with C equal to 64, 65 and 1, respectively.
        context: Original (width, height) in pixels.
        max_kpts: Maximum number of peaks to return, from 1 to 307200.

    Returns:
        Float32 arrays keyed by keypoints (N, 2) in source (x, y) pixels,
        scores (N,) in descending order and descriptors (N, 64).

    Raises:
        ValueError: Invalid source size, limit, head shape, dtype or values.
    """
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
    # Include the background logit in the stable softmax for each 8×8 cell.
    logits = k.astype(np.float64)
    prob = np.exp(logits - logits.max(0))
    prob /= prob.sum(0)
    # Scatter the 64 foreground channels into their row-major pixel positions.
    heat = prob[:64].reshape(8, 8, 60, 80).transpose(2, 0, 3, 1).reshape(480, 640)
    # 3×3 non-maximum suppression keeps equal peaks in row-major order.
    y, x = np.nonzero(
        (heat >= 0.05) & (heat == cv2.dilate(heat, np.ones((3, 3), np.uint8)))
    )
    # Weight peaks by interpolated reliability. Stable sorting breaks ties by y, then x.
    scores = (heat[y, x] * sample(rel, x, y)[:, 0]).astype(np.float32)
    order = np.argsort(-scores, kind="stable")[:max_kpts]
    x, y = x[order], y[order]
    # Sample only the retained descriptors, then L2-normalize each row.
    # The norm floor leaves zero vectors at zero for exclusion during matching.
    d = sample(feats, x, y)
    norms = np.sqrt(np.cumsum(d * d, axis=1)[:, -1:])
    desc = (d / np.maximum(norms, 1e-12)).astype(np.float32)
    return dict(
        # Undo the direct resize with independent horizontal and vertical ratios.
        keypoints=np.column_stack((x * w / 640, y * h / 480)).astype(np.float32),
        scores=scores[order],
        descriptors=desc,
    )


def mnn(a, b, min_cossim):
    """Match nonzero descriptors that choose each other as nearest neighbors.

    Args:
        a: First image's L2-normalized float32 descriptors (N, D), D=64 for XFeat.
        b: Second image's descriptors (K, D) with the same normalization.
        min_cossim: Inclusive cosine threshold in [-1, 1].

    Returns:
        Integer row pairs (M, 2) indexing a and b, and float64 cosines (M,).
        Equal similarities favor the first index in each direction.

    Raises:
        ValueError: Inputs are not compatible matrices or the threshold is invalid.
    """
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not -1 <= min_cossim <= 1
    ):
        raise ValueError("Invalid descriptor shapes or cosine limit")
    # Exclude zero vectors with undefined cosine and retain the original row IDs.
    rows, cols = np.flatnonzero(a.any(1)), np.flatnonzero(b.any(1))
    a, b = a[rows].astype(np.float64), b[cols].astype(np.float64)
    left, right = np.full(len(a), -np.inf), np.full(len(b), -np.inf)
    li, ri = np.zeros(len(a), int), np.zeros(len(b), int)
    # Track both directions in 512×512 tiles instead of materializing N×K scores.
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
                # Strict improvement preserves earlier indices across tile boundaries.
                keep = score > values[start + idx]
                values[start + idx[keep]] = score[keep]
                indices[start + idx[keep]] = offset + best[keep]
    # Require both the cosine cutoff and the reverse lookup b[j] → a[i].
    i = np.flatnonzero(left >= min_cossim)
    i = i[ri[li[i]] == i]
    return np.column_stack((rows[i], cols[li[i]])), left[i]


def match(first, second, min_cossim=0.82, ransac_thresh=3.0):
    """Match two feature sets and fit a homography from the first view to the second.

    Args:
        first: Reference features from predict, including float32 (N, 2)
            source keypoints and corresponding (N, 64) descriptors.
        second: Target features in the same format, possibly with a different count.
        min_cossim: Inclusive mutual nearest-neighbor cosine threshold in [-1, 1].
        ransac_thresh: Positive reprojection tolerance in target pixels.

    Returns:
        A dict with integer indices (M, 2), float64 cosines (M,), float32
        points0 and points1 (M, 2), boolean inliers (M,), match_count and
        inlier_count. The float64 (3, 3) homography is None on fit failure.

    Raises:
        ValueError: Descriptor shapes or matching thresholds are invalid.
    """
    if not 0 < ransac_thresh < np.inf:
        raise ValueError("Invalid RANSAC threshold")
    idx, cos = mnn(first["descriptors"], second["descriptors"], min_cossim)
    p, q = first["keypoints"][idx[:, 0]], second["keypoints"][idx[:, 1]]
    # Keep every MNN pair even when fewer than four inliers support a homography.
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
    """Bind physical NV12 input names and output quantization by semantic role.

    Args:
        m: RuntimeMetadata for one compiled XFeat graph.
        target: Resolved board ID for packed X5 or split S series NV12.

    Returns:
        Ordered input names and a mapping from head names to SCALE metadata
        for integer tensors or None for unquantized float32 tensors.

    Raises:
        ValueError: Names, shapes, dtypes or quantization violate the graph layout.
    """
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
        # Bind Y before UV even if the SDK enumerates the chroma plane first.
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
            # In NCHW the scale vector must follow the channel axis.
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
        # Check each byte stride from the inside out before viewing a padded SDK buffer.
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
    """Extract sparse features with one synchronous board session per worker.

    Call predict once per image and pass both results to match for a pair.
    Stage outputs own their storage and remain valid after close().

    Args:
        model_path: Compiled X5 .bin or S series .hbm file.
        target: Board ID or "auto" for local detection.
        max_kpts: Maximum features per image in [1, 307200].

    Raises:
        FileNotFoundError: The compiled model is missing.
        ValueError: Board, point limit or tensor metadata is incompatible.
        RuntimeError: The board SDK cannot load the graph.
    """

    def __init__(self, model_path, target="auto", max_kpts=1024):
        """Load and bind a single graph to a recognized local board.

        Args:
            model_path: Local compiled BIN or HBM graph.
            target: Explicit board ID or auto for hardware detection.
            max_kpts: Per-image point limit in [1, 307200].

        Raises:
            ValueError: Invalid board, suffix, point limit or graph metadata.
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
        # Reuse one bound graph across frames and close it if a metadata check fails.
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
        """Encode a frame as NV12 and retain its original geometry.

        Args:
            image: Nonempty uint8 BGR image (H, W, 3).

        Returns:
            A pair of a named uint8 tensor dict and (W, H) in source pixels.
            X5 uses 460800 packed bytes. S series uses Y (1, 480, 640, 1)
            and interleaved UV (1, 240, 320, 2).

        Raises:
            ValueError: The frame is empty or has an invalid dtype or layout.
        """
        crop, context = encode(image), image.shape[1::-1]
        y, uv = bgr_to_nv12_planes(crop)
        if len(self.names) == 2:
            return dict(zip(self.names, (y.copy(), uv.copy()))), context
        # X5 expects Y followed by UV even when the SDK reports a logical RGB shape.
        data = np.concatenate((y.ravel(), uv.ravel()))
        shape = self.meta.input_shapes["image"]
        if np.prod(shape) == data.size:
            data.shape = shape
        return {"image": data}, context

    def infer(self, tensors):
        """Run one BPU inference and detach the three decoded heads from SDK memory.

        Args:
            tensors: Named contiguous uint8 NV12 arrays returned by preprocess.

        Returns:
            Owned float32 NCHW arrays (1, C, 60, 80) in feats, keypoints and
            reliability order with C equal to 64, 65 and 1, respectively.

        Raises:
            ValueError: Input or output names, shapes, dtypes or storage are invalid.
            RuntimeError: The session is closed or the SDK fails to execute.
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
        # Strip alignment padding before dequantization and copy even float32 views.
        return tuple(
            dequantize_tensor(
                _valid(result[name][n], self.meta, n), self.quants[n]
            ).copy()
            for n in NAMES
        )

    def postprocess(self, outputs, context):
        """Decode heatmap peaks and sample descriptors in the same feature order.

        Args:
            outputs: Float32 (1, C, 60, 80) heads from infer with C=64, 65 and 1.
            context: Original (width, height) from the same call to preprocess.

        Returns:
            Float32 keypoints (N, 2) in original (x, y) pixels, reliability-weighted
            scores (N,) and L2-normalized descriptors (N, 64) in a dict.

        Raises:
            ValueError: Source geometry or CNN head shape, dtype or values are invalid.
        """
        return decode(outputs, context, self.max_kpts)

    def predict(self, image):
        """Extract one feature set for use on its own or as either input to match.

        Args:
            image: Nonempty uint8 BGR frame (H, W, 3).

        Returns:
            A dict of independent float32 arrays with 0 <= N <= max_kpts rows.
            The keypoints (N, 2) give original (x, y) pixel coordinates.
            The corresponding scores (N,) include reliability weights and
            descriptors (N, 64) hold L2-normalized feature vectors.

        Raises:
            ValueError: The image or a model tensor violates the expected format.
            RuntimeError: The session is closed or BPU inference fails.
        """
        tensors, context = self.preprocess(image)
        outputs = self.infer(tensors)
        return self.postprocess(outputs, context)
