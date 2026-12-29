# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Detect camouflaged objects with the 87-class SDDF graph on RDK X5.

Letterbox a BGR frame, run packed NV12 through the BPU, then decode the
three detection scales into boxes in the original image.
"""
from pathlib import Path

import cv2
import numpy as np

from utils.py_utils.quantization import dequantize_tensor
from utils.py_utils.runtime import RuntimeSession

SIZE = 640
CLASSES = 87
STRIDES = (8, 16, 32)


def full_range_nv12(bgr):
    """Pack the model's full-range BT.601 input.

    Args:
        bgr: Letterboxed uint8 BGR canvas of shape (640, 640, 3).

    Returns:
        Flat uint8 array of 614400 bytes, Y followed by interleaved UV.

    Raises:
        cv2.error: If OpenCV cannot convert the input.
    """
    # OpenCV returns Cr before Cb. NV12 pairs Cb (U) with Cr (V) per 2x2 block.
    y, v, u = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    chroma = [cv2.resize(c, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
              for c in (u, v)]
    return np.concatenate((y.ravel(), np.stack(chroma, axis=-1).ravel()))


def _grid(values, stride, channels):
    """Normalize the two logical output layouts supported by the X5 runtime."""
    side = SIZE // stride
    # Index both heads by row and column regardless of their channel axis.
    if values.shape == (1, channels, side, side):
        return values[0].transpose(1, 2, 0)
    if values.shape == (1, side, side, channels):
        return values[0]
    raise ValueError(f"Invalid stride-{stride} output for {channels} channels: {values.shape}")


def _level(outputs, stride, threshold):
    logits = _grid(outputs[f"logits_{stride}"], stride, CLASSES)
    regression = _grid(outputs[f"dist_{stride}"], stride, 64)

    # Reject cells in logit space, then keep every class above the sigmoid cutoff.
    rows, cols = np.where(logits.max(axis=2) > np.log(threshold / (1 - threshold)))
    scores = 1 / (1 + np.exp(-np.clip(logits[rows, cols], -80, 80)))
    cell, labels = np.where(scores > threshold)

    # Each cell shares one box across classes. Decode four 16-bin DFL
    # distributions as expected distances from the cell center in grid units.
    bins = regression[rows, cols].reshape(-1, 4, 16)
    weights = np.exp(bins - bins.max(axis=-1, keepdims=True))
    distances = (weights @ np.arange(16, dtype=np.float32)) / weights.sum(axis=-1)
    centers = np.column_stack((cols, rows)) + 0.5
    corners = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:]))
    return corners[cell] * stride, scores[cell, labels], labels


class SDDFDetector:
    """Detect objects in uint8 BGR frames with one reusable X5 session.

    Attributes:
        session: RuntimeSession loaded on the first call to infer.
        threshold: Exclusive lower bound on per-class sigmoid scores.
    """

    def __init__(self, model_path, target="x5", threshold=0.001):
        """Configure a detector without loading the board SDK.

        Args:
            model_path: Path to a compiled SDDF BIN for RDK X5.
            target: Board identifier, always "x5".
            threshold: Sigmoid score cutoff in the open interval (0, 1).

        Returns:
            None. The detector loads the graph on first inference.

        Raises:
            ValueError: If the target or score threshold is invalid.
            TypeError: If model_path is not a string or path-like object.
        """
        if target != "x5" or not 0 < threshold < 1:
            raise ValueError("Expected an X5 model and a score threshold in (0, 1).")
        self.session = RuntimeSession(Path(model_path), target=target)
        self.threshold = threshold

    def close(self):
        """Release the underlying BPU runtime session if loaded."""
        session, self.session = self.session, None
        if session is not None and session.loaded:
            close_fn = getattr(session.runtime, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self):
        """Return this detector for use in a ``with`` block."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Release runtime resources when exiting a ``with`` block."""
        self.close()
        return False

    @staticmethod
    def preprocess(image):
        """Letterbox one source image and pack its NV12 planes.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            A tuple (nv12, geometry). The packed uint8 array has shape (614400,).
            Geometry is (W, H, resized_width, resized_height, left, top) in pixels.
            The offsets locate the resized image on the 640x640 canvas.

        Raises:
            ValueError: If image is empty or has the wrong shape or dtype.
        """
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[-1] != 3 or not image.size):
            raise ValueError("Expected a non-empty uint8 BGR image")

        # Keep the integer resize dimensions so decoding can undo rounding on each axis.
        height, width = image.shape[:2]
        scale = SIZE / max(height, width)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        left, top = (SIZE - w) // 2, (SIZE - h) // 2

        # Use area averaging when shrinking and leave the gray border untouched.
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        canvas[top:top+h, left:left+w] = cv2.resize(image, (w, h), interpolation=method)
        return full_range_nv12(canvas), (width, height, w, h, left, top)

    def infer(self, nv12):
        """Run one X5 forward pass and convert integer outputs to float32.

        Args:
            nv12: Packed uint8 array of shape (614400,) from preprocess.

        Returns:
            A dict of float32 logits_S (87 channels) and dist_S (64 channels)
            for S in {8, 16, 32}. Each head is (1, C, N, N) or (1, N, N, C),
            where N = 640 // S. Float32 arrays may share SDK storage.

        Raises:
            ValueError: If board identity, input binding or scales are invalid.
            KeyError: If an output name or quantization descriptor is missing.
            RuntimeError: If the board SDK cannot load or run the model.
        """
        # Bind by graph and tensor name after the lazy X5 identity check.
        self.session.load()
        runtime = self.session.runtime
        name, = runtime.model_names
        if set(runtime.input_shapes[name]) != {"images"} or runtime.input_dtypes[name]["images"].name != "NV12":
            raise ValueError("Expected one SDDF NV12 input named images")
        outputs = self.session.run({name: {"images": nv12}})[name]

        # Pair classification and distance heads by stride, independent of SDK order.
        heads = {}
        for stride in STRIDES:
            for field in ("logits", "dist"):
                key = f"{field}_{stride}"
                tensor = outputs[key]
                # Apply SCALE and zero point only to integer tensors.
                if not np.issubdtype(tensor.dtype, np.floating):
                    tensor = dequantize_tensor(tensor, runtime.output_quants[name][key])
                    if not np.issubdtype(tensor.dtype, np.floating):
                        raise ValueError(f"No SCALE metadata for {key}")
                heads[key] = tensor.astype(np.float32, copy=False)
        return heads

    def postprocess(self, outputs, geometry):
        """Decode all three scales and suppress overlaps within each class.

        Args:
            outputs: Six float32 heads from infer, with batch size one and
                spatial sizes 80x80, 40x40 and 20x20 in NCHW or NHWC layout.
            geometry: (W, H, resized_width, resized_height, left, top) in
                pixels from preprocess for this same frame.

        Returns:
            Up to 300 dicts sorted by descending sigmoid score, or an empty
            list. Each has an integer cls (0-86), float score and float xyxy
            corners [left, top, right, bottom] clipped to source pixel bounds.

        Raises:
            KeyError: If a required head is absent.
            ValueError: If a head shape or geometry tuple length is invalid.
        """
        width, height, w, h, left, top = geometry
        levels = [_level(outputs, s, self.threshold) for s in STRIDES]
        boxes, scores, labels = [np.concatenate(group) for group in zip(*levels)]

        # Remove canvas padding before scaling the corners back to source pixels.
        boxes[:, ::2] = (boxes[:, ::2] - left) / (w / width)
        boxes[:, 1::2] = (boxes[:, 1::2] - top) / (h / height)

        # Cap work across all scales before separating candidates by class.
        order = np.argsort(-scores, kind="stable")[:30000]
        kept = []
        for label in np.unique(labels[order]):
            indices = order[labels[order] == label]
            # OpenCV NMS expects (x, y, width, height). Keep xyxy for the result.
            rects = boxes[indices].copy()
            rects[:, 2:] -= rects[:, :2]
            keep = cv2.dnn.NMSBoxes(rects.tolist(), scores[indices].tolist(), self.threshold, 0.7)
            kept.extend(indices[np.asarray(keep, dtype=int).ravel()])

        # Clip after NMS so boxes crossing the image boundary retain their original IoU.
        kept.sort(key=lambda i: -scores[i])
        boxes[:, ::2] = boxes[:, ::2].clip(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
        return [dict(cls=int(labels[i]), score=float(scores[i]), xyxy=boxes[i].tolist())
                for i in kept[:300]]

    def predict(self, image):
        """Run preprocessing, BPU inference and decoding for one frame.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            A list of up to 300 detections in descending score order, empty
            if none survive. Each dict contains cls (int, 0-86), score (float)
            and xyxy (four floats in original image pixels, top-left first).

        Raises:
            ValueError: If the image, target or tensor metadata is invalid.
            KeyError: If the graph lacks a required output or descriptor.
            RuntimeError: If the X5 SDK fails to load or execute the graph.
        """
        data, geometry = self.preprocess(image)
        return self.postprocess(self.infer(data), geometry)
