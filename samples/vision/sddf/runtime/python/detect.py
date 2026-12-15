"""Single-graph SDDF inference for the X5 OVCOD-D vocabulary."""
from pathlib import Path

import cv2
import numpy as np

from utils.py_utils.quantization import dequantize_tensor
from utils.py_utils.runtime import RuntimeSession

SIZE = 640
CLASSES = 87
STRIDES = (8, 16, 32)


def full_range_nv12(bgr):
    """Pack full-range BT.601 with area-averaged interleaved UV chroma."""
    y, v, u = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    chroma = [cv2.resize(c, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
              for c in (u, v)]
    return np.concatenate((y.ravel(), np.stack(chroma, axis=-1).ravel()))


def _grid(values, stride, channels):
    """Normalize the two logical output layouts supported by the X5 runtime."""
    side = SIZE // stride
    if values.shape == (1, channels, side, side):
        return values[0].transpose(1, 2, 0)
    if values.shape == (1, side, side, channels):
        return values[0]
    raise ValueError(f"Invalid stride-{stride} output for {channels} channels: {values.shape}")


def _level(outputs, stride, threshold):
    logits = _grid(outputs[f"logits_{stride}"], stride, CLASSES)
    regression = _grid(outputs[f"dist_{stride}"], stride, 64)
    # Preserve multiple classes per cell and compute DFL once per candidate cell.
    rows, cols = np.where(logits.max(axis=2) > np.log(threshold / (1 - threshold)))
    scores = 1 / (1 + np.exp(-np.clip(logits[rows, cols], -80, 80)))
    cell, labels = np.where(scores > threshold)
    bins = regression[rows, cols].reshape(-1, 4, 16)
    weights = np.exp(bins - bins.max(axis=-1, keepdims=True))
    distances = (weights @ np.arange(16, dtype=np.float32)) / weights.sum(axis=-1)
    centers = np.column_stack((cols, rows)) + 0.5
    corners = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:]))
    return corners[cell] * stride, scores[cell, labels], labels


class SDDFDetector:
    """Reuse one lazy board session across images. Coordinates are source pixels."""

    def __init__(self, model_path, target="x5", threshold=0.001):
        if target != "x5" or not 0 < threshold < 1:
            raise ValueError("Expected an X5 model and a score threshold in (0, 1).")
        self.session = RuntimeSession(Path(model_path), target=target)
        self.threshold = threshold

    @staticmethod
    def preprocess(image):
        """Return packed NV12 and the exact letterbox geometry of a BGR image."""
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[-1] != 3 or not image.size):
            raise ValueError("Expected a non-empty uint8 BGR image")
        height, width = image.shape[:2]
        scale = SIZE / max(height, width)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        left, top = (SIZE - w) // 2, (SIZE - h) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        canvas[top:top+h, left:left+w] = cv2.resize(image, (w, h), interpolation=method)
        return full_range_nv12(canvas), (width, height, w, h, left, top)

    def infer(self, nv12):
        """Run the one named image input and return six floating-point heads."""
        self.session.load()
        runtime = self.session.runtime
        name, = runtime.model_names
        if set(runtime.input_shapes[name]) != {"images"} or runtime.input_dtypes[name]["images"].name != "NV12":
            raise ValueError("Expected one SDDF NV12 input named images")
        outputs = self.session.run({name: {"images": nv12}})[name]
        heads = {}
        for stride in STRIDES:
            for field in ("logits", "dist"):
                key = f"{field}_{stride}"
                tensor = outputs[key]
                if not np.issubdtype(tensor.dtype, np.floating):
                    tensor = dequantize_tensor(tensor, runtime.output_quants[name][key])
                    if not np.issubdtype(tensor.dtype, np.floating):
                        raise ValueError(f"No SCALE metadata for {key}")
                heads[key] = tensor.astype(np.float32, copy=False)
        return heads

    def postprocess(self, outputs, geometry):
        """Decode DFL, undo padding, run class-wise NMS and retain up to 300."""
        width, height, w, h, left, top = geometry
        levels = [_level(outputs, s, self.threshold) for s in STRIDES]
        boxes, scores, labels = [np.concatenate(group) for group in zip(*levels)]
        boxes[:, ::2] = (boxes[:, ::2] - left) / (w / width)
        boxes[:, 1::2] = (boxes[:, 1::2] - top) / (h / height)
        order = np.argsort(-scores, kind="stable")[:30000]
        kept = []
        for label in np.unique(labels[order]):
            indices = order[labels[order] == label]
            rects = boxes[indices].copy()
            rects[:, 2:] -= rects[:, :2]
            keep = cv2.dnn.NMSBoxes(rects.tolist(), scores[indices].tolist(), self.threshold, 0.7)
            kept.extend(indices[np.asarray(keep, dtype=int).ravel()])
        kept.sort(key=lambda i: -scores[i])
        boxes[:, ::2] = boxes[:, ::2].clip(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
        return [dict(cls=int(labels[i]), score=float(scores[i]), xyxy=boxes[i].tolist())
                for i in kept[:300]]

    def predict(self, image):
        """Detect objects in a decoded uint8 BGR image."""
        data, geometry = self.preprocess(image)
        return self.postprocess(self.infer(data), geometry)
