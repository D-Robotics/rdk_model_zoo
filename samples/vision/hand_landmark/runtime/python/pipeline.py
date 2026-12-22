"""MediaPipe two-stage inference with per-call geometry and owned outputs."""

from contextlib import ExitStack
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import require_execution_target
from utils.py_utils.runtime import RuntimeSession
from utils.py_utils.runtime_meta import RuntimeMetadata

ANCHORS = np.array(
    [
        ((x + 0.5) * s, (y + 0.5) * s)
        for s, n in ((8, 2), (16, 6))
        for y in range(192 // s)
        for x in range(192 // s)
        for _ in range(n)
    ]
)


@dataclass(frozen=True)
class ROI:
    """Square in source pixels with clockwise angle in radians."""

    cx: float
    cy: float
    size: float
    rotation: float

    def matrix(self):
        """Return the crop-to-image affine, also used as warpAffine's inverse map."""
        if self.size <= 0 or not all(
            map(math.isfinite, (self.cx, self.cy, self.size, self.rotation))
        ):
            raise ValueError("Invalid hand ROI")
        a = math.cos(self.rotation) * self.size / 224
        b = math.sin(self.rotation) * self.size / 224
        return np.array(
            [[a, -b, self.cx - 112 * (a - b)], [b, a, self.cy - 112 * (a + b)]]
        )


def check_image(image):
    """Validate a non-empty HWC BGR frame."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
    ):
        raise ValueError("Expected nonempty uint8 BGR image")


def letterbox(image):
    """Fit the image in 192 pixels, preserving the exact continuous transform."""
    check_image(image)
    h, w = image.shape[:2]
    s = 192 / max(h, w)
    dx, dy = (192 - w * s) / 2, (192 - h * s) / 2
    return cv2.warpAffine(image, np.array([[s, 0, dx], [0, s, dy]]), (192, 192)), (
        s,
        dx,
        dy,
    )


def crop(image, roi=None):
    """Sample a rotated square with linear interpolation and black padding."""
    check_image(image)
    h, w = image.shape[:2]
    roi = roi or ROI(w / 2, h / 2, max(w, h), 0)
    return (
        cv2.warpAffine(
            image,
            roi.matrix(),
            (224, 224),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ),
        roi,
    )


def decode(raw, context, score_thres, nms_thres, max_hands):
    """Decode fixed-size SSD offsets and apply stable greedy box NMS."""
    scale, dx, dy = context
    scores = 1 / (
        1 + np.exp(-np.clip(raw["classificators"].ravel().astype(float), -80, 80))
    )
    boxes = []
    rois = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < score_thres:
            break
        row = raw["regressors"][0, i].astype(float)
        origin = (ANCHORS[i] - [dx, dy]) / scale
        x, y = origin + row[:2] / scale
        w, h = row[2:4] / scale
        points = row[4:].reshape(7, 2)
        vx, vy = (points[2] - points[0]) / scale
        if min(w, h) <= 0 or (vx == 0 and vy == 0):
            continue
        for u, v, bw, bh in boxes:
            iw = max(0, min(x + w / 2, u + bw / 2) - max(x - w / 2, u - bw / 2))
            ih = max(0, min(y + h / 2, v + bh / 2) - max(y - h / 2, v - bh / 2))
            if iw * ih > nms_thres * (w * h + bw * bh - iw * ih):
                break
        else:
            theta = math.atan2(vx, -vy)
            boxes.append((x, y, w, h))
            rois.append(
                ROI(
                    x + 0.5 * h * math.sin(theta),
                    y - 0.5 * h * math.cos(theta),
                    2.6 * max(w, h),
                    theta,
                )
            )
            if len(rois) == max_hands:
                break
    return rois


def restore(raw, roi, hand_thres):
    """Filter by presence and project 21 XYZ points to source pixel units."""
    flag = float(raw["hand_flag"].item())
    if flag < hand_thres:
        return None
    right = float(raw["handedness"].item())
    xyz = raw["landmarks"].reshape(21, 3).astype(float)
    matrix = roi.matrix()
    xyz[:, :2] = xyz[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    xyz[:, 2] *= roi.size / 224
    return dict(
        label="Right" if right >= 0.5 else "Left",
        handedness=right,
        hand_flag=flag,
        landmarks=xyz.tolist(),
    )


def bind(meta, size, outputs, target):
    """Require named NV12 inputs and unquantized float graph outputs."""
    if (
        len(meta.model_names) > 1
        or len(meta.output_names) != len(outputs)
        or set(meta.output_names) != set(outputs)
    ):
        raise ValueError("Unexpected graph outputs")
    for name, shape in outputs.items():
        q = meta.output_quants.get(name)
        kind = (
            q.get("quant_type")
            if isinstance(q, dict)
            else getattr(q, "quant_type", None)
        )
        if (
            meta.output_shapes.get(name) not in (shape, shape + (1,) * (4 - len(shape)))
            or meta.output_dtypes.get(name) != "float32"
            or getattr(kind, "name", str(kind)) not in ("None", "NONE", "0")
        ):
            raise ValueError(f"Expected unquantized float32 {name} {shape}")
    names = meta.input_names
    for name in names:
        q = meta.input_quants.get(name)
        kind = (
            q.get("quant_type")
            if isinstance(q, dict)
            else getattr(q, "quant_type", None)
        )
        if getattr(kind, "name", str(kind)) not in ("None", "NONE", "0"):
            raise ValueError(f"Unexpected quantization on {name}")
    if target == "x5":
        if (
            tuple(names) != ("image",)
            or meta.input_dtypes["image"] not in ("nv12", "uint8")
            or meta.input_shapes["image"]
            not in (
                (1, 3, size, size),
                (1, size, size, 3),
                (1, size * 3 // 2, size, 1),
                (size * 3 // 2, size),
                (1, 1, size * 3 // 2, size),
            )
        ):
            raise ValueError("Expected packed image NV12")
        return names
    mapping = {n.lower().replace("_", ""): n for n in names}
    if len(names) != 2 or set(mapping) != {"imagey", "imageuv"}:
        raise ValueError("Expected split image Y and UV")
    y, uv = mapping["imagey"], mapping["imageuv"]
    if (
        meta.input_shapes[y] != (1, size, size, 1)
        or meta.input_shapes[uv] != (1, size // 2, size // 2, 2)
        or any(meta.input_dtypes[n] != "uint8" for n in names)
    ):
        raise ValueError("Invalid NV12 planes")
    return y, uv


class Stage:
    """One serial board session, or a reference RGB session for the evaluator."""

    def __init__(self, path, target):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.session = self.reference = None
        if target == "onnx":
            import onnxruntime as ort

            self.reference = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            return
        target = require_execution_target(target)
        if path.suffix != (".bin" if target == "x5" else ".hbm"):
            raise ValueError("Model suffix does not match target")
        self.session = RuntimeSession(path, target=target)
        try:
            self.session.load()
            self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
            self.names = bind(self.meta, self.size, self.outputs, target)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release the board runtime once, including partial initialization."""
        session, self.session = self.session, None
        self.reference = None
        if session and session.loaded:
            close = getattr(session.runtime, "close", None)
            if close:
                close()

    def _prepare(self, image):
        if self.reference is not None:
            return {
                "image": image[None, :, :, ::-1]
                .transpose(0, 3, 1, 2)
                .astype(np.float32)
                / 255
            }
        y, uv = bgr_to_nv12_planes(image)
        if len(self.names) == 2:
            return dict(zip(self.names, (y, uv)))
        packed = np.concatenate((y.ravel(), uv.ravel()))
        shape = self.meta.input_shapes["image"]
        return {
            "image": packed.reshape(shape) if np.prod(shape) == packed.size else packed
        }

    def infer(self, tensors):
        """Run named tensors and return owned, finite float32 heads."""
        if self.reference is not None:
            raw = dict(
                zip(self.outputs, self.reference.run(list(self.outputs), tensors))
            )
        else:
            if self.session is None:
                raise RuntimeError("Stage closed")
            name = self.meta.model_name
            result = self.session.run({name: tensors})
            if set(result) != {name}:
                raise ValueError("Unexpected model")
            raw = result[name]
        if set(raw) != set(self.outputs):
            raise ValueError("Unexpected outputs")
        heads = {}
        for key, shape in self.outputs.items():
            a = np.asarray(raw[key])
            if a.dtype != np.float32:
                raise ValueError(f"Invalid dtype for {key}")
            if self.reference is None and a.shape != self.meta.output_shapes[key]:
                # UCP may expose aligned storage, e.g. 128 bytes for 18 floats.
                physical = self.meta.output_shapes[key]
                strides = self.meta.output_strides.get(key, ())
                if len(strides) != len(physical) or not a.flags.c_contiguous:
                    raise ValueError(f"Invalid storage for {key}")
                span = a.itemsize
                for n, step in reversed(list(zip(physical, strides))):
                    if step < span or step % a.itemsize:
                        raise ValueError(f"Invalid stride for {key}")
                    span += (n - 1) * step
                if span > a.nbytes:
                    raise ValueError(f"Short buffer for {key}")
                a = np.ndarray(physical, dtype=a.dtype, buffer=a, strides=strides)
            if (
                a.shape not in (shape, shape + (1,) * (4 - len(shape)))
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"Invalid {key}")
            heads[key] = a.reshape(shape).copy()
        return heads


class PalmDetector(Stage):
    """192px palm graph with 2016 raw box/keypoint offsets and logits."""

    size = 192
    outputs = {"regressors": (1, 2016, 18), "classificators": (1, 2016, 1)}

    def preprocess(self, image):
        """Return named tensors and (scale, left, top) in network pixels."""
        pixels, context = letterbox(image)
        return self._prepare(pixels), context

    def postprocess(self, raw, context, score_thres=0.5, nms_thres=0.3, max_hands=2):
        """Return rotated squares in descending palm score order."""
        return decode(raw, context, score_thres, nms_thres, max_hands)

    def predict(self, image, score_thres=0.5, nms_thres=0.3, max_hands=2):
        """Detect at most max_hands candidate regions."""
        tensors, context = self.preprocess(image)
        return self.postprocess(
            self.infer(tensors), context, score_thres, nms_thres, max_hands
        )


class HandLandmark(Stage):
    """224px regression with presence and handedness probabilities."""

    size = 224
    outputs = {"landmarks": (1, 63), "hand_flag": (1, 1), "handedness": (1, 1)}

    def preprocess(self, image, roi=None):
        """Return named tensors and the sampled square."""
        pixels, context = crop(image, roi)
        return self._prepare(pixels), context

    def postprocess(self, raw, context, hand_thres=0.5):
        """Return a projected hand dictionary or None."""
        return restore(raw, context, hand_thres)

    def predict(self, image, roi=None, hand_thres=0.5):
        """Estimate one crop, defaulting to the whole frame."""
        tensors, context = self.preprocess(image, roi)
        return self.postprocess(self.infer(tensors), context, hand_thres)


class HandPipeline:
    """Own two serial sessions and keep all geometry local to a prediction.

    Args:
        palm_model: Detector file, or None for already oriented crops.
        landmark_model: Path to the 224-pixel regression graph.
        target: Board identifier, auto, or onnx for reference evaluation.

    Raises:
        ValueError: Hardware, format or named tensor metadata does not match.
        FileNotFoundError: A required graph is missing.
    """

    def __init__(self, palm_model, landmark_model, target="auto"):
        self.stack = ExitStack()
        try:
            self.palm = None
            if palm_model is not None:
                self.palm = PalmDetector(palm_model, target)
                self.stack.callback(self.palm.close)
            self.landmark = HandLandmark(landmark_model, target)
            self.stack.callback(self.landmark.close)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release stages in reverse order."""
        self.stack.close()

    def predict(
        self, image, score_thres=0.5, nms_thres=0.3, hand_thres=0.5, max_hands=2
    ):
        """Run detection followed by sequential landmark regression.

        Args:
            image: Nonempty HWC uint8 BGR image.
            score_thres: Minimum palm probability.
            nms_thres: Maximum retained pairwise palm IoU.
            hand_thres: Minimum hand presence.
            max_hands: Positive proposal count before hand filtering.

        Returns:
            Owned dictionaries with 21 source-pixel XYZ triples, label,
            right-hand probability and presence. No matches returns [].
        """
        if (
            not isinstance(max_hands, int)
            or max_hands < 1
            or not all(0 <= x <= 1 for x in (score_thres, nms_thres, hand_thres))
        ):
            raise ValueError("Invalid thresholds or max_hands")
        regions = (
            self.palm.predict(image, score_thres, nms_thres, max_hands)
            if self.palm
            else [None]
        )
        hands = []
        for region in regions:
            hand = self.landmark.predict(image, region, hand_thres)
            if hand is not None:
                hands.append(hand)
        return hands
