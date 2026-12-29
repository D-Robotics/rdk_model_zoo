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

# Match SSD row order: 24×24 cells with two anchors, then 12×12 with six.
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
    """Square hand crop in the original image.

    Attributes:
        cx: Horizontal center in pixels from the left.
        cy: Vertical center in pixels from the top.
        size: Side length in source pixels.
        rotation: Clockwise radians from the upright orientation.
    """

    cx: float
    cy: float
    size: float
    rotation: float

    def matrix(self):
        """Map the 224-pixel crop back to the original image.

        Returns:
            Float64 affine matrix (2, 3) mapping (x, y, 1) to source XY.

        Raises:
            ValueError: The side is nonpositive or any ROI value is nonfinite.
        """
        if self.size <= 0 or not all(
            map(math.isfinite, (self.cx, self.cy, self.size, self.rotation))
        ):
            raise ValueError("Invalid hand ROI")
        # Map crop center (112, 112) to (cx, cy) with image Y increasing downward.
        a = math.cos(self.rotation) * self.size / 224
        b = math.sin(self.rotation) * self.size / 224
        return np.array(
            [[a, -b, self.cx - 112 * (a - b)], [b, a, self.cy - 112 * (a + b)]]
        )


def check_image(image):
    """Check a frame before computing its scale or converting colors.

    Args:
        image: Nonempty uint8 BGR array (H, W, 3).

    Raises:
        ValueError: The array has the wrong shape, dtype or size.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
    ):
        raise ValueError("Expected nonempty uint8 BGR image")


def letterbox(image):
    """Fit the full frame inside the square detector input.

    Args:
        image: Nonempty uint8 BGR array (H, W, 3).

    Returns:
        A uint8 BGR array (192, 192, 3) and (scale, left, top).
        Multiply source XY by scale and add the offsets in detector pixels.

    Raises:
        ValueError: The frame fails the BGR input checks.
    """
    check_image(image)
    h, w = image.shape[:2]
    s = 192 / max(h, w)
    # Keep fractional padding so decoding exactly inverts the detector warp.
    dx, dy = (192 - w * s) / 2, (192 - h * s) / 2
    return cv2.warpAffine(image, np.array([[s, 0, dx], [0, s, dy]]), (192, 192)), (
        s,
        dx,
        dy,
    )


def crop(image, roi=None):
    """Sample an upright square with bilinear interpolation and black borders.

    Args:
        image: Nonempty uint8 BGR array (H, W, 3).
        roi: Source square in pixels and clockwise radians, or None to fit
            the entire image without rotation.

    Returns:
        A uint8 BGR array (224, 224, 3) and the ROI used for back-projection.

    Raises:
        ValueError: The frame or ROI is invalid.
    """
    check_image(image)
    h, w = image.shape[:2]
    # The inverse map samples source pixels for each destination crop pixel.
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
    """Decode SSD offsets and suppress overlapping palm boxes.

    Args:
        raw: Float32 regressors (1, 2016, 18) and classificators (1, 2016, 1).
        context: Detector scale and left/top padding from letterbox.
        score_thres: Minimum sigmoid probability for a candidate.
        nms_thres: Maximum IoU with any already accepted palm box.
        max_hands: Positive cap on proposals before landmark inference.

    Returns:
        ROIs in descending score order, in source pixels and clockwise radians.

    Raises:
        KeyError: A required detector head is missing.
        ValueError: A regression row cannot be reshaped into seven XY pairs.
    """
    scale, dx, dy = context
    scores = 1 / (
        1 + np.exp(-np.clip(raw["classificators"].ravel().astype(float), -80, 80))
    )
    boxes = []
    rois = []
    # Equal scores keep anchor order, which determines the winner in greedy NMS.
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < score_thres:
            break
        row = raw["regressors"][0, i].astype(float)
        # Undo letterbox padding on the anchor only. Offsets need just the scale.
        origin = (ANCHORS[i] - [dx, dy]) / scale
        x, y = origin + row[:2] / scale
        w, h = row[2:4] / scale
        points = row[4:].reshape(7, 2)
        # The shared anchor cancels in the wrist-to-middle-MCP vector.
        vx, vy = (points[2] - points[0]) / scale
        if min(w, h) <= 0 or (vx == 0 and vy == 0):
            continue
        # Reject on IoU > threshold using intersection > threshold × union.
        for u, v, bw, bh in boxes:
            iw = max(0, min(x + w / 2, u + bw / 2) - max(x - w / 2, u - bw / 2))
            ih = max(0, min(y + h / 2, v + bh / 2) - max(y - h / 2, v - bh / 2))
            if iw * ih > nms_thres * (w * h + bw * bh - iw * ih):
                break
        else:
            # Measure clockwise from up and shift half a box height toward the fingers.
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
    """Recover image coordinates for one accepted hand.

    Args:
        raw: Float32 crop landmarks (1, 63), hand_flag and handedness (1, 1).
        roi: Source square used to sample this crop.
        hand_thres: Minimum presence probability.

    Returns:
        None below threshold, otherwise a dict with label, handedness,
        hand_flag and 21 float triples (source X, source Y, relative Z).

    Raises:
        ValueError: The heads have invalid lengths or the ROI is invalid.
    """
    flag = float(raw["hand_flag"].item())
    if flag < hand_thres:
        return None
    right = float(raw["handedness"].item())
    xyz = raw["landmarks"].reshape(21, 3).astype(float)
    matrix = roi.matrix()
    # Reuse the sampling affine for XY. Relative Z needs scale alone.
    xyz[:, :2] = xyz[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    xyz[:, 2] *= roi.size / 224
    return dict(
        label="Right" if right >= 0.5 else "Left",
        handedness=right,
        hand_flag=flag,
        landmarks=xyz.tolist(),
    )


def bind(meta, size, outputs, target):
    """Validate a compiled graph and resolve its physical input names.

    Args:
        meta: RuntimeMetadata for one board graph.
        size: Square input side in pixels, 192 or 224.
        outputs: Mapping from required float32 head names to logical shapes.
        target: Concrete board identifier.

    Returns:
        Input names in packed NV12 or separate Y then UV order.

    Raises:
        ValueError: Names, shapes, dtypes or quantization do not match the stage.
    """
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
    # Recover Y then UV even if the SDK enumerates the planes in reverse.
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
    """Manage one serial board or CPU session for a detector or regressor.

    Subclasses define the input side and logical float32 output shapes.
    Each call owns its outputs so later inference can reuse the SDK buffers.
    """

    def __init__(self, path, target):
        """Open one graph and bind its board tensors when applicable.

        Args:
            path: X5 .bin, S-series .hbm or reference .onnx file.
            target: auto, x5, s100, s100p, s600 or onnx for CPU evaluation.

        Raises:
            FileNotFoundError: The model path is missing.
            ValueError: Hardware, suffix or board tensor metadata is incompatible.
            RuntimeError: The board SDK is unavailable or fails to load the graph.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.session = self.reference = None
        if target == "onnx":
            import onnxruntime as ort

            # The reference graph expects normalized RGB and runs without a board SDK.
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
        """Drop the reference session and release any loaded board graph once.

        Raises:
            RuntimeError: The SDK reports a failure while closing the graph.
        """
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
        # X5 takes one buffer with luma followed by interleaved chroma.
        packed = np.concatenate((y.ravel(), uv.ravel()))
        shape = self.meta.input_shapes["image"]
        return {
            "image": packed.reshape(shape) if np.prod(shape) == packed.size else packed
        }

    def infer(self, tensors):
        """Run one frame and copy the logical outputs out of backend storage.

        Args:
            tensors: Named uint8 NV12 planes or packed bytes from preprocess,
                or float32 RGB (1, 3, S, S) in [0, 1] for ONNX.

        Returns:
            Owned float32 arrays by head name. Palm returns (1, 2016, 18)
            offsets and (1, 2016, 1) logits. Landmark returns (1, 63) crop
            coordinates and two (1, 1) probabilities.

        Raises:
            RuntimeError: The stage is closed or board execution fails.
            ValueError: Output names, storage, dtype, shape or values are invalid.
        """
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
                # Check byte coverage from the innermost axis before viewing padded rows.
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
            # Drop trailing singleton axes and detach the head before SDK reuse.
            heads[key] = a.reshape(shape).copy()
        return heads


class PalmDetector(Stage):
    """Locate oriented hand squares from a 192×192 letterboxed frame.

    Each of 2016 anchors predicts a palm logit, a box and seven XY offsets.
    The wrist and middle finger base determine the crop orientation.
    """

    size = 192
    outputs = {"regressors": (1, 2016, 18), "classificators": (1, 2016, 1)}

    def preprocess(self, image):
        """Letterbox a frame and encode the detector input.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3).

        Returns:
            Named 192×192 uint8 NV12 tensors or float32 RGB (1, 3, 192, 192),
            plus (scale, left, top) with padding in detector pixels.

        Raises:
            ValueError: The input is empty or has the wrong dtype or shape.
        """
        pixels, context = letterbox(image)
        return self._prepare(pixels), context

    def postprocess(self, raw, context, score_thres=0.5, nms_thres=0.3, max_hands=2):
        """Select palm proposals and align their crops with the fingers.

        Args:
            raw: Float32 regressors (1, 2016, 18) and classificators (1, 2016, 1).
            context: Matching (scale, left, top) from preprocess.
            score_thres: Minimum palm probability after sigmoid.
            nms_thres: Maximum retained box IoU.
            max_hands: Positive limit on retained palm proposals.

        Returns:
            Score-ordered ROIs in source pixels and clockwise radians, or [].

        Raises:
            KeyError: A detector head is missing.
            ValueError: A keypoint row cannot be reshaped into seven XY pairs.
        """
        return decode(raw, context, score_thres, nms_thres, max_hands)

    def predict(self, image, score_thres=0.5, nms_thres=0.3, max_hands=2):
        """Find candidate hand regions in a full frame.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3).
            score_thres: Minimum palm probability.
            nms_thres: Maximum retained box IoU.
            max_hands: Positive proposal cap before hand presence filtering.

        Returns:
            Up to max_hands ROIs in descending score order, with centers and
            sides in source pixels and clockwise rotation in radians.

        Raises:
            ValueError: The input frame or detector output is invalid.
            RuntimeError: The stage is closed or board inference fails.
        """
        tensors, context = self.preprocess(image)
        return self.postprocess(
            self.infer(tensors), context, score_thres, nms_thres, max_hands
        )


class HandLandmark(Stage):
    """Regress 21 XYZ triples, presence and handedness from a 224×224 crop.

    The crop transform restores XY to the frame and scales relative Z by
    the ratio of the source square side to the network input side.
    """

    size = 224
    outputs = {"landmarks": (1, 63), "hand_flag": (1, 1), "handedness": (1, 1)}

    def preprocess(self, image, roi=None):
        """Align the hand and encode the regression input.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3).
            roi: Square in source pixels and clockwise radians. None fits
                an already upright image inside a centered square.

        Returns:
            Named 224×224 uint8 NV12 tensors or float32 RGB (1, 3, 224, 224),
            plus the exact ROI used to sample the frame.

        Raises:
            ValueError: The input frame or ROI is invalid.
        """
        pixels, context = crop(image, roi)
        return self._prepare(pixels), context

    def postprocess(self, raw, context, hand_thres=0.5):
        """Filter by presence and project the hand back into the frame.

        Args:
            raw: Float32 landmarks (1, 63), hand_flag and handedness (1, 1).
            context: Matching ROI in source pixels and clockwise radians.
            hand_thres: Minimum hand presence probability.

        Returns:
            None for a rejected crop, otherwise a dict with hand_flag,
            handedness (right probability), label and 21 float XYZ triples.
            XY use the top-left image origin. Smaller relative Z is closer.

        Raises:
            ValueError: The head lengths or ROI are invalid.
        """
        return restore(raw, context, hand_thres)

    def predict(self, image, roi=None, hand_thres=0.5):
        """Estimate one hand from an oriented region or upright frame.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3).
            roi: Source square in pixels and clockwise radians, or None for
                the whole frame.
            hand_thres: Minimum hand presence probability.

        Returns:
            A hand dict with 21 float triples (pixel X, pixel Y, relative Z),
            presence, right probability and label, or None below threshold.

        Raises:
            ValueError: The frame, ROI or model outputs are invalid.
            RuntimeError: The stage is closed or board inference fails.
        """
        tensors, context = self.preprocess(image, roi)
        return self.postprocess(self.infer(tensors), context, hand_thres)


class HandPipeline:
    """Run palm detection once and landmark regression serially per ROI.

    Reuse one pipeline per thread. Crop geometry belongs to each prediction,
    and returned hand dictionaries remain valid after close.
    """

    def __init__(self, palm_model, landmark_model, target="auto"):
        """Load the landmark graph and optional palm detector for one target.

        Args:
            palm_model: Detector path or None for upright hand crops.
            landmark_model: Path to the 224×224 regression model.
            target: auto, x5, s100, s100p, s600 or onnx for CPU evaluation.

        Raises:
            FileNotFoundError: A required model file is missing.
            ValueError: Board, suffix or tensor metadata does not match.
            RuntimeError: The board runtime cannot load a stage.
        """
        self.stack = ExitStack()
        try:
            self.palm = None
            if palm_model is not None:
                self.palm = PalmDetector(palm_model, target)
                # Release the detector even if the second graph fails to load.
                self.stack.callback(self.palm.close)
            self.landmark = HandLandmark(landmark_model, target)
            self.stack.callback(self.landmark.close)
        except Exception:
            self.close()
            raise

    def close(self):
        """Close the landmark graph before the optional detector.

        Raises:
            RuntimeError: A board session fails to close.
        """
        self.stack.close()

    def predict(
        self, image, score_thres=0.5, nms_thres=0.3, hand_thres=0.5, max_hands=2
    ):
        """Detect palms and estimate landmarks for each retained proposal.

        Args:
            image: Nonempty uint8 BGR array (H, W, 3).
            score_thres: Minimum palm probability in [0, 1].
            nms_thres: Maximum retained palm IoU in [0, 1].
            hand_thres: Minimum presence probability in [0, 1].
            max_hands: Positive proposal cap before presence filtering.

        Returns:
            A list in palm score order, empty if no hand passes both filters.
            Each dict holds 21 float triples (source pixel X and Y, relative Z),
            hand_flag, handedness (right probability) and a mirrored selfie label.

        Raises:
            ValueError: Thresholds, proposal limit, frame or model outputs are invalid.
            RuntimeError: A stage is closed or board inference fails.
        """
        if (
            not isinstance(max_hands, int)
            or max_hands < 1
            or not all(0 <= x <= 1 for x in (score_thres, nms_thres, hand_thres))
        ):
            raise ValueError("Invalid thresholds or max_hands")
        # One None requests a full-frame crop. No detections yield zero crops.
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
