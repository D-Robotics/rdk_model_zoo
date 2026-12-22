"""ADE20K inference with a batch-one NV12 image and stride-eight logits."""

import math
from dataclasses import dataclass
import cv2
import numpy as np
from collections.abc import Mapping
from utils.py_utils.runtime_meta import canonicalise_dtype
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.quantization import validate_scale_quantization, dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from .cli import resolve_platform


def _dtype(value):
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return canonicalise_dtype(value)


def _bind_inputs(field, packed):
    names = tuple(field("input_names"))
    shapes = field("input_shapes")
    types = field("input_dtypes", "input_dtype")
    if packed:
        if (len(names) != 1 or _dtype(types.get(names[0])) not in ("uint8", "nv12")
                or tuple(shapes.get(names[0], ())) not in ((1, 3, 640, 640), (1, 640, 640, 3))):
            raise ValueError("Expected one 640x640 NV12 input")
        return names
    for y, uv in (("images_y", "images_uv"), ("y", "uv")):
        if (len(names) == 2 and set(names) == {y, uv}
                and all(_dtype(types.get(k)) == "uint8" for k in names)
                and tuple(shapes.get(y, ())) == (1, 640, 640, 1)
                and tuple(shapes.get(uv, ())) == (1, 320, 320, 2)):
            return y, uv
    raise ValueError("Expected split 640x640 NV12 planes")


@dataclass(frozen=True)
class Result:
    """Zero-based labels in model and original coordinates, plus a BGR overlay."""

    canvas: np.ndarray
    labels: np.ndarray
    overlay: np.ndarray


def letterbox(image):
    """Return a centered 640-square BGR frame and its unpadded slices."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("Expected nonempty uint8 HxWx3 BGR")
    h, w = image.shape[:2]
    ratio = 640 / max(h, w)
    width, height = [min(640, math.ceil(d * ratio)) for d in (w, h)]
    x, y = (640 - width) // 2, (640 - height) // 2
    roi = np.s_[y : y + height, x : x + width]
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[roi] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas, roi


def semantic_map(logits):
    """Upsample one class at a time, keeping the first maximum on ties."""
    if logits.shape == (1, 80, 80, 150):
        logits = logits.transpose(0, 3, 1, 2)
    if logits.shape != (1, 150, 80, 80) or not np.isfinite(logits).all():
        raise ValueError("Expected finite ADE20K logits")
    labels = np.zeros((640, 640), np.uint8)
    best = np.full(labels.shape, -np.inf, np.float32)
    for i, plane in enumerate(logits[0]):
        scores = cv2.resize(plane, (640, 640), interpolation=cv2.INTER_LINEAR)
        labels[scores > best] = i
        np.maximum(best, scores, out=best)
    return labels


class YOLO26SemSeg:
    """Bind one board model and keep all image geometry local to each call."""

    def __init__(self, model_path, target="auto"):
        """Load a local artifact and validate all descriptors before inference."""
        profile = resolve_platform(target)
        self.session = RuntimeSession(model_path, target=profile.target)
        try:
            self.session.load()
            runtime = self.session.runtime
            if len(runtime.model_names) != 1:
                raise ValueError("Expected one model")
            (self.model_name,) = runtime.model_names

            def field(*keys):
                for key in keys:
                    data = getattr(runtime, key, None)
                    if isinstance(data, Mapping):
                        data = data.get(self.model_name, data)
                    if data:
                        return data
                return {}

            self.inputs = _bind_inputs(field, profile.packed)
            (self.output,) = field("output_names")
            self.shape = tuple(field("output_shapes").get(self.output, ()))
            dtype = _dtype(field("output_dtypes", "output_dtype").get(self.output))
            allowed = ("float32", "int8", "int16", "int32")
            if not profile.packed:
                allowed += ("uint8",)
            if self.shape not in ((1, 150, 80, 80), (1, 80, 80, 150)) or dtype not in allowed:
                raise ValueError("Invalid logits shape or dtype")
            self.dtype = np.dtype(dtype)
            self.quant = field(
                "output_quants", "output_quantization", "output_quant_infos", "quant_infos"
            ).get(self.output)
            if self.dtype.kind in "iu":
                validate_scale_quantization(self.quant, self.shape)
                if not hasattr(self.quant, "zero_point") or np.size(
                    self.quant.scale
                ) not in (1, 150):
                    raise ValueError("Invalid SCALE metadata")
        except Exception:
            self.close()
            raise

    def close(self):
        """Release the SDK session, including partially initialized bindings."""
        session, self.session = self.session, None
        if hasattr(session, "close"):
            session.close()

    def preprocess(self, image):
        """Convert a source image or pre-letterboxed canvas to NV12.

        Args:
            image: HWC uint8 BGR pixels.
        Returns:
            Native tensor mapping and the valid canvas region.
        """
        canvas, roi = letterbox(image)
        y, uv = bgr_to_nv12_planes(canvas)
        if len(self.inputs) == 1:
            tensors = {self.inputs[0]: np.concatenate((y.ravel(), uv.ravel()))}
        else:
            tensors = {self.inputs[0]: y, self.inputs[1]: uv}
        return {self.model_name: tensors}, roi

    def infer(self, inputs):
        """Run one frame and return the SDK output without copying it.

        Args:
            inputs: Caller-owned model and tensor mapping from preprocess,
                with packed or split uint8 NV12 data valid through the call.

        Returns:
            Native mapping keyed by model then tensor name. Treat logits as
            borrowed until the next run or close. Copy them to retain them.
            The descriptor specifies NCHW (1, 150, 80, 80) or NHWC
            (1, 80, 80, 150), with float32 or SCALE-quantized int8, int16,
            int32 or split-input uint8 values. Postprocess validates them.
        """
        return self.session.run(inputs)

    def postprocess(self, outputs, image, roi):
        """Decode logits by bilinear upsampling and first-maximum argmax.

        Args:
            outputs: Borrowed infer mapping with (1, 150, 80, 80) NCHW or
                (1, 80, 80, 150) NHWC logits. SCALE integers are dequantized
                before decoding in float32.
            image: Original HWC uint8 BGR frame, read only.
            roi: Row and column slices from preprocess excluding padding.

        Returns:
            Result owning independent uint8 arrays. The 640×640 canvas and
            nearest-neighbor restored source-size labels contain IDs 0–149.
            The BGR overlay blends the source frame and label colors equally.

        Raises:
            ValueError: The shape or dtype differs from the descriptor, the
                layout is unsupported, or decoded scores are nonfinite.
        """
        raw = np.asarray(outputs[self.model_name][self.output])
        if raw.shape != self.shape or raw.dtype != self.dtype:
            raise ValueError("Output disagrees with descriptor")
        if raw.dtype.kind in "iu":
            raw = dequantize_tensor(raw, self.quant)
        canvas = semantic_map(raw.astype(np.float32, copy=False))
        labels = cv2.resize(
            canvas[roi], image.shape[1::-1], interpolation=cv2.INTER_NEAREST
        )
        colors = cv2.applyColorMap(labels * 37, cv2.COLORMAP_JET)
        return Result(canvas, labels, cv2.addWeighted(image, 0.5, colors, 0.5, 0))

    def predict(self, image):
        """Run the full pipeline.

        Args:
            image: Source or padded BGR image.
        Returns:
            ADE20K maps and overlay.
        """
        inputs, roi = self.preprocess(image)
        outputs = self.infer(inputs)
        return self.postprocess(outputs, image, roi)
