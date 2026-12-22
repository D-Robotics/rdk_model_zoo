"""ADE20K inference with a batch-one NV12 image and stride-eight logits."""

import math
from dataclasses import dataclass
import cv2
import numpy as np
from utils.py_utils.platforms import resolve_target
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.quantization import validate_scale_quantization, dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from samples.vision.ultralytics_yolo.runtime.python.backend import (
    RuntimeMetadata,
    bind_nv12_inputs,
)
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform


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
        target = resolve_target(target)
        self.session = RuntimeSession(model_path, target=target)
        try:
            self.session.load()
            runtime = self.session.runtime
            if len(runtime.model_names) != 1:
                raise ValueError("Expected one model")
            self.meta = m = RuntimeMetadata.from_runtime(runtime)
            self.binding = bind_nv12_inputs(
                resolve_platform(target),
                m.model_name,
                m.input_names,
                m.input_shapes,
                m.input_dtypes,
                input_shape_override=(640, 640),
                allow_packed_nhwc=True,
            )
            (self.output,) = m.output_names
            self.shape = m.output_shapes.get(self.output)
            self.dtype = m.output_dtypes.get(self.output)
            if (
                self.shape not in ((1, 150, 80, 80), (1, 80, 80, 150))
                or self.dtype is None
                or self.dtype not in (np.float32, np.int8, np.int16, np.int32, np.uint8)
            ):
                raise ValueError("Invalid logits shape or dtype")
            self.quant = m.output_quantization.get(self.output)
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
        return self.binding.build(*bgr_to_nv12_planes(canvas)), roi

    def infer(self, inputs):
        """Execute a single board call.

        Args:
            inputs: Tensor mapping returned by preprocess.
        Returns:
            Native output mapping keyed by model and tensor name.
        """
        return self.session.run(inputs)

    def postprocess(self, outputs, image, roi):
        """Decode class IDs and remove padding before restoring resolution.

        Args:
            outputs: Native logits mapping.
            image: Original BGR image.
            roi: Valid canvas slices from this frame.
        Returns:
            Result with independent canvas, labels and visualization.
        """
        raw = np.asarray(outputs[self.meta.model_name][self.output])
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
