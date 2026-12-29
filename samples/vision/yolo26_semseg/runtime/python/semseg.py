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
    # X5 reports three logical channels but consumes one flat NV12 buffer.
    if packed:
        if (
            len(names) != 1
            or _dtype(types.get(names[0])) not in ("uint8", "nv12")
            or tuple(shapes.get(names[0], ())) not in ((1, 3, 640, 640), (1, 640, 640, 3))
        ):
            raise ValueError("Expected one 640x640 NV12 input")
        return names

    # Bind by name so the SDK can enumerate UV before Y.
    for y, uv in (("images_y", "images_uv"), ("y", "uv")):
        if (
            len(names) == 2
            and set(names) == {y, uv}
            and all(_dtype(types.get(k)) == "uint8" for k in names)
            and tuple(shapes.get(y, ())) == (1, 640, 640, 1)
            and tuple(shapes.get(uv, ())) == (1, 320, 320, 2)
        ):
            return y, uv
    raise ValueError("Expected split 640x640 NV12 planes")


@dataclass(frozen=True)
class Result:
    """Hold the decoded maps and visualization for one BGR frame.

    Args:
        canvas: Padded uint8 (640, 640) map of class IDs 0–149.
        labels: Unpadded uint8 (H, W) IDs at source resolution.
        overlay: Blended uint8 (H, W, 3) BGR preview.

    Returns:
        A frozen record whose arrays remain valid after subsequent predictions.

    Raises:
        TypeError: A required field is missing or an unknown field is supplied.
    """

    canvas: np.ndarray
    labels: np.ndarray
    overlay: np.ndarray


def letterbox(image):
    """Fit a BGR image into a centered 640×640 canvas.

    Args:
        image: Nonempty uint8 (H, W, 3) BGR frame.

    Returns:
        A uint8 (640, 640, 3) BGR canvas and its unpadded row/column slices.

    Raises:
        ValueError: The image is empty or has the wrong shape or dtype.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("Expected nonempty uint8 HxWx3 BGR")

    # Round up the scaled dimensions before centering, as in the native runtime.
    h, w = image.shape[:2]
    ratio = 640 / max(h, w)
    width, height = [min(640, math.ceil(d * ratio)) for d in (w, h)]
    x, y = (640 - width) // 2, (640 - height) // 2
    # Save the exact slices so an odd extra padding pixel is cropped correctly.
    roi = np.s_[y : y + height, x : x + width]
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[roi] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas, roi


def semantic_map(logits):
    """Find the first maximum after bilinear upsampling of each class.

    Args:
        logits: Finite float32 scores, (1, 150, 80, 80) or (1, 80, 80, 150).

    Returns:
        A uint8 (640, 640) canvas of ADE20K class IDs 0–149.

    Raises:
        ValueError: Logits have an unsupported shape or nonfinite values.
    """
    # Move NHWC scores to NCHW so each iteration reads an 80x80 class plane.
    if logits.shape == (1, 80, 80, 150):
        logits = logits.transpose(0, 3, 1, 2)
    if logits.shape != (1, 150, 80, 80) or not np.isfinite(logits).all():
        raise ValueError("Expected finite ADE20K logits")

    # Resize scores before argmax. Keeping only the best plane avoids a
    # 640x640x150 float allocation, and strict > keeps the lowest ID on ties.
    labels = np.zeros((640, 640), np.uint8)
    best = np.full(labels.shape, -np.inf, np.float32)
    for i, plane in enumerate(logits[0]):
        scores = cv2.resize(plane, (640, 640), interpolation=cv2.INTER_LINEAR)
        labels[scores > best] = i
        np.maximum(best, scores, out=best)
    return labels


class YOLO26SemSeg:
    """Run batch-one ADE20K segmentation with a reusable board session.

    Args:
        model_path: Compiled X5 .bin or S-series .hbm file.
        target: Board key or "auto" to detect the local board.

    Returns:
        A model whose predict method maps uint8 BGR frames to Result objects.

    Raises:
        ValueError: Board identity or tensor metadata is incompatible.
        RuntimeError: The board SDK is unavailable or model loading fails.
    """

    def __init__(self, model_path, target="auto"):
        """Load one model and bind its NV12 inputs and stride-eight logits.

        Args:
            model_path: Path to a compiled 640×640 NV12 model.
            target: "auto", "x5", "s100", "s100p" or "s600".

        Returns:
            None. The instance holds the session and tensor descriptors.

        Raises:
            ValueError: Board, shape, dtype or SCALE metadata is invalid.
            RuntimeError: The SDK cannot load the model.
        """
        profile = resolve_platform(target)
        self.session = RuntimeSession(model_path, target=profile.target)
        try:
            self.session.load()
            runtime = self.session.runtime
            if len(runtime.model_names) != 1:
                raise ValueError("Expected one model")
            (self.model_name,) = runtime.model_names

            # SDK versions can expose descriptors directly or under a model name.
            def field(*keys):
                for key in keys:
                    data = getattr(runtime, key, None)
                    if isinstance(data, Mapping):
                        data = data.get(self.model_name, data)
                    if data:
                        return data
                return {}

            # Validate input bindings and the single dense head before processing frames.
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
            # Integer heads need one shared scale or one scale per ADE20K class.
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
        """Letterbox a frame and pack the board's physical NV12 inputs.

        Args:
            image: Nonempty uint8 (H, W, 3) BGR source frame.

        Returns:
            A nested model-to-input mapping and the unpadded row/column
            slices. X5 takes 614400 packed uint8 bytes. S boards take uint8
            Y (1, 640, 640, 1) and interleaved UV (1, 320, 320, 2).

        Raises:
            ValueError: The image is empty or has the wrong dtype or shape.
        """
        canvas, roi = letterbox(image)
        y, uv = bgr_to_nv12_planes(canvas)
        if len(self.inputs) == 1:
            # X5 expects 640x640 luma bytes followed by 320x320 interleaved UV pairs.
            tensors = {self.inputs[0]: np.concatenate((y.ravel(), uv.ravel()))}
        else:
            # S-series models bind the two NHWC planes as separate tensors.
            tensors = {self.inputs[0]: y, self.inputs[1]: uv}
        return {self.model_name: tensors}, roi

    def infer(self, inputs):
        """Run one synchronous BPU pass.

        Args:
            inputs: Model and tensor mapping from preprocess. Keep the
                packed or split uint8 NV12 buffers alive through the call.

        Returns:
            Borrowed logits keyed by model and output name, NCHW
            (1, 150, 80, 80) or NHWC (1, 80, 80, 150). Values are float32
            or SCALE int8, int16, int32 or S-series uint8. Copy the tensor
            before the next run or close to retain it.

        Raises:
            RuntimeError: The SDK cannot execute the model.
        """
        # Pass through the native mapping so the SDK retains ownership of logits.
        return self.session.run(inputs)

    def postprocess(self, outputs, image, roi):
        """Decode dense scores and restore the unpadded source region.

        Args:
            outputs: Borrowed float32 or SCALE logits from infer in NCHW
                (1, 150, 80, 80) or NHWC (1, 80, 80, 150) layout.
            image: Original uint8 (H, W, 3) BGR frame.
            roi: Unpadded row and column slices for this frame.

        Returns:
            Result owning uint8 IDs 0–149 on the (640, 640) canvas and
            (H, W) source grid, plus a uint8 (H, W, 3) BGR overlay.

        Raises:
            KeyError: The model or output name is missing.
            ValueError: Logit shape, dtype or decoded values are invalid.
        """
        raw = np.asarray(outputs[self.model_name][self.output])
        if raw.shape != self.shape or raw.dtype != self.dtype:
            raise ValueError("Output disagrees with descriptor")

        # Undo SCALE quantization before comparing class scores across channels.
        if raw.dtype.kind in "iu":
            raw = dequantize_tensor(raw, self.quant)
        canvas = semantic_map(raw.astype(np.float32, copy=False))

        # Crop padding first. Nearest-neighbor resizing preserves discrete class IDs.
        labels = cv2.resize(
            canvas[roi], image.shape[1::-1], interpolation=cv2.INTER_NEAREST
        )
        # Apply the color palette only to the preview, preserving both ID maps.
        colors = cv2.applyColorMap(labels * 37, cv2.COLORMAP_JET)
        return Result(canvas, labels, cv2.addWeighted(image, 0.5, colors, 0.5, 0))

    def predict(self, image):
        """Run preprocessing, inference and decoding for a single image.

        Args:
            image: Nonempty uint8 (H, W, 3) BGR frame.

        Returns:
            Result with independent uint8 arrays for padded (640, 640)
            and source (H, W) IDs 0–149 and an (H, W, 3) BGR overlay.

        Raises:
            ValueError: The image or output logits are invalid.
            KeyError: The SDK omits the expected model or output name.
            RuntimeError: Board inference fails.
        """
        # Keep each ROI paired with its source frame through decoding.
        inputs, roi = self.preprocess(image)
        outputs = self.infer(inputs)
        return self.postprocess(outputs, image, roi)
