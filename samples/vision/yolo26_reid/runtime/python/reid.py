"""Extract one 512-dimensional descriptor from a BGR person crop."""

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
        if (
            len(names) != 1
            or _dtype(types.get(names[0])) not in ("uint8", "nv12")
            or tuple(shapes.get(names[0], ()))
            not in ((1, 3, 448, 448), (1, 448, 448, 3))
        ):
            raise ValueError("Expected one 448x448 NV12 input")
        return names
    for y, uv in (("images_y", "images_uv"), ("y", "uv")):
        if (
            len(names) == 2
            and set(names) == {y, uv}
            and all(_dtype(types.get(k)) == "uint8" for k in names)
            and tuple(shapes.get(y, ())) == (1, 448, 448, 1)
            and tuple(shapes.get(uv, ())) == (1, 224, 224, 2)
        ):
            return y, uv
    raise ValueError("Expected split 448x448 NV12 planes")


class Yolo26ReID:
    """Bind one board model and keep all image geometry local to each call."""

    def __init__(self, model_path, target="auto", resize_type=0):
        """Load a local artifact and validate all descriptors before inference."""
        if resize_type != 0:
            raise ValueError("Only stretch resize_type=0 is supported")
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
            if not all(
                isinstance(n, str) and n.strip() for n in (self.model_name, self.output)
            ):
                raise ValueError("Missing tensor or model name")
            self.shape = tuple(field("output_shapes").get(self.output, ()))
            dtype = _dtype(field("output_dtypes", "output_dtype").get(self.output))
            allowed = ("float32", "int8", "int16", "int32")
            if not profile.packed:
                allowed += ("uint8",)
            if (
                self.shape not in ((1, 512), (1, 512, 1, 1), (1, 1, 1, 512))
                or dtype not in allowed
            ):
                raise ValueError("Invalid embedding shape or dtype")
            self.dtype = np.dtype(dtype)
            self.quant = field(
                "output_quants",
                "output_quantization",
                "output_quant_infos",
                "quant_infos",
            ).get(self.output)
            if self.dtype.kind in "iu":
                validate_scale_quantization(self.quant, self.shape)
                if not hasattr(self.quant, "zero_point") or np.size(
                    self.quant.scale
                ) not in (1, 512):
                    raise ValueError("Invalid SCALE metadata")
        except Exception:
            self.close()
            raise

    def close(self):
        """Drop the session reference and close it only if the SDK exposes close().

        RuntimeSession itself defines no close protocol; without an explicit
        close() method the reference is cleared so garbage collection can
        release the underlying SDK resources.
        """
        session, self.session = self.session, None
        if hasattr(session, "close"):
            session.close()

    def preprocess(self, image):
        """Stretch a crop and form the native NV12 inputs.

        Args:
            image: Nonempty HWC uint8 BGR image.

        Returns:
            Model mapping with packed bytes or split Y and UV planes.
        """
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not image.size
        ):
            raise ValueError("Expected nonempty uint8 HWC BGR")
        y, uv = bgr_to_nv12_planes(cv2.resize(image, (448, 448)))
        if len(self.inputs) == 1:
            tensors = {self.inputs[0]: np.concatenate((y.ravel(), uv.ravel()))}
        else:
            tensors = dict(zip(self.inputs, (y, uv)))
        return {self.model_name: tensors}

    def infer(self, inputs):
        """Submit one synchronous frame.

        Args:
            inputs: Packed or split tensors owned by the caller.

        Returns:
            Owned output mapping valid across subsequent runs and close().
        """
        if self.session is None:
            raise RuntimeError("Session closed")
        raw = self.session.run(inputs)[self.model_name][self.output]
        return {self.model_name: {self.output: np.array(raw, copy=True)}}

    def postprocess(self, outputs):
        """Decode the bound output and normalize in double precision.

        Args:
            outputs: Owned model and tensor mapping from infer.

        Returns:
            Independent float64 unit vector shaped (1, 512).

        Raises:
            ValueError: Descriptor mismatch, nonfinite or zero norm.
        """
        raw = np.asarray(outputs[self.model_name][self.output])
        if raw.shape != self.shape or raw.dtype != self.dtype:
            raise ValueError("Output disagrees with descriptor")
        if raw.dtype.kind in "iu":
            raw = dequantize_tensor(raw, self.quant, dtype="float64")
        vector = raw.astype(np.float64, copy=False).reshape(1, 512)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid feature norm")
        return vector / norm

    def predict(self, image):
        """Extract a unit vector from a person crop.

        Args:
            image: HWC uint8 BGR input.

        Returns:
            Owned (1, 512) float64 embedding.
        """
        inputs = self.preprocess(image)
        outputs = self.infer(inputs)
        return self.postprocess(outputs)
