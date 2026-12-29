# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stretch a person crop, run NV12 inference and L2-normalize the embedding."""

from collections.abc import Mapping

import cv2
import numpy as np

from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.platforms import resolve_target
from utils.py_utils.quantization import validate_scale_quantization, dequantize_tensor
from utils.py_utils.runtime import RuntimeSession
from utils.py_utils.runtime_meta import canonicalise_dtype


def _dtype(value):
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return canonicalise_dtype(value)


def _bind_inputs(field, packed):
    """Return physical input names in upload order, independent of SDK order."""
    names = tuple(field("input_names"))
    shapes = field("input_shapes")
    types = field("input_dtypes", "input_dtype")

    # X5 describes a three-channel image but receives one packed NV12 buffer.
    if packed:
        if (
            len(names) != 1
            or _dtype(types.get(names[0])) not in ("uint8", "nv12")
            or tuple(shapes.get(names[0], ()))
            not in ((1, 3, 448, 448), (1, 448, 448, 3))
        ):
            raise ValueError("Expected one 448x448 NV12 input")
        return names

    # On S boards, bind by name so a reversed SDK listing still maps Y first.
    for y_name, uv_name in (("images_y", "images_uv"), ("y", "uv")):
        if (
            len(names) == 2
            and set(names) == {y_name, uv_name}
            and all(_dtype(types.get(name)) == "uint8" for name in names)
            and tuple(shapes.get(y_name, ())) == (1, 448, 448, 1)
            and tuple(shapes.get(uv_name, ())) == (1, 224, 224, 2)
        ):
            return y_name, uv_name
    raise ValueError("Expected split 448x448 NV12 planes")


class Yolo26ReID:
    """Extract one person descriptor per crop using a reusable BPU session.

    Attributes:
        session: Board runtime session, or None after close().
        model_name: Name of the loaded graph.
        inputs: Tensor names in packed NV12 or split Y, UV upload order.
        output: Name of the 512-value embedding tensor.
        shape: Raw output dimensions before flattening.
        dtype: NumPy dtype of the raw output.
        quant: SCALE metadata for integer embeddings.
    """

    def __init__(self, model_path, target="auto", resize_type=0):
        """Load one graph and bind its NV12 inputs and 512-value output.

        Args:
            model_path: Path to a compiled .bin or .hbm file.
            target: "auto", "x5", "s100", "s100p" or "s600".
            resize_type: Direct stretch (0) to 448×448 pixels.

        Returns:
            None. The instance owns the session until close().

        Raises:
            ValueError: Invalid target, resize mode, tensors or SCALE metadata.
            RuntimeError: The SDK is unavailable or fails to load the graph.
        """
        if resize_type != 0:
            raise ValueError("Only stretch resize_type=0 is supported")

        # RuntimeSession checks the local board before loading the SDK.
        target = resolve_target(target)
        packed = target == "x5"
        self.session = RuntimeSession(model_path, target=target)
        try:
            self.session.load()
            runtime = self.session.runtime
            if len(runtime.model_names) != 1:
                raise ValueError("Expected one model")
            (self.model_name,) = runtime.model_names

            # SDK versions expose either flat or model-keyed metadata.
            def field(*keys):
                for key in keys:
                    data = getattr(runtime, key, None)
                    if isinstance(data, Mapping):
                        data = data.get(self.model_name, data)
                    if data:
                        return data
                return {}

            self.inputs = _bind_inputs(field, packed)
            (self.output,) = field("output_names")
            if not all(
                isinstance(name, str) and name.strip()
                for name in (self.model_name, self.output)
            ):
                raise ValueError("Missing tensor or model name")

            # The feature axis follows the batch or comes last in a 4D output.
            self.shape = tuple(field("output_shapes").get(self.output, ()))
            dtype = _dtype(field("output_dtypes", "output_dtype").get(self.output))
            allowed = ("float32", "int8", "int16", "int32")
            if not packed:
                allowed += ("uint8",)
            if (
                self.shape not in ((1, 512), (1, 512, 1, 1), (1, 1, 1, 512))
                or dtype not in allowed
            ):
                raise ValueError("Invalid embedding shape or dtype")
            self.dtype = np.dtype(dtype)

            # Integer outputs use one scale per tensor or per feature.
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
            # Binding may fail after a successful load.
            self.close()
            raise

    def close(self):
        """Detach the session once and invoke its optional close hook."""
        session, self.session = self.session, None
        if hasattr(session, "close"):
            session.close()

    def preprocess(self, image):
        """Stretch a crop and form the native NV12 inputs.

        Args:
            image: Nonempty uint8 BGR crop (H, W, 3), pixels in [0, 255].

        Returns:
            Model and tensor names mapped to uint8 NV12 data: 301056 packed
            bytes or Y (1, 448, 448, 1) and UV (1, 224, 224, 2).

        Raises:
            ValueError: The crop is empty or has the wrong layout or dtype.
        """
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not image.size
        ):
            raise ValueError("Expected nonempty uint8 HWC BGR")

        # Match training geometry with a direct bilinear stretch, then encode NV12.
        resized = cv2.resize(image, (448, 448))
        y_plane, uv_plane = bgr_to_nv12_planes(resized)

        # X5 reads Y followed by interleaved UV. S keeps the two NHWC arrays.
        if len(self.inputs) == 1:
            packed = np.concatenate((y_plane.ravel(), uv_plane.ravel()))
            tensors = {self.inputs[0]: packed}
        else:
            tensors = dict(zip(self.inputs, (y_plane, uv_plane)))
        return {self.model_name: tensors}

    def infer(self, inputs):
        """Submit one synchronous frame.

        Args:
            inputs: Named uint8 NV12 tensors from preprocess for one 448×448 crop.

        Returns:
            A nested model/output mapping with an owned 512-value array in
            float32 or integer format, shaped (1, 512), (1, 512, 1, 1) or
            (1, 1, 1, 512).

        Raises:
            RuntimeError: The session is closed or BPU execution fails.
            KeyError: The SDK omits the bound model or output name.
        """
        if self.session is None:
            raise RuntimeError("Session closed")
        raw = self.session.run(inputs)[self.model_name][self.output]

        # The SDK may reuse its buffer at the next call, so copy it now.
        return {self.model_name: {self.output: np.array(raw, copy=True)}}

    def postprocess(self, outputs):
        """Decode the bound output and normalize in double precision.

        Args:
            outputs: Named raw tensor from infer, with one axis of length 512.

        Returns:
            Independent float64 unit vector shaped (1, 512).

        Raises:
            KeyError: The model or tensor name is missing.
            ValueError: Descriptor mismatch, nonfinite or zero norm.
        """
        raw = np.asarray(outputs[self.model_name][self.output])
        if raw.shape != self.shape or raw.dtype != self.dtype:
            raise ValueError("Output disagrees with descriptor")

        # Apply (value - zero_point) * scale before flattening the feature axis.
        if raw.dtype.kind in "iu":
            raw = dequantize_tensor(raw, self.quant, dtype="float64")
        vector = raw.astype(np.float64, copy=False).reshape(1, 512)

        # Normalize in double precision so dot products give cosine similarity.
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid feature norm")
        return vector / norm

    def predict(self, image):
        """Extract a unit vector from a person crop.

        Args:
            image: Nonempty uint8 BGR crop (H, W, 3), pixels in [0, 255].

        Returns:
            Owned float64 (1, 512) embedding with unit L2 norm.

        Raises:
            ValueError: Invalid crop, output tensor or feature norm.
            RuntimeError: The session is closed or inference fails.
            KeyError: The SDK omits the requested output.
        """
        inputs = self.preprocess(image)
        outputs = self.infer(inputs)
        return self.postprocess(outputs)
