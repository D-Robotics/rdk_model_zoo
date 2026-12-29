# SPDX-License-Identifier: Apache-2.0
"""Resize person crops, run OSNet on X5 or S-series, and normalize embeddings."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OSNetConfig:
    """Configure a reusable OSNet session.

    Attributes:
        model_path: Path to the target's BIN or HBM.
        target: Board identifier (x5, s100, s100p, s600) or auto for detection.
        normalize: Apply L2 normalization to each embedding.
    """

    model_path: Path
    target: str = "x5"
    normalize: bool = True


class OSNet:
    """Extract a 512-dimensional feature from a decoded RGB person crop.

    Attributes:
        config: Model location and normalization policy.
        target: Resolved board identifier.
        runtime: Reusable SDK session.
        name: Single model name.
        input_name: Runtime key for the RGB input.
        output_name: Runtime key for the embedding.
        shape: Runtime input dimensions.
    """

    def __init__(self, config: OSNetConfig, *, runtime=None):
        """Load the model and validate its RGB input and feature output.

        Args:
            config: Local model path, target and normalization settings.
            runtime: Optional test session. With an injected session auto
                defaults to X5, so select S-series targets explicitly.

        Raises:
            ValueError: Board or tensor metadata is incompatible.
            ImportError: The board image lacks hbm_runtime.
            RuntimeError: The SDK cannot load the model.
        """
        self.config = config
        if config.target not in ("x5", "s100", "s100p", "s600", "auto"):
            raise ValueError("Unknown OSNet target")
        self.target = config.target if config.target != "auto" else "x5"
        if runtime is None:
            from utils.py_utils.platforms import require_execution_target

            # Check hardware identity before importing its SDK.
            self.target = require_execution_target(config.target)
            from hbm_runtime import HB_HBMRuntime

            runtime = HB_HBMRuntime(str(config.model_path))
        self.runtime = runtime
        if len(runtime.model_names) != 1:
            raise ValueError("OSNet requires exactly one model")
        self.name = runtime.model_names[0]
        if len(runtime.input_names[self.name]) != 1 or len(runtime.output_names[self.name]) != 1:
            raise ValueError("OSNet requires one RGB input and one feature output")
        self.input_name = runtime.input_names[self.name][0]
        self.output_name = runtime.output_names[self.name][0]
        self.shape = tuple(runtime.input_shapes[self.name][self.input_name])
        expected_shape = (1, 256, 128, 3) if self.target == "x5" else (1, 3, 256, 128)
        if self.shape != expected_shape:
            raise ValueError(f"Unexpected OSNet input shape: {self.shape}")
        expected_dtype = "RGB" if self.target == "x5" else "F32"
        if runtime.input_dtypes[self.name][self.input_name].name != expected_dtype:
            raise ValueError(f"OSNet {self.target} requires {expected_dtype} input")
        output_shape = tuple(runtime.output_shapes[self.name][self.output_name])
        if np.prod(output_shape) != 512 or output_shape[0] != 1:
            raise ValueError(f"Unexpected OSNet feature shape: {output_shape}")
        if runtime.output_dtypes[self.name][self.output_name].name != "F32":
            raise ValueError("OSNet requires F32 output")

    def preprocess(self, image):
        """Resize one crop with Pillow bilinear interpolation.

        Args:
            image: Pillow image or nonempty H×W×3 uint8 RGB array.

        Returns:
            Nested model/input mapping with a contiguous tensor. X5 uses
            int8 CHW planes viewed as (1, 256, 128, 3). S-series uses
            normalized float32 NCHW (1, 3, 256, 128). Whole-crop descriptors
            need no geometry context.

        Raises:
            TypeError: The image type is unsupported.
            ValueError: The array has invalid dimensions or dtype.
        """
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected a nonempty HxWx3 uint8 RGB array")
            if not image.shape[0] or not image.shape[1]:
                raise ValueError("Expected a nonempty RGB crop")
            image = Image.fromarray(image)
        if not isinstance(image, Image.Image):
            raise TypeError("Expected a Pillow image or uint8 RGB array")
        bilinear = getattr(Image, "Resampling", Image).BILINEAR
        rgb = np.asarray(image.convert("RGB").resize((128, 256), bilinear), np.int16)
        if self.target == "x5":
            # The BIN advertises NHWC but reads three consecutive signed planes.
            planes = (rgb - 128).astype(np.int8).transpose(2, 0, 1)
            data = np.ascontiguousarray(planes).reshape(self.shape)
        else:
            # The HBM expects the training normalization to happen on the CPU.
            planes = rgb.astype(np.float32).transpose(2, 0, 1) / np.float32(255)
            mean = np.array([.485, .456, .406], np.float32)[:, None, None]
            stddev = np.array([.229, .224, .225], np.float32)[:, None, None]
            data = np.ascontiguousarray(((planes - mean) / stddev)[None])
        return {self.name: {self.input_name: data}}

    def infer(self, inputs):
        """Submit one prepared crop synchronously.

        Args:
            inputs: Mapping from preprocess with X5 signed RGB planes or
                an S-series float32 NCHW tensor.

        Returns:
            SDK model/output mapping with one batch of 512 float32 values.
            Postprocess it before reusing the runtime.

        Raises:
            RuntimeError: SDK submission or execution fails.
        """
        return self.runtime.run(inputs)

    def postprocess(self, outputs):
        """Flatten the output and optionally normalize it for retrieval.

        Args:
            outputs: Nested mapping from infer with one float32 embedding.

        Returns:
            Owned float32 (512,) array, divided by the L2 norm floored
            at 1e-12 when normalization is enabled.

        Raises:
            KeyError: The model or output name is absent.
            ValueError: Expected exactly 512 finite float32 values.
        """
        raw = np.asarray(outputs[self.name][self.output_name])
        if raw.dtype != np.float32 or raw.size != 512:
            raise ValueError("OSNet output must contain exactly 512 float32 elements")
        # Copy before scaling so the SDK can reuse its output unchanged.
        feature = raw.reshape(512).copy()
        if not np.isfinite(feature).all():
            raise ValueError("Non-finite OSNet output")
        if self.config.normalize:
            feature /= max(float(np.linalg.norm(feature)), 1e-12)
        return feature

    def predict(self, image):
        """Extract one appearance descriptor.

        Args:
            image: Pillow image or H×W×3 uint8 RGB array.

        Returns:
            Owned float32 (512,) vector, L2-normalized by default.

        Raises:
            TypeError: The image type is unsupported.
            ValueError: The crop or embedding is invalid.
            RuntimeError: The SDK fails to run the model.
            KeyError: The response lacks the configured output.
        """
        prepared = self.preprocess(image)
        outputs = self.infer(prepared)
        return self.postprocess(outputs)

    __call__ = predict
