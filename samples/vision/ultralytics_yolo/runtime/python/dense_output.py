# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLO26 single-output NV12 inference for semantic logits and ReID crops."""

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
from utils.py_utils.runtime import RuntimeSession


def semantic_map(logits, classes):
    """Bilinearly upsample logits before argmax without materializing C x 640 x 640."""
    if logits.shape == (1, 80, 80, classes):
        logits = logits.transpose(0, 3, 1, 2)
    if logits.shape != (1, classes, 80, 80):
        raise ValueError(f"Unexpected semantic output {logits.shape} for {classes} classes")
    labels = np.zeros((640, 640), dtype=np.uint8)
    best = cv2.resize(logits[0, 0], (640, 640), interpolation=cv2.INTER_LINEAR)
    for index in range(1, classes):
        scores = cv2.resize(logits[0, index], (640, 640), interpolation=cv2.INTER_LINEAR)
        labels[scores > best] = index
        np.maximum(best, scores, out=best)
    return labels


class DenseOutput:
    """Bind a single published-style NV12 input and one feature or logits tensor."""

    def __init__(self, path, target, *, classes=None):
        if classes not in (None, 19, 150):
            raise ValueError("Expected ReID or a 19/150 class semantic head")
        self.classes = classes
        self.session = RuntimeSession(path, target=target)
        self.session.load()
        runtime = self.session.runtime
        if len(runtime.model_names) != 1:
            raise ValueError("Expected a single model")
        self.meta = RuntimeMetadata.from_runtime(runtime)
        self.output, = self.meta.output_names
        size = 448 if classes is None else 640
        self.binding = bind_nv12_inputs(
            resolve_platform(target), self.meta.model_name, self.meta.input_names,
            self.meta.input_shapes, self.meta.input_dtypes, input_shape_override=(size, size),
            allow_packed_nhwc=True,
        )

    def preprocess(self, image):
        """Receive an already letterboxed semantic canvas or an unresized ReID crop."""
        if self.classes is None:
            image = cv2.resize(image, (448, 448), interpolation=cv2.INTER_LINEAR)
        elif image.shape != (640, 640, 3):
            raise ValueError("Semantic validation expects a 640x640 letterboxed BGR image")
        return self.binding.build(*bgr_to_nv12_planes(image))

    def infer(self, inputs):
        return self.session.run(inputs)

    def postprocess(self, outputs):
        raw = np.asarray(outputs[self.meta.model_name][self.output])
        if raw.shape != tuple(self.meta.output_shapes[self.output]):
            raise ValueError("Runtime output shape differs from the tensor descriptor")
        if raw.dtype.kind in "iu":
            info = self.meta.output_quantization.get(self.output)
            validate_scale_quantization(info, raw.shape)
            raw = dequantize_tensor(raw, info)
        if raw.dtype.kind != "f" or not np.isfinite(raw).all():
            raise ValueError("Expected finite floating output values")
        raw = raw.astype(np.float32, copy=False)
        if self.classes is not None:
            return semantic_map(raw, self.classes)
        if raw.size != 512 or 512 not in raw.shape:
            raise ValueError(f"Unexpected ReID feature shape {raw.shape}")
        feature = raw.reshape(1, 512)
        norm = np.linalg.norm(feature)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid ReID embedding norm")
        return feature / norm

    def predict(self, image):
        return self.postprocess(self.infer(self.preprocess(image)))
