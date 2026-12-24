# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Paired NV12 inference for current and historical KITTI stereo graphs."""
import numpy as np

from samples.vision.ultralytics_yolo.conversion.stereo_image import stereo_canvas
from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
from utils.py_utils.runtime import RuntimeSession


def bind_pair(meta, target):
    sides = ("left_img", "right_img")
    bindings = []
    names = set()
    for side in sides:
        roles = {"image": side} if target == "x5" else {k: f"{side}_{k}" for k in ("y", "uv")}
        names.update(roles.values())
        bindings.append(bind_nv12_inputs(
            resolve_platform(target), meta.model_name, tuple(roles.values()), meta.input_shapes,
            meta.input_dtypes, roles=roles, input_shape_override=(384, 1248), allow_packed_nhwc=True))
    if set(meta.input_names) != names:
        raise ValueError(f"Expected paired NV12 inputs {names}, got {meta.input_names}")
    return bindings


def full_output(raw, *, siamese=False):
    channels = 14 if siamese else 84
    if raw.shape in ((1, 9828, channels), (1, 1, 9828, channels)):
        raw = raw.reshape(1, 9828, channels).transpose(0, 2, 1)
    if raw.shape in ((1, channels, 1, 9828), (1, channels, 9828, 1)):
        raw = raw.reshape(1, channels, 9828)
    if raw.shape != (1, channels, 9828) or raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite {channels}-channel stereo graph, got {raw.shape}")
    return np.ascontiguousarray(raw, dtype=np.float32)


class StereoOutput:
    def __init__(self, path, target, *, siamese=False):
        self.siamese = siamese
        self.session = RuntimeSession(path, target=target)
        self.session.load()
        if len(self.session.runtime.model_names) != 1:
            raise ValueError("Expected one stereo model")
        self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
        self.output, = self.meta.output_names
        self.bindings = bind_pair(self.meta, target)

    def predict(self, left, right):
        inputs = {}
        name = self.meta.model_name
        for binding, rgb in zip(self.bindings, np.split(stereo_canvas(left, right, siamese=self.siamese), 2, axis=2)):
            planes = bgr_to_nv12_planes(np.ascontiguousarray(rgb[:, :, ::-1]))
            inputs.update(binding.build(*planes)[name])
        raw = np.asarray(self.session.run({name: inputs})[name][self.output])
        if raw.shape != tuple(self.meta.output_shapes[self.output]):
            raise ValueError("Unexpected stereo runtime output shape")
        if raw.dtype.kind in "iu":
            info = self.meta.output_quantization.get(self.output)
            validate_scale_quantization(info, raw.shape)
            raw = dequantize_tensor(raw, info)
        return full_output(raw, siamese=self.siamese)
