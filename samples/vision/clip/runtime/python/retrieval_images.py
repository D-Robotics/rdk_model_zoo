# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Image inputs shared by CLIP retrieval calibration and evaluation."""
import cv2
import numpy as np

from samples.vision.clip.runtime.python.matching import prepare_inputs

PROFILES = {"datacomp_b32": (224, 512), "mobileclip_blt": (224, 512),
            "mobileclip2_b": (224, 512),
             "mobileclip2_s4": (256, 768), "mobileclip2_l14": (224, 768)}


def image_tensor(frame, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown image encoder")
    if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Expected a nonempty BGR uint8 image")
    if profile == "datacomp_b32":
        empty = np.zeros((1, 77), np.int32)
        return prepare_inputs(frame, ["image"], lambda _: empty).tensors["image"]
    size, _ = PROFILES[profile]
    h, w = frame.shape[:2]
    side = min(h, w)
    width, height = round(w * size / side), round(h * size / side)
    interpolation = cv2.INTER_LINEAR if profile in ("mobileclip2_s4", "mobileclip_blt", "mobileclip2_b") else cv2.INTER_CUBIC
    resized = cv2.resize(frame, (width, height), interpolation=interpolation)
    y, x = (height - size) // 2, (width - size) // 2
    rgb = resized[y:y + size, x:x + size, ::-1].astype(np.float32) / 255
    if profile in ("mobileclip_blt", "mobileclip2_b"):
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    return np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])
