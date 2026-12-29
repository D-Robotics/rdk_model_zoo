# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare actual fake-SDK CLI output to the Python float32 decoder."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
from samples.vision.xfeat.runtime.python.matching import decode, match
import cv2
from samples.vision.xfeat.runtime.python.preprocessing import encode, normalized
from utils.py_utils.image import bgr_to_nv12_planes


def main(binary, target, replay, onnx=None):
    image = root / "datasets/coco/assets/bus.jpg"
    path = Path("test.bin" if target == "x5" else "test.hbm")
    path.touch()
    args = [binary, "--image0", str(image), "--model-path", str(path), "--no-save"]
    feat = np.zeros((1, 64, 60, 80), np.float32)
    logits = np.zeros((1, 65, 60, 80), np.float32)
    for k in range(4):
        x, y = 10 + 20 * (k % 2), 10 + 20 * (k // 2)
        logits[0, 19, y, x] = 10
        feat[0, k, y, x] = 3
        feat[0, k + 4, y, x - 1] = 4
    frame = decode(
        (feat, logits, np.ones((1, 1, 60, 80), np.float32)),
        cv2.imread(str(image)).shape[1::-1],
    )
    for command, expected in [
        (args, frame),
        (args + ["--image1", str(image)], match(frame, frame)),
    ]:
        got = json.loads(subprocess.check_output(command))
        for key, value in expected.items():
            if key in ("homography", "cosines"):
                np.testing.assert_allclose(got[key], value, atol=1e-10)
            else:
                np.testing.assert_array_equal(got[key], value)

    # Lossless pixels isolate preprocessing from differences in JPEG decoders.
    rng = np.random.default_rng(31)
    pixels = cv2.resize(cv2.imread(str(image)), (667, 499))
    cv2.imwrite("frame.png", pixels)
    if onnx:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
        maps = [
            session.run(None, {"image": normalized(encode(frame))})
            for frame in (pixels, np.roll(pixels, 8, axis=1))
        ]
    else:
        first = [
            rng.standard_normal((1, c, 60, 80)).astype(np.float32) for c in (64, 65, 1)
        ]
        first[2] = np.abs(first[2]) * 0.2
        maps = [first, [np.roll(t, 1, axis=3) for t in first]]
    with open("heads.raw", "wb") as stream:
        for heads in maps:
            for tensor in heads:
                tensor.tofile(stream)
    lines = subprocess.check_output(
        [replay, path, "heads.raw", "frame.png"]
    ).splitlines()
    y, uv = bgr_to_nv12_planes(encode(pixels))
    planes = [np.concatenate([y.ravel(), uv.ravel()])] if target == "x5" else [y, uv]
    for plane in planes:
        np.testing.assert_equal(
            lines.pop(0).decode(), hashlib.sha256(plane).hexdigest()
        )
    a, b = [decode(heads, pixels.shape[1::-1]) for heads in maps]
    for expected in (a, b, match(a, b)):
        actual = json.loads(lines.pop(0))
        for key, value in expected.items():
            # Different OpenCV builds may fit different RANSAC subsets.
            if key not in ("homography", "inliers", "inlier_count"):
                np.testing.assert_array_equal(actual[key], value, err_msg=key)


if __name__ == "__main__":
    main(*sys.argv[1:])
