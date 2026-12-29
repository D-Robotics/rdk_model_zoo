# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare actual fake-SDK CLI output to the Python float32 decoder."""

import json
from pathlib import Path
import subprocess
import sys
import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
from samples.vision.rtmpose.runtime.python.pose import crop_roi, decode, PROFILES
import cv2


def main(binary, target):
    image = root / "datasets/coco/assets/bus.jpg"
    boxes = [[3.1, -9.2, 213.7, 661.4], [42, 65, 611, 233]]
    for variant, (w, h, k) in PROFILES.items():
        path = Path(variant + (".bin" if target == "x5" else ".hbm"))
        path.touch()
        got = json.loads(
            subprocess.check_output(
                [
                    binary,
                    "--variant",
                    variant,
                    "--target",
                    target,
                    "--image",
                    str(image),
                    "--bbox",
                    json.dumps(boxes),
                    "--model-path",
                    str(path),
                    "--no-save",
                ]
            )
        )
        outputs = []
        for n, p in [(w, 4), (h, 1)]:
            a = np.zeros((1, k, 2 * n), np.float32)
            a[0, np.arange(k), np.arange(k) + n] = p
            outputs.append(a)
        for i, b in enumerate(boxes):
            _, ctx = crop_roi(cv2.imread(str(image)), b, variant)
            np.testing.assert_array_equal(
                np.array(got[i], np.float32), decode(outputs, ctx, variant)
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
