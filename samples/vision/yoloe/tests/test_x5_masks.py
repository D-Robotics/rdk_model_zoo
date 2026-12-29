"""Compare the native X5 E11/v8 probability path with Python pixel by pixel."""

from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def compare(probe):
    """Check asymmetric padding, fractional crops and strict threshold ties."""
    proto = np.zeros((160, 160, 32), np.float32)
    yy, xx = np.indices((160, 160))
    proto[..., 0] = np.where(xx % 5, 2, -3)
    proto[..., 31] = np.where(yy % 3, 1, -1)
    candidates = np.zeros((2, 36), np.float32)
    candidates[:, :4] = [15.75, 96.25, 527.5, 580]
    candidates[0, [4, 35]] = [1, -0.5]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        proto.tofile(root / "9.f32")
        candidates.tofile(root / "mask-candidates.f32")
        for w, h in [(417, 273), (273, 417)]:
            output = root / str(w)
            subprocess.run([probe, tmp, str(w), str(h), str(output), "11-x5", "0"],
                           check=True)
            gain = min(640 / w, 640 / h)
            rw, rh = int(w * gain), int(h * gain)
            x, y = (640 - rw) // 2, (640 - rh) // 2
            for i, candidate in enumerate(candidates):
                left, top, right, bottom = candidate[:4] / 4
                prob = 1 / (1 + np.exp(-(proto @ candidate[4:])))
                prob *= (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
                content = cv2.resize(prob, (640, 640))[y:y + rh, x:x + rw]
                expected = cv2.resize(content, (w, h)) > 0.5
                actual = np.fromfile(output / f"{i}.u8", np.uint8).reshape(h, w)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    compare(sys.argv[1])
