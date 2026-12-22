"""Run the production C++ CLI and compare every projected point with Python."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from samples.vision.hand_landmark.runtime.python import pipeline as p


class Native(unittest.TestCase):
    def test_all_targets(self):
        root = Path(__file__).resolve().parents[1]
        yy, xx = np.indices((240, 320))
        image = np.stack((xx, yy, xx + yy), axis=-1).astype(np.uint8)
        raw = {
            "regressors": np.zeros((1, 2016, 18)),
            "classificators": np.full((1, 2016, 1), -10.0),
        }
        raw["regressors"][0, 1, :10] = [80, 92, 40, 42, 0, 0, 0, 0, 3, -4]
        raw["classificators"][0, 1] = 5
        roi = p.decode(raw, p.letterbox(image)[1], 0.5, 0.3, 2)[0]
        head = dict(
            landmarks=np.arange(63) - 2,
            hand_flag=np.array(0.75),
            handedness=np.array(0.25),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            for target in ("x5", "s100", "s100p", "s600"):
                b = Path(folder) / target
                subprocess.run(
                    [
                        "cmake",
                        "-S",
                        root / "runtime/cpp",
                        "-B",
                        b,
                        "-DRDK_TARGET=" + target,
                        "-DHAND_FAKE_SDK=ON",
                    ],
                    check=True,
                )
                subprocess.run(["cmake", "--build", b, "-j3"], check=True)
                subprocess.run(["ctest", "--output-on-failure"], cwd=b, check=True)
                pixels, _ = p.crop(image, roi)
                y, uv = p.bgr_to_nv12_planes(pixels)
                np.testing.assert_array_equal(
                    np.fromfile(b / "crop.nv12", np.uint8), np.r_[y.ravel(), uv.ravel()]
                )
                ext = ".bin" if target == "x5" else ".hbm"
                for skip in (False, True):
                    args = ["--skip-palm"] if skip else ["--palm-model", "palm" + ext]
                    actual = json.loads(
                        subprocess.check_output(
                            [
                                b / "hand_landmark",
                                "--target",
                                target,
                                "--landmark-model",
                                "landmark" + ext,
                                "--image",
                                path,
                                "--no-save",
                                *args,
                            ]
                        )
                    )
                    expected = p.restore(
                        head, p.crop(image, None if skip else roi)[1], 0.5
                    )
                    self.assertEqual(len(actual), 1)
                    self.assertEqual(actual[0]["label"], expected["label"])
                    np.testing.assert_allclose(
                        actual[0]["landmarks"], expected["landmarks"], atol=1e-9, rtol=0
                    )
