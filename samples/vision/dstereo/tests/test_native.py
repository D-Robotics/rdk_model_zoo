# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run C++ tests and read their artifacts using NumPy."""

import json
import unittest
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np


class Native(unittest.TestCase):
    """Exercise real adapters through the host SDK ABI doubles."""

    @unittest.skipUnless(shutil.which("cmake"), "CMake required for native checks")
    def test_contract(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            for target in ("x5", "s100", "s600"):
                b = Path(tmp) / target
                subprocess.run(
                    [
                        "cmake",
                        "-S",
                        root / "runtime/cpp",
                        "-B",
                        b,
                        "-DRDK_TARGET=" + target,
                        "-DDSTEREO_FAKE_SDK=ON",
                    ],
                    check=True,
                )
                subprocess.run(["cmake", "--build", b, "-j4"], check=True)
                subprocess.run(["ctest", "--output-on-failure"], cwd=b, check=True)
                for row in json.loads((root / "model/variants.json").read_text())[
                    "variants"
                ]:
                    if row["target"] != target:
                        continue
                    model = b / row["filename"]
                    model.touch()
                    result = b / row["variant"]
                    subprocess.run(
                        [
                            b / "test_cli",
                            "--variant",
                            row["variant"],
                            "--model",
                            model,
                            "--output-dir",
                            result,
                            "--fx",
                            "500",
                            "--baseline",
                            "0.1",
                        ],
                        check=True,
                    )
                    d = np.load(result / "disparity.npy")
                    self.assertEqual(d.shape, (720, 1280))
                    np.testing.assert_allclose(
                        d, 4 * 1280 / row["output_size"][0], rtol=1e-6
                    )
                    np.testing.assert_allclose(
                        np.load(result / "depth_m.npy"), 50 / d, rtol=1e-6
                    )
                    self.assertEqual(
                        json.loads((result / "report.json").read_text())["target"],
                        target,
                    )
                report = json.loads((b / "io/report.json").read_text())
                self.assertIsNone(report["fx"])
                self.assertIsNone(report["baseline"])
                np.testing.assert_array_equal(
                    np.load(b / "io/disparity.npy"), [[0, 1, 100]]
                )
                for name in ("depth_m.npy", "depth_mm.png"):
                    self.assertFalse((b / "io" / name).exists())
