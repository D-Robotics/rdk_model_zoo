# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run both board SDK doubles through the maintained unittest entry point."""

import subprocess
import tempfile
import unittest
from pathlib import Path


class Native(unittest.TestCase):
    def test_ctest(self):
        src = Path(__file__).resolve().parents[1] / "runtime/cpp"
        with tempfile.TemporaryDirectory() as tmp:
            for target in ("x5", "s100", "s100p", "s600"):
                with self.subTest(target=target):
                    build = Path(tmp) / target
                    subprocess.run(
                        [
                            "cmake",
                            "-S",
                            src,
                            "-B",
                            build,
                            "-DRDK_TARGET=" + target,
                            "-DRTMPOSE_FAKE_SDK=ON",
                        ],
                        check=True,
                    )
                    subprocess.run(["cmake", "--build", build, "-j2"], check=True)
                    subprocess.run(
                        ["cmake", "--build", build, "--target", "rtmpose_bench", "-j2"],
                        check=True,
                    )
                    subprocess.run(
                        ["ctest", "--output-on-failure"], cwd=build, check=True
                    )
