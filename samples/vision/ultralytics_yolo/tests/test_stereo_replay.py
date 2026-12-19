# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Exercise host replay with both stereo output layouts and invalid captures."""
import math
import shutil
import subprocess
import tempfile
import unittest
from array import array
from pathlib import Path

CPP = Path(__file__).resolve().parents[1] / "runtime/cpp"


@unittest.skipUnless(shutil.which("c++"), "requires a C++17 compiler")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.exe = root / "replay"
        cls.raw = root / "pair.f32"
        cls.camera = root / "pair.camera"
        subprocess.run(["c++", "-std=c++17", "-Iinc", "src/stereo_replay.cpp", "-o", cls.exe],
                       cwd=CPP, check=True)

    def run_cli(self, data, *args):
        self.raw.write_bytes(data)
        return subprocess.run([self.exe, self.raw, self.camera, *args], capture_output=True, text=True)

    def test_both_layouts(self):
        n = 9828
        for legacy in (False, True):
            args = ["--siamese"] if legacy else []
            camera = "624 624 312 94 0.5 2 0 4" if legacy else (
                "624 624 624 192 0.5 " + " ".join(map(str, range(-32, 32))))
            self.camera.write_text(camera)
            raw = array("f", [0]) * (n * (14 if legacy else 84))
            empty = self.run_cli(raw.tobytes(), *args)
            self.assertEqual((empty.returncode, empty.stdout), (0, ""))
            for channel, value in enumerate((780, 192, 40, 40, .9, 0, 0, math.log(.25))):
                raw[channel * n] = value
            if legacy:
                raw[11 * n], raw[13 * n] = 1, math.log(4)
            else:
                raw[12 * n], raw[16 * n], raw[49 * n] = 1, 1, 100
            result = self.run_cli(raw.tobytes(), *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            box = list(map(float, result.stdout.split()))
            self.assertEqual(len(box), 9)
            self.assertEqual(box[0], 0)
            self.assertAlmostEqual(box[2], .25, places=6)
            self.assertAlmostEqual(box[4], 2 if legacy else 1, places=6)

    def test_invalid_inputs(self):
        self.camera.write_text("624 624 312 94 0.5 2 0 4")
        raw = array("f", [0]) * (14 * 9828)
        data = raw.tobytes()
        raw[-1] = math.nan
        for bad in (data[:-1], data + b"x", raw.tobytes()):
            result = self.run_cli(bad, "--siamese")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
        self.assertNotEqual(self.run_cli(data, "--unknown").returncode, 0)
        self.camera.write_text("0 624 312 94 0.5 2 0 4")
        self.assertNotEqual(self.run_cli(data, "--siamese").returncode, 0)
