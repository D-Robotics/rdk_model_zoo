# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from samples.vision.ultralytics_yolo.evaluator import s3d_parity as parity


class TestStereoParity(unittest.TestCase):
    def test_selection(self):
        def paths(directory, pattern):
            return [directory / f"{i:06d}.jpg" for i in range(3769)]

        with patch.object(Path, "glob", paths):
            indices = [i for i, _, _ in parity.sample(Path("."))]
        self.assertEqual((len(indices), len(set(indices)), indices[0], indices[-1]), (100, 100, 0, 3768))

    def test_invalid_output(self):
        raw = np.zeros(14 * 9828, dtype=np.float32)
        with self.assertRaises(ValueError):
            parity.digest(raw, 84)
        raw[0] = np.nan
        with self.assertRaises(ValueError):
            parity.digest(raw, 14)

    def test_graph_inputs_and_output(self):
        raw = np.zeros((1, 14, 9828), np.float32)
        samples = [(i, Path(f"{i}.jpg"), Path(f"right/{i}.jpg")) for i in range(100)]
        native = dict(backend="s100", model_sha256="a"*64, exe_sha256="b"*64, channels=14,
                      images=[dict(index=i, image=l.name, inputs=[str(l), str(r)],
                                   native_sha256=parity.digest(raw, 14)) for i, l, r in samples])
        args = (Path("."), Path("captures"), native, "s100", "a"*64, "b"*64)
        with patch.object(parity, "sample", return_value=samples), patch.object(parity, "sha", str), \
                patch.object(parity, "read_capture", return_value=(raw, None)):
            self.assertEqual(len(parity.verify(*args, siamese=True)["images"]), 100)
            with self.assertRaisesRegex(ValueError, "identity"):
                parity.verify(*args)
            native["images"][1]["index"] = 0
            with self.assertRaisesRegex(ValueError, "Input mismatch"):
                parity.verify(*args, siamese=True)
            native["images"][1]["index"] = 1
            raw[0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                parity.verify(*args, siamese=True)
