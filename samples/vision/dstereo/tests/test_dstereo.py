# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""SDK binding, output ownership and failure cleanup tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace
import numpy as np
from samples.vision.dstereo.runtime.python import cli, depth


def graph(row, split=False, dtype="uint8"):
    """Build public runtime metadata with reversed semantic outputs."""
    w, h = row["input_size"]
    ow, oh = row["output_size"]
    v2 = row["variant"] != "v3.1"
    inputs = {}
    for n in ("infra1", "infra2") if v2 else ("img1", "img2"):
        if split:
            inputs[n + "_uv"] = (1, h // 2, w // 2, 2)
            inputs[n + "_y"] = (1, h, w, 1)
        else:
            inputs[n] = (1, 3, h, w)
    outputs = (
        {"spx": (1, 9, oh, ow), "disp": (1, 9, oh // 4, ow // 4)}
        if v2
        else {"disp_pred": (1, oh, ow)}
    )
    if v2 and row["target"] == "s100":
        outputs.update(initdisp=(1, 1), initspx=(1, 1))
    return SimpleNamespace(
        model_names=["graph"],
        input_names=list(inputs),
        input_shapes=inputs,
        input_dtypes=dict.fromkeys(inputs, dtype if split else "nv12"),
        output_names=list(outputs),
        output_shapes=outputs,
        output_dtypes=dict.fromkeys(outputs, "float32"),
        close=Mock(),
    )


class Stereo(unittest.TestCase):
    """Verify the production session boundary using an in-memory graph."""

    def test_reject_packed_hbm(self):
        for row in cli.MODELS:
            if row["target"] != "x5":
                sdk = graph(row)
                sdk.output_quants = {}
                with self.assertRaisesRegex(ValueError, "split"):
                    depth._bind(row, sdk)

    def test_all_bindings(self):
        for row in cli.MODELS:
            with self.subTest(
                row=row
            ), tempfile.TemporaryDirectory() as folder, patch.dict(
                os.environ, {}, clear=False
            ), patch(
                "utils.py_utils.platforms.detect_target", return_value=row["target"]
            ):
                os.environ.pop("HB_DNN_USER_DEFINED_L2M_SIZES", None)
                model = Path(folder) / row["filename"]
                model.touch()
                sdk = graph(
                    row, row["target"] != "x5" and row["input_format"] == "nv12"
                )
                sdk.run = Mock(
                    return_value={
                        "graph": {
                            k: np.ones(s, np.float32)
                            for k, s in sdk.output_shapes.items()
                        }
                    }
                )
                with patch(
                    "utils.py_utils.runtime._default_runtime_factory",
                    return_value=lambda _: sdk,
                ):
                    estimator = depth.DStereoEstimator(
                        model, row["target"], row["variant"]
                    )
                    frame = np.zeros((10, 12, 3), np.uint8)
                    d, z = estimator.predict(frame, frame)
                    self.assertIsNone(z)
                    np.testing.assert_allclose(
                        d,
                        (9 if row["variant"] != "v3.1" else 1)
                        * 12
                        / row["output_size"][0],
                        rtol=1e-6,
                    )
                    self.assertEqual(d.shape, (10, 12))
                    if row["target"] == "s600" and row["variant"] == "v3.1":
                        self.assertNotIn("HB_DNN_USER_DEFINED_L2M_SIZES", os.environ)
                    estimator.close()
                    estimator.close()
                    sdk.close.assert_called_once()

    @patch("utils.py_utils.platforms.detect_target", return_value="x5")
    def test_bad_metadata_releases(self, _):
        sdk = graph(cli.MODELS[0])
        sdk.output_shapes["disp"] = (1, 9, 256, 320)
        with tempfile.NamedTemporaryFile(suffix=".bin") as f, patch(
            "utils.py_utils.runtime._default_runtime_factory",
            return_value=lambda _: sdk,
        ):
            with self.assertRaises(ValueError):
                depth.DStereoEstimator(f.name)
            sdk.close.assert_called_once()

    def test_padded_stride(self):
        a = np.arange(12, dtype=np.int32)
        m = SimpleNamespace(
            output_shapes={"x": (1, 2, 3)},
            output_dtypes={"x": "int32"},
            output_strides={"x": (48, 24, 4)},
        )
        np.testing.assert_array_equal(depth._valid(a, m, "x"), [[[0, 1, 2], [6, 7, 8]]])
        with self.assertRaises(ValueError):
            depth._valid(a[:5], m, "x")
