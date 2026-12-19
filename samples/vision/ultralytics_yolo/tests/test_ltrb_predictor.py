# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Host tests of evaluator output binding across board and ONNX backends."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from samples.vision.ultralytics_yolo.evaluator import ltrb_predictor
from samples.vision.ultralytics_yolo.runtime.python.backend import (
    LTRBSegmentationContract, ModelSelection, RuntimeMetadata, bind_model,
)


class LTRBPredictorTests(unittest.TestCase):
    def setUp(self):
        self.roles = LTRBSegmentationContract(classes=80).required_roles
        self.physical = {key: f"compiler_{i}" for i, key in enumerate(self.roles)}
        shapes = {}
        for stride in (8, 16, 32):
            for kind, channels in (("cls", 80), ("box", 4), ("mces", 32)):
                shapes[self.physical[f"{kind}_{stride}"]] = (1, 64 // stride, 64 // stride, channels)
        shapes[self.physical["protos"]] = (1, 16, 16, 32)
        self.metadata = RuntimeMetadata(
            model_name="seg",
            input_names=("images_y", "images_uv"),
            input_shapes={"images_y": (1, 64, 64, 1), "images_uv": (1, 32, 32, 2)},
            input_dtypes={"images_y": "hbDNNDataType.U8", "images_uv": "hbDNNDataType.U8"},
            output_names=tuple(reversed(tuple(shapes))),
            output_shapes=shapes,
            output_dtypes={name: np.float32 for name in shapes},
        )

    def test_board_binds_opaque_tensor_names(self):
        model = MagicMock()

        def create(config):
            binding = bind_model(
                ModelSelection(config.model_path, platform=config.platform,
                               task="segment", input_shape=config.input_shape,
                               contract=config.contract),
                self.metadata,
            )
            self.assertEqual(binding.output_roles, self.physical)
            self.assertEqual(config.classes_num, 80)
            self.assertEqual(config.score_thres, 0.5)
            self.assertEqual(config.nms_thres, ltrb_predictor.NMS)
            return model

        with TemporaryDirectory() as tmp, patch.object(ltrb_predictor, "YOLO26Seg", side_effect=create) as make:
            args = SimpleNamespace(size=64, backend="s600", model=Path("seg.hbm"), roles=None)
            self.assertIs(ltrb_predictor.predictor(args, classes=80, conf=0.5), model.predict)
            self.assertEqual(make.call_args.args[0].contract.output_roles, {})

            args.roles = Path(tmp) / "roles.json"
            args.roles.write_text(json.dumps(self.physical))
            self.assertIs(ltrb_predictor.predictor(args, classes=80, conf=0.5), model.predict)
            self.assertEqual(make.call_args.args[0].contract.output_roles, self.physical)

            for invalid in ({}, list(self.roles), dict.fromkeys(self.roles, "same"),
                            {**self.physical, "protos": []}, {**self.physical, "protos": " "}):
                args.roles.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "distinct segmentation outputs"):
                    ltrb_predictor.predictor(args, classes=80)

    def test_onnx_preserves_default_names_and_executes(self):
        session = MagicMock()
        session.get_inputs.return_value = [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]
        session.get_outputs.return_value = [SimpleNamespace(name=name) for name in reversed(self.roles)]
        session.run.return_value = [object() for _ in self.roles]
        ort = SimpleNamespace(SessionOptions=SimpleNamespace,
                              InferenceSession=MagicMock(return_value=session))
        args = SimpleNamespace(size=64, backend="onnx", model=Path("seg.onnx"), roles=None)
        with patch.dict(sys.modules, {"onnxruntime": ort}), patch.object(ltrb_predictor, "decode_segmentation") as decode:
            predict = ltrb_predictor.predictor(args, classes=80)
            self.assertIs(predict(np.zeros((64, 64, 3), np.uint8)), decode.return_value)
            names, inputs = session.run.call_args.args
            self.assertEqual(names, list(self.roles))
            self.assertEqual(inputs["images"].shape, (1, 3, 64, 64))
            outputs, contract, _, _, _ = decode.call_args.args
            self.assertEqual(outputs, dict(zip(self.roles, session.run.return_value)))
            self.assertEqual(contract.output_roles, {key: key for key in self.roles})
