# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from samples.vision.ultralytics_yolo.conversion import (
    compile_v9_seg, export_v9_seg, segmentation_ptq as ptq, workflow,
)


class SegmentationConversion(unittest.TestCase):
    def test_unknown_opset_before_io(self):
        with self.assertRaisesRegex(ValueError, "opset"):
            export_v9_seg.convert(None, None, None, None, opset=12)

    def test_calibration_is_selected_by_verified_checkpoint_and_platform(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx = root / "model.onnx"
            onnx.write_bytes(b"fixture")
            for platform in ("x5", "s100", "s100p", "s600"):
                for name, digest in export_v9_seg.WEIGHTS.items():
                    args = ptq.build_parser().parse_args([
                        "--platform", platform, "--onnx", str(onnx),
                        "--manifest", str(root / "manifest.json"), "--cal-images", "train",
                        "--val-images", "val", "--output", str(root / platform / name)])
                    args.manifest.write_text(json.dumps(dict(
                        variant=name, mode="closed-set", checkpoint_sha256=digest,
                        opset=11 if platform == "x5" else 17, onnx_sha256=ptq.digest(onnx))))
                    with self.subTest(platform=platform, name=name), patch.object(
                            ptq, "verify_onnx"), patch.object(
                            ptq, "validate_calibration", return_value={}), patch.object(
                            ptq.subprocess, "run", side_effect=InterruptedError) as run:
                        with self.assertRaises(InterruptedError):
                            compile_v9_seg.compile_model(args)
                        run.assert_called_once()
                        expected = platform == "x5" and name == "yolov9e-seg"
                        self.assertEqual("--max-calibration" in run.call_args.args[0], expected)

    def test_mapper_recipes(self):
        cases = [(target, False) for target in ("x5", "s100", "s100p", "s600")]
        for target, use_max in cases + [("x5", True)]:
            with self.subTest(target=target, use_max=use_max), TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = ptq.build_parser().parse_args([
                    "--platform", target, "--onnx", str(root / "model.onnx"),
                    "--manifest", str(root / "manifest.json"), "--cal-images", str(root / "cal"),
                    "--val-images", str(root / "val"), "--output", str(root / "out")])
                args.onnx.write_bytes(b"model")
                opset = 11 if target == "x5" else 17
                manifest = dict(opset=28 - opset, onnx_sha256=ptq.digest(args.onnx),
                                checkpoint_sha256="a" * 64)
                with self.assertRaisesRegex(ValueError, f"opset {opset}"):
                    ptq.compile_export(args, manifest, {}, resize="letterbox", pad=127)
                self.assertFalse(args.output.exists())
                manifest["opset"] = opset

                def mapper(command, check):
                    self.assertTrue(check)
                    self.assertEqual(command[2:4], ["--platform", target])
                    profile = ptq.toolchain(target)
                    parser = workflow.build_mapper_parser("test", profile, onnx_required=True)
                    options = parser.parse_args(command[4:])
                    plan = workflow.make_conversion_plan(
                        options, profile, workflow.OnnxInput("images", "float32", 640, 640))
                    self.assertEqual((plan.calibration_resize, plan.calibration_pad),
                                     ("letterbox-round", 114))
                    self.assertEqual(plan.calibration_suffix, ".rgbchw" if target == "x5" else ".npy")
                    self.assertIn(f'march: "{profile.march}"', workflow.render_config(plan))
                    config = workflow.render_config(plan)
                    if use_max:
                        self.assertIn("calibration_type: 'max'", config)
                        self.assertIn("max_percentile: 1.0", config)
                    else:
                        self.assertIn("calibration_type: 'default'", config)
                        self.assertNotIn("max_percentile", config)
                    plan.artifact_path.write_bytes(b"compiled")

                with patch.object(ptq, "verify_onnx") as verify, patch.object(
                        ptq, "validate_calibration", return_value={}), patch.object(
                        ptq.subprocess, "run", side_effect=mapper):
                    ptq.compile_export(args, manifest, {}, resize="letterbox-round", pad=114,
                                       max_calibration=use_max)
                verify.assert_called_once_with(args.onnx, {}, opset)
                receipt = json.loads((args.output / "conversion-manifest.json").read_text())
                self.assertEqual(receipt["platform"], target)
                self.assertEqual(receipt["calibration_type"], "max" if use_max else "default")
                self.assertEqual(receipt["artifact_sha256"], ptq.digest(args.output / receipt["artifact"]))

    def test_max_calibration_rejects_s_targets_before_io(self):
        with TemporaryDirectory() as tmp:
            args = ptq.build_parser().parse_args([
                "--platform", "s100", "--onnx", "model.onnx", "--manifest", "manifest.json",
                "--cal-images", "train", "--val-images", "val", "--output", tmp + "/out"])
            with self.assertRaisesRegex(ValueError, "X5"):
                ptq.compile_export(args, {}, {}, resize="letterbox-round", pad=114,
                                   max_calibration=True)
            self.assertFalse(args.output.exists())
