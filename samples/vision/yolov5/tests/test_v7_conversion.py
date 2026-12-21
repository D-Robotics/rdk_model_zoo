# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from samples.vision.ultralytics_yolo.conversion import segmentation_ptq as ptq
from samples.vision.yolov5.conversion import compile_v7_seg, export_v7_seg


class ConversionTest(unittest.TestCase):
    def test_bad_checkpoint_rejected_before_loading(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "yolov5n-seg.pt"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "digest"):
                export_v7_seg.export(path.parent, path, path, path.parent / "result", opset=17)
            self.assertFalse((path.parent / "result").exists())

    def test_calibration_rejects_overlap_by_sha(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal, val = root / "cal", root / "val"
            cal.mkdir()
            val.mkdir()
            sample = cal / "sample.jpg"
            sample.write_bytes(b"same")
            validation = []
            for number in range(5000):
                path = val / f"{number}.jpg"
                path.touch()
                validation.append(path)
            validation[0].write_bytes(b"same")
            with self.assertRaisesRegex(ValueError, "overlaps validation"):
                compile_v7_seg.validate_calibration(cal, val)

    def test_calibration_is_selected_by_verified_checkpoint_and_platform(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx = root / "model.onnx"
            onnx.write_bytes(b"fixture")
            for platform in ("x5", "s100", "s100p", "s600"):
                for name, digest in export_v7_seg.CHECKPOINTS.items():
                    args = ptq.build_parser().parse_args([
                        "--platform", platform, "--onnx", str(onnx),
                        "--manifest", str(root / "manifest.json"), "--cal-images", "train",
                        "--val-images", "val", "--output", str(root / platform / name)])
                    args.manifest.write_text(json.dumps(dict(
                        source_commit=export_v7_seg.COMMIT, checkpoint_sha256=digest,
                        opset=11 if platform == "x5" else 17, onnx_sha256=ptq.digest(onnx))))
                    with self.subTest(platform=platform, name=name), patch.object(
                            ptq, "verify_onnx"), patch.object(
                            ptq, "validate_calibration", return_value={}), patch.object(
                            ptq.subprocess, "run", side_effect=InterruptedError) as run:
                        with self.assertRaises(InterruptedError):
                            compile_v7_seg.compile_model(args)
                        run.assert_called_once()
                        expected = platform == "x5" and name in ("yolov5n-seg.pt", "yolov5x-seg.pt")
                        self.assertEqual("--max-calibration" in run.call_args.args[0], expected)

    def test_parser_accepts_all_boards(self):
        for platform in ("x5", "s100", "s100p", "s600"):
            args = compile_v7_seg.build_parser().parse_args([
                "--platform", platform, "--onnx", "model.onnx",
                "--manifest", "manifest.json", "--cal-images", "train",
                "--val-images", "val", "--output", "compiled"])
            self.assertEqual(args.platform, platform)
