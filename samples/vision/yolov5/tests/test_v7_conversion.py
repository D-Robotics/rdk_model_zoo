# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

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
            manifest = Path(tmp) / "manifest.json"
            for platform in ("x5", "s100", "s100p", "s600"):
                args = compile_v7_seg.build_parser().parse_args([
                    "--platform", platform, "--onnx", "model.onnx",
                    "--manifest", str(manifest), "--cal-images", "train",
                    "--val-images", "val", "--output", "compiled"])
                for name, digest in export_v7_seg.CHECKPOINTS.items():
                    manifest.write_text(json.dumps(dict(
                        source_commit=export_v7_seg.COMMIT, checkpoint_sha256=digest)))
                    with self.subTest(platform=platform, name=name), patch.object(
                            compile_v7_seg, "compile_export") as compile_export:
                        compile_v7_seg.compile_model(args)
                        compile_export.assert_called_once()
                        self.assertEqual(compile_export.call_args.kwargs["max_calibration"],
                                         platform == "x5" and name == "yolov5n-seg.pt")

    def test_parser_accepts_all_boards(self):
        for platform in ("x5", "s100", "s100p", "s600"):
            args = compile_v7_seg.build_parser().parse_args([
                "--platform", platform, "--onnx", "model.onnx",
                "--manifest", "manifest.json", "--cal-images", "train",
                "--val-images", "val", "--output", "compiled"])
            self.assertEqual(args.platform, platform)
