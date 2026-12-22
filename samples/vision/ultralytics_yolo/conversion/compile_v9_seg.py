# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Validate segmentation calibration and run the pinned mapper recipe."""
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.conversion.segmentation_ptq import (
    build_parser, compile_export,
)
from samples.vision.ultralytics_yolo.conversion.export_v9_seg import WEIGHTS


def compile_model(args):
    manifest = json.loads(args.manifest.read_text())
    variant = manifest.get("variant")
    if (variant not in WEIGHTS or manifest.get("checkpoint_sha256") != WEIGHTS[variant]
            or manifest.get("mode") != "closed-set"):
        raise ValueError("Invalid YOLOv9 segmentation export manifest")
    outputs = {f"{kind}_{stride}": (1, 640 // stride, 640 // stride, channels)
               for stride in (8, 16, 32)
               for kind, channels in (("cls", 80), ("box", 4), ("mces", 32))}
    outputs["protos"] = (1, 160, 160, 32)
    use_max = args.platform == "x5" and variant == "yolov9e-seg"
    compile_export(args, manifest, outputs, resize="letterbox", pad=127,
                   max_calibration=use_max)


if __name__ == "__main__":
    compile_model(build_parser().parse_args())
