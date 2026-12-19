# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Validate segmentation calibration and run the pinned mapper recipe."""
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.conversion.segmentation_ptq import (
    build_parser, compile_export, validate_calibration,
)
from samples.vision.yolov5.conversion.export_v7_seg import CHECKPOINTS, COMMIT


def compile_model(args):
    manifest = json.loads(args.manifest.read_text())
    if (manifest.get("source_commit") != COMMIT
            or manifest.get("checkpoint_sha256") not in CHECKPOINTS.values()):
        raise ValueError("Invalid v7.0 segmentation export manifest")
    outputs = {f"pred_{stride}": (1, 640 // stride, 640 // stride, 351)
               for stride in (8, 16, 32)}
    outputs["proto"] = (1, 160, 160, 32)
    # The automatic X5 recipe loses over five AP points on the nano checkpoint.
    use_max = (args.platform == "x5"
               and manifest["checkpoint_sha256"] == CHECKPOINTS["yolov5n-seg.pt"])
    compile_export(args, manifest, outputs, resize="letterbox-round", pad=114,
                   max_calibration=use_max)


if __name__ == "__main__":
    compile_model(build_parser().parse_args())
