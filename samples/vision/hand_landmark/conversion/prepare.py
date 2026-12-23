"""Generate isolated per-target OE recipes and RGB NCHW calibration files."""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import yaml

from utils.py_utils.assets import sha256_file
from samples.vision.hand_landmark.runtime.python.pipeline import letterbox, crop

MARCH = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}


def recipe(target, stage, size, int16, palm_calibration="max"):
    """Resolve paths relative to the target build directory."""
    version = 11 if target == "x5" else 17
    model = dict(
        onnx_model=f"../{stage}_{version}.onnx",
        march=MARCH[target],
        working_dir=stage,
        output_model_file_prefix=stage,
    )
    if int16 and stage == "landmark":
        model["node_info"] = {"landmarks_conv": {"ON": "BPU", "OutputType": "int16"}}
    return dict(
        model_parameters=model,
        input_parameters=dict(
            input_name="image",
            input_type_rt="nv12",
            input_type_train="rgb",
            input_layout_train="NCHW",
            input_shape=f"1x3x{size}x{size}",
            norm_type="data_scale",
            scale_value=str(1 / 255),
        ),
        calibration_parameters=dict(
            cal_data_dir=f"cal_{stage}",
            cal_data_type="float32",
            calibration_type=palm_calibration if stage == "palm" else "max",
        ),
        compiler_parameters=dict(
            compile_mode="latency",
            optimize_level="O2" if target == "x5" else "O0",
            jobs=2,
            debug=False,
        ),
    )


def feature_precision(path, stage):
    """Request INT16 feature maps without forcing the final projections."""
    import onnx

    nodes = onnx.load(path).graph.node
    # Each final projection feeds a layout conversion in the pinned export.
    layout, count = ("Transpose", 4) if stage == "palm" else ("Flatten", 3)
    projections = {n.input[0] for n in nodes if n.op_type == layout}
    if sum(n.op_type == "Conv" and n.output[0] in projections for n in nodes) != count:
        raise ValueError(f"Expected {count} {stage} projections")
    ops = {"Conv", "PRelu", "Add", "Clip", "GlobalAveragePool"}
    return {
        n.name: {"ON": "BPU", "OutputType": "int16"}
        for n in nodes
        if n.op_type in ops and n.output[0] not in projections
    }


def prepare(args):
    """Use scene images for detection and already oriented crops for landmarks."""
    root = args.output_dir
    report = json.loads((root / "manifest.json").read_text())
    work = root / args.target
    work.mkdir(exist_ok=True)
    for stage, size, folder in (
        ("palm", 192, args.scenes),
        ("landmark", 224, args.crops),
    ):
        file = f"{stage}_{11 if args.target=='x5' else 17}.onnx"
        if sha256_file(root / file) != report[file]["sha256"]:
            raise ValueError(file)
        cal = work / f"cal_{stage}"
        cal.mkdir(exist_ok=True)
        paths = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not paths or set(cal.iterdir()) - {
            cal / f"{i}.rgb" for i in range(len(paths))
        }:
            raise ValueError(f"Empty dataset or stale files in {cal}")
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(path)
            resized, _ = (letterbox if stage == "palm" else crop)(image)
            rgb = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
            # Mapper calibrates through its input adapter. S calibrates the
            # original ONNX before inserting NV12 conversion and scaling.
            if args.target != "x5":
                rgb /= 255.0
            rgb.tofile(cal / f"{i}.rgb")
        config = recipe(
            args.target, stage, size, args.coord_int16, args.palm_calibration
        )
        if getattr(args, f"{stage}_int16", False):
            config["model_parameters"].setdefault("node_info", {}).update(
                feature_precision(root / file, stage)
            )
        (work / f"{stage}.yaml").write_text(yaml.safe_dump(config))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "scenes", "crops"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--target", choices=MARCH, required=True)
    p.add_argument("--palm-int16", action="store_true")
    p.add_argument("--landmark-int16", action="store_true")
    p.add_argument("--coord-int16", action="store_true")
    p.add_argument("--palm-calibration", choices=("max", "kl"), default="max")
    prepare(p.parse_args())
