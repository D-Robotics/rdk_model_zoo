# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Calibrate on single-subject crops and invoke the selected OE toolchain."""

import argparse
import json
from pathlib import Path
import subprocess
import yaml
import onnx
import numpy as np
from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.rtmpose.runtime.python.cli import MARCH, PROFILES
from samples.vision.rtmpose.runtime.python.pose import crop_roi, normalized


def recipe(graph, target, variant, out, tail, activation_int16=False):
    """Construct an explicit NV12 recipe from a verified export."""
    w, h, _ = PROFILES[variant]
    x5 = target == "x5"
    inputs = dict(
        input_name="image",
        input_shape=f"1x3x{h}x{w}",
        input_type_rt="nv12",
        input_type_train="rgb",
        input_space_and_range="bt601_video",
        input_layout_train="NCHW",
        mean_value="123.675 116.28 103.53",
        scale_value=" ".join(str(1 / x) for x in [58.395, 57.12, 57.375]),
    )
    calibration = dict(
        cal_data_dir=str(out / "calibration"),
        cal_data_type="float32",
        calibration_type="max",
        max_percentile=0.9999 if x5 else 1.0,
    )
    compiler = dict(compile_mode="latency", core_num=1, jobs=2, optimize_level="O1")
    if x5:
        inputs["norm_type"] = "data_mean_and_scale"
    else:
        compiler["input_source"] = {"image": "pyramid"}
    if activation_int16 and tail:
        raise ValueError("Choose one precision override")
    if activation_int16 and not x5:
        calibration["quant_config"] = {"model_config": {"all_node_type": "int16"}}
    if tail:
        nodes = [
            n.name
            for n in onnx.load(str(graph)).graph.node
            if n.op_type == "MatMul" and n.name.startswith(("/head/gau/", "/head/cls_"))
        ]
        if not nodes:
            raise ValueError("No tail MatMul nodes")
        if not x5:
            calibration["quant_config"] = {
                "node_config": {name: {"input0": "int16"} for name in nodes}
            }
    model = dict(
        onnx_model=str(graph),
        march=MARCH[target],
        working_dir=str(out / "compiled"),
        output_model_file_prefix=f"rtmpose_{variant.replace('-','_')}_{target}",
    )
    if activation_int16 and x5:
        # Bayes-e cannot promote the NV12 entry or dynamic GAU products.
        network = onnx.load(str(graph)).graph
        weights = {tensor.name for tensor in network.initializer}
        nodes = [
            n.name
            for n in network.node
            if n.op_type in ("Conv", "MatMul")
            and n.input[0] != inputs["input_name"]
            and n.input[1] in weights
        ]
        if not nodes:
            raise ValueError("No eligible constant-weight layers")
        calibration["max_percentile"] = 0.99999 if variant == "wholebody-133" else 1.0
    if x5 and (tail or activation_int16):
        model["node_info"] = {name: {"InputType0": "int16"} for name in nodes}
    return dict(
        model_parameters=model,
        input_parameters=inputs,
        calibration_parameters=calibration,
        compiler_parameters=compiler,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("export-dir", "images", "output-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--tail-int16", action="store_true")
    precision.add_argument("--activation-int16", action="store_true")
    p.add_argument("--optimize-level", choices=("O0", "O1"), default="O1")
    a = p.parse_args()
    manifest = json.loads((a.export_dir / "manifest.json").read_text())
    graph = (a.export_dir / "model.onnx").resolve()
    target, variant = manifest["target"], manifest["variant"]
    source = json.loads(Path(__file__).with_name("weights.json").read_text())[variant]
    if (
        manifest["weights"] != source
        or manifest["onnx_sha256"] != sha256_file(graph)
        or manifest["opset"] != (11 if target == "x5" else 17)
    ):
        raise ValueError("Export mismatch")
    out = a.output_dir.resolve()
    cal = out / "calibration"
    cal.mkdir(parents=True)
    images = sorted(
        f for f in a.images.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not images:
        raise ValueError("No calibration images")
    for i, path in enumerate(images):
        crop, _ = crop_roi(read_bgr_image(path), None, variant)
        # X5 mapper converts raw RGB to NV12, S calibrates before preprocessing is inserted.
        data = (
            crop[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
            if target == "x5"
            else normalized(crop)
        )
        data.tofile(cal / f"{i:06}.rgb")
    config = recipe(graph, target, variant, out, a.tail_int16, a.activation_int16)
    config["compiler_parameters"]["optimize_level"] = a.optimize_level
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "inputs.json").write_text(json.dumps([sha256_file(f) for f in images]))
    cmd = (
        ["hb_mapper", "makertbin", "--model-type", "onnx"]
        if target == "x5"
        else ["hb_compile"]
    )
    subprocess.run(cmd + ["--config", "config.yaml"], cwd=out, check=True)


if __name__ == "__main__":
    main()
