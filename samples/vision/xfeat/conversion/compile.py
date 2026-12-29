# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Calibrate on images and invoke the selected OE toolchain."""

import argparse
import json
from pathlib import Path
import subprocess
import yaml
import numpy as np
from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.xfeat.runtime.python.cli import MARCH
from samples.vision.xfeat.runtime.python.preprocessing import encode, normalized
from .export import WEIGHTS, SOURCE, COMMIT


def recipe(
    graph, target, out, feats_int16=False, *, sensitive_int16=False, percentile=None
):
    """Bind one verified graph to an OE NV12 frontend."""
    w, h = 640, 480
    x5 = target == "x5"
    if percentile is None:
        percentile = 0.9999 if x5 else 1.0
    if not 0 < percentile <= 1:
        raise ValueError("Expected max percentile in (0,1]")
    if sensitive_int16 and feats_int16:
        raise ValueError("Select one precision profile")
    inputs = dict(
        input_name="image",
        input_shape=f"1x3x{h}x{w}",
        input_type_rt="nv12",
        input_type_train="rgb",
        input_space_and_range="bt601_video",
        input_layout_train="NCHW",
        mean_value="128 128 128",
        scale_value="0.03125 0.03125 0.03125",
    )
    calibration = dict(
        cal_data_dir=str(out / "calibration"),
        cal_data_type="float32",
        calibration_type="max",
        max_percentile=percentile,
    )
    compiler = dict(compile_mode="latency", core_num=1, jobs=2, optimize_level="O1")
    if x5:
        inputs["norm_type"] = "data_mean_and_scale"
    else:
        compiler["input_source"] = {"image": "pyramid"}
    model = dict(
        onnx_model=str(graph),
        march=MARCH[target],
        working_dir=str(out / "compiled"),
        output_model_file_prefix=f"xfeat_{target}",
    )
    if feats_int16 or sensitive_int16:
        import onnx

        graph_nodes = onnx.load(str(graph)).graph.node
        nodes = [
            n.name for n in graph_nodes if n.op_type == "Conv" and "feats" in n.output
        ]
        if len(nodes) != 1 or not nodes[0]:
            raise ValueError("Expected one named feats convolution")
        if sensitive_int16:
            # Preserve the descriptor bottleneck and the two confidence branches.
            for prefix in (
                "/block3/",
                "/block_fusion/",
                "/keypoint_head/",
                "/heatmap_head/",
            ):
                branch = [
                    n.name
                    for n in graph_nodes
                    if n.op_type == "Conv" and n.name.startswith(prefix)
                ]
                if not branch:
                    raise ValueError(f"Missing XFeat branch {prefix}")
                nodes.extend(branch)
        if x5:
            model["node_info"] = {name: {"InputType0": "int16"} for name in nodes}
        else:
            calibration["quant_config"] = {
                "node_config": {name: {"input0": "int16"} for name in nodes}
            }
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
    p.add_argument("--target", choices=MARCH, required=True)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--feats-int16", action="store_true")
    precision.add_argument("--sensitive-int16", action="store_true")
    p.add_argument("--max-percentile", type=float)
    p.add_argument("--optimize-level", choices=("O0", "O1"), default="O1")
    a = p.parse_args()
    manifest = json.loads((a.export_dir / "manifest.json").read_text())
    graph = (a.export_dir / "model.onnx").resolve()
    target = a.target
    if (
        (manifest["weights"], manifest["source"], manifest["commit"])
        != (WEIGHTS, SOURCE, COMMIT)
        or manifest["onnx_sha256"] != sha256_file(graph)
        or manifest["opset"] != (11 if target == "x5" else 17)
    ):
        raise ValueError("Export mismatch")
    out = a.output_dir.resolve()
    cal = out / "calibration"
    config = recipe(
        graph,
        target,
        out,
        a.feats_int16,
        sensitive_int16=a.sensitive_int16,
        percentile=a.max_percentile,
    )
    images = sorted(
        f
        for f in a.images.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".ppm")
    )
    if not images:
        raise ValueError("No calibration images")
    cal.mkdir(parents=True)
    for i, path in enumerate(images):
        crop = encode(read_bgr_image(path))
        # X5 mapper converts raw RGB to NV12, S calibrates before preprocessing is inserted.
        data = (
            crop[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
            if target == "x5"
            else normalized(crop)
        )
        data.tofile(cal / f"{i:06}.rgb")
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
