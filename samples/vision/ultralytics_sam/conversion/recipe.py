# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate an OpenExplorer encoder recipe for a verified split export."""
import argparse
import hashlib
import json
from pathlib import Path

MARCH = {"x5": "bayes-e", "s100": "nash-e", "s100p": "nash-m", "s600": "nash-p"}


def render(meta, platform):
    variant = meta["variant"]
    pins = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    if pins.get(variant + ".pt") != meta["checkpoint_sha256"] or not meta["checkpoint_sha256"]:
        raise ValueError("Unknown checkpoint")
    if meta["opset"] != (11 if platform == "x5" else 17):
        raise ValueError("Mismatched platform and opset")
    march = MARCH[platform]
    prefix = variant.replace(".", "_") + "_encoder_1024_" + march.replace("-", "") + "_int16_o1"
    config = f"""model_parameters:
  onnx_model: ./export/encoder.onnx
  output_model_file_prefix: {prefix}
  march: {march}
  working_dir: ./compiled/image
input_parameters:
  input_name: image
  input_type_rt: featuremap
  input_type_train: featuremap
  input_layout_rt: NCHW
  input_layout_train: NCHW
  input_shape: 1x3x1024x1024
calibration_parameters:
  cal_data_dir: ./calibration/image
  cal_data_type: float32
  calibration_type: max
  max_percentile: 0.9999
  optimization: set_all_nodes_int16
compiler_parameters:
  compile_mode: latency
  optimize_level: O1
"""
    if platform == "x5":
        return config + "  debug: false\n"
    return config + """  core_num: 1
  extra_params:
    input_no_padding: true
    output_no_padding: true
  jobs: 1
  debug: true
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=MARCH)
    parser.add_argument("--export", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.export / "manifest.json").read_text())
    for stage in ("encoder", "decoder"):
        digest = hashlib.sha256()
        with (args.export / (stage + ".onnx")).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != meta[stage + "_sha256"]:
            parser.error("Export digest mismatch")
    print(render(meta, args.platform), end="")
