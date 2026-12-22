# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prepare paired accuracy fields for the single-box Model Zoo Web profile."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_sam.evaluator.evaluate import ANNOTATION
from samples.vision.ultralytics_sam.runtime.python.pipeline import sha


def pair(reference, board, manifest, target, compiled_digest):
    """Require one pinned export and identical data, decoder and evaluation scope."""
    if target not in ("x5", "s100", "s100p", "s600") or manifest["opset"] != (11 if target == "x5" else 17):
        raise ValueError("Incorrect export for target")
    pins = json.loads((Path(__file__).resolve().parents[1] / "conversion/checkpoints.json").read_text())
    variant = manifest["variant"]
    if variant + ".pt" not in pins or pins[variant + ".pt"] != manifest["checkpoint_sha256"]:
        raise ValueError("Incorrect source checkpoint")
    dataset_digest = reference["dataset_sha256"]
    for digest in (dataset_digest, compiled_digest, manifest["encoder_sha256"], manifest["decoder_sha256"]):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid SHA-256 digest")
    shared = dict(dataset="COCO val2017", protocol="single-ground-truth-box", images=5000,
                  instances=36335, dataset_sha256=dataset_digest, annotation_sha256=ANNOTATION,
                  decoder_sha256=manifest["decoder_sha256"], variant=variant)
    result = dict(task="prompt-seg", dataset=shared["dataset"], images=5000, instances=36335,
                  evaluation_scope="coco_val2017_single_gt_box_noncrowd")
    for stage, data, backend, encoder in (
        ("float_onnx", reference, "onnx", manifest["encoder_sha256"]),
        ("runtime", board, target, compiled_digest),
    ):
        for key, expected in dict(shared, backend=backend, encoder_sha256=encoder).items():
            if data.get(key) != expected:
                raise ValueError(f"{stage}: mismatched {key}")
        result[stage] = {}
        for field in ("mean_iou", "iou_at_50"):
            value = data.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{stage}: invalid {field}")
            result[stage][field] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "board", "model", "compiled", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--target", choices=["x5", "s100", "s100p", "s600"], required=True)
    args = parser.parse_args()
    manifest = json.loads((args.model / "manifest.json").read_text())
    for stage in ("encoder", "decoder"):
        if sha(args.model / (stage + ".onnx")) != manifest[stage + "_sha256"]:
            parser.error(f"Changed {stage} graph")
    result = pair(json.loads(args.reference.read_text()), json.loads(args.board.read_text()),
                  manifest, args.target, sha(args.compiled))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
