# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export pinned COCO, Open Images and demo detectors with two, three or four direct LTRB scales."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

from samples.vision.ultralytics_yolo.conversion.export_grayscale import raw_heads as detect
from samples.vision.ultralytics_yolo.conversion.verify_ltrb import verify

DEMO_LABELS = {
    "anpr-demo-model": ["plate"],
    "solutions_ci_parking_model": ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
}

WEIGHTS = {
    "anpr-demo-model": "9b51fd9351b00f52ebbb3a0f06c5ec0d91ad94957585cdefded9718580335b17",
    "solutions_ci_parking_model": "e5f2685462a10a24e05bd6e5db33e11eb46e0113c96b3440db61483d70831a60",

    "yolo11s-oiv7": "61d3a736e3522417f854df672cd5e3dfca701c21d82f854cca3bfc19c6a3282a",
    "yolov8l-v8loader": "f4cea307e93eb0e886ab2dcaedb97e6c475cdded310072467c4b36912af94767",
    "yolov8m-v8loader": "2c5734f507a5346749a968bf9c795d1a44e80be0af47b9e5af4d7bf8e90903b1",
    "yolov8n-v8loader": "32d524d1ac8186ad2082e3346ca773ff707807e800576d104399d8c638716c94",
    "yolov8s-v8loader": "3ad735015a826c28a312ce810a6e073cc7dfa9d968536780d189b5cd1f90aef4",
    "yolov8x-v8loader": "887308a668a96a5fac8b6a248d1f3a603620914d6f466cb406cbca3ccc7079ed",
    "yolov8l-oiv7": "7cb0716bb760110d75c04586760084d616555c452c9ace7ed4b44980e8762236",
    "yolov8m-oiv7": "21ffa3718c577ac23e708e4c0544c49a20682efa03914d5f816166b54e8fd3fe",
    "yolov8n-oiv7": "3851dfbf39ed2a076b1f39215cc22dba64eb5646f282bf964703785b0bed6a41",
    "yolov8s-oiv7": "4663086e1b8edbc4202a9ec589b03195ed149ef8aa8beeb4b503e0e35ff1731a",
    "yolov8x-oiv7": "89acc72b5b4d765a06dcb86c6b34a8b965e63b97c50b04d43fb8634dd27cee5a",
    "yolov8x6-oiv7": "e3b97137551c59b3088205c6ffe4ef37c2ec67f19e4fd257d4c4633dc5693c63",
    "yolov3-sppu": "8acba4fd772b65f0559ebe98a94eb4bd0c72cba46dc0997bb4820df57f74f79d",
    "yolov3-tinyu": "def5c43360675b9666fe9a3add6a1be849cea2bec3cf20d32b75b85840ed4887",
    "yolov3u": "ce802b34ac80ec3724a028eeb22b19229bb45f3ebc5bc2f08c734c305746d327",
    "yolov5l6u": "d59727bad4adf8976c1dc0ae64e92bca57ba1a13ea314f7624d17b0332950e73",
    "yolov5m6u": "c30fd1128a9c255b614ca3415c637499048387b45d488cd9193a2e0fccc6d780",
    "yolov5n6u": "05778389f5e10f5eb3e760c6d501777319bcc67751bdd230067ecee6a825e6dc",
    "yolov5s6u": "694057a713881b0bbd930ff2be4a9855e5521d639d41643ae050559874da73af",
    "yolov5x6u": "80cbc464a6174a9b9605c250f6278aba5f235b08d7840ffe44a0344f85b3f5e8",
    "yolov8x6-500": "925e34a3d22e13cc2e0f3cc9b23ec84588a83524d673b9da799c8efc2bb2032e",
    "yolov8x6": "ee6eb3c95754123c62aab9f0f6141a709f503211430eb9f680c69bfe271dc578",
    "yolov9t": "410e3caca789aa8fec19971c05577616cbb963a416bcd0228171b2dff7f718f7",
}


@torch.no_grad()
def convert(weights, annotation, test_image, output, opset=17, unfused=False):
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != WEIGHTS.get(weights.stem) or output.exists():
        raise ValueError("Expected pinned detector weights and new directory")
    if opset not in (11, 17):
        raise ValueError("Expected opset 11 or 17")
    variant = weights.stem
    oiv = variant.endswith("-oiv7")
    p6 = variant.startswith(("yolov5", "yolov8x6"))
    side = 1280 if p6 else 640
    strides = [8, 16, 32, 64] if p6 else [8, 16, 32]
    if variant == "yolov3-tinyu":
        strides = [16, 32]
    model = YOLO(str(weights)).model.float().eval()
    if not unfused:
        model.fuse()
    head = model.model[-1]
    demo = DEMO_LABELS.get(variant)
    classes = len(demo) if demo else (601 if oiv else 80)
    if (type(head) is not Detect or head.reg_max != 16 or head.nc != classes
            or head.stride.tolist() != strides):
        raise ValueError("Unexpected detection head")
    labels = [model.names[i] for i in range(classes)]
    if demo:
        if labels != demo or annotation is not None:
            raise ValueError("Use checkpoint labels only for the two demo weights")
    elif annotation is None:
        raise ValueError("Expected COCO or Open Images annotation")
    elif oiv:
        from samples.vision.ultralytics_yolo.conversion.open_images import class_ids
        mids = class_ids(annotation, labels)
    else:
        categories = sorted(json.loads(annotation.read_text())["categories"], key=lambda c: c["id"])
        if labels != [c["name"] for c in categories]:
            raise ValueError("Unexpected COCO category order")
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(test_image)), (side, side)), cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()[None] / 255
    cases = []
    for x in (torch.rand(image.shape, generator=torch.Generator().manual_seed(9)), image):
        prediction, _ = model(x)
        cases.append((x, prediction))
    if cases[-1][1][:, 4:].max() < .001:
        raise ValueError("Real image has no active detections")
    head.forward = MethodType(detect, head)
    kinds = ["cls", "box"]
    names = [f"{k}_{s}" for s in strides for k in kinds]
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "model.onnx"
        torch.onnx.export(model, image, str(path), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False, do_constant_folding=not unfused)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        if unfused:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if [o.name for o in session.get_outputs()] != names:
            raise ValueError("Unexpected output order")
        for sample, prediction in cases:
            verify(session.run(names, {"images": sample.numpy()}), prediction, head.stride, classes=classes)
        manifest = dict(variant=weights.stem, strides=strides, input_side=side, opset=opset, unfused=unfused, mkldnn_enabled=torch.backends.mkldnn.enabled, mode="closed-set", labels=labels, checkpoint_sha256=sha,
                        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), outputs=names)
        if oiv:
            manifest.update(dataset="Open Images V7", label_ids=mids)
        output.mkdir()
        path.replace(output / path.name)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, help="Required except for the two demo weights")
    for key in ("weights", "test-image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--opset", type=int, choices=(11, 17), default=17)
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--disable-mkldnn", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("disable_mkldnn"):
        torch.backends.mkldnn.enabled = False
    convert(**args)
